"""TextureFlow's sampling without ComfyUI: what `KSampler` (lcm / sgm_uniform) does inside an
`ADE_UseEvolvedSampling` + `DifferentialDiffusion` model, ported from the vendored code:

  LcmSchedule      ADE's "lcm avg(sqrt_linear,linear)" model sampling (comfy_extras ModelSamplingDiscreteDistilled
                   + LCM): the 50-sigma table, timestep(), sigma(), percent_to_sigma(), the LCM boundary condition
  ksampler_sigmas  KSampler.set_steps + the sgm_uniform scheduler (denoise < 1 takes the tail of a longer schedule)
  Denoiser         ADE's evolved_sampling_function per step: looped uniform context windows (fused by fuse_weights), the
                   cond / uncond batch (uncond first, as comfy's _calc_cond_batch orders it; skipped at cfg 1),
                   ControlNet residuals (Advanced-ControlNet: strength on cond and uncond, hint per window,
                   start/end percent), motion module scale / effect / end percent, IP-Adapter state, CFG
  sample           KSAMPLER.sample + KSamplerX0Inpaint + k-diffusion sample_lcm: noise scaling, the noise mask
                   with DifferentialDiffusion's per-step threshold, the seeded per-step noise
  comfy_noise      comfy.sample.prepare_noise (ADE seed_gen "comfy", noise_type "default" leaves it as is)

Every tensor op keeps ComfyUI's dtype and device, so `native/slices.py` can compare latents bit for bit.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from tflab.native.attention import AttnState

SCALE_FACTOR = 0.18215  # SD1.5 latent_format.scale_factor


# ---------------------------------------------------------------------------
# The sigma schedule
# ---------------------------------------------------------------------------

class LcmSchedule:
    """ADE BetaSchedules.LCM_AVG_LINEAR_SQRT_LINEAR: the LCM-distilled 50 sigmas of the linear and the
    sqrt_linear beta schedules, averaged (comfy model_sampling + nodes_model_advanced, timesteps 1000)."""

    ORIGINAL_TIMESTEPS = 50

    def __init__(self, device="cpu"):
        """The table lives on the CPU like ComfyUI's model_sampling buffers: exp / log on the GPU differ from the
        CPU's in the last bit, which moves every step sigma (`ksampler_sigmas`) by one ulp."""
        def distilled(beta_schedule: str):
            if beta_schedule == "linear":
                betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
            else:  # sqrt_linear
                betas = torch.linspace(0.00085, 0.012, 1000, dtype=torch.float64)
            ac = torch.cumprod(1.0 - betas, dim=0)
            sigmas = (((1 - ac) / ac) ** 0.5).float()
            valid = torch.zeros(self.ORIGINAL_TIMESTEPS, dtype=torch.float32)
            for x in range(self.ORIGINAL_TIMESTEPS):
                valid[self.ORIGINAL_TIMESTEPS - 1 - x] = sigmas[1000 - 1 - x * self.skip_steps]
            return valid

        self.skip_steps = 1000 // self.ORIGINAL_TIMESTEPS
        sig = ((distilled("linear") + distilled("sqrt_linear")) / 2).float()
        self.sigmas = sig.to(device)
        self.log_sigmas = sig.log().float().to(device)

    @property
    def sigma_min(self):
        return self.sigmas[0]

    @property
    def sigma_max(self):
        return self.sigmas[-1]

    def timestep(self, sigma: torch.Tensor) -> torch.Tensor:
        dists = sigma.log().to(self.log_sigmas.device) - self.log_sigmas[:, None]
        return (dists.abs().argmin(dim=0).view(sigma.shape) * self.skip_steps + (self.skip_steps - 1)).to(sigma.device)

    def sigma(self, timestep: torch.Tensor) -> torch.Tensor:
        t = timestep.float().to(self.log_sigmas.device)
        t = torch.clamp(((t - (self.skip_steps - 1)) / self.skip_steps).float(), min=0, max=(len(self.sigmas) - 1))
        lo, hi, w = t.floor().long(), t.ceil().long(), t.frac()
        return ((1 - w) * self.log_sigmas[lo] + w * self.log_sigmas[hi]).exp().to(timestep.device)

    def percent_to_sigma(self, percent: float) -> float:
        if percent <= 0.0:
            return 999999999.9
        if percent >= 1.0:
            return 0.0
        return self.sigma(torch.tensor((1.0 - percent) * 999.0)).item()

    # EPS + LCM (comfy model_sampling.EPS, nodes_model_advanced.LCM)
    @staticmethod
    def calculate_input(sigma, x):
        return x / (sigma.view(sigma.shape[:1] + (1,) * (x.ndim - 1)) ** 2 + 1.0) ** 0.5

    def calculate_denoised(self, sigma, model_output, model_input):
        timestep = self.timestep(sigma).view(sigma.shape[:1] + (1,) * (model_output.ndim - 1))
        sigma = sigma.view(sigma.shape[:1] + (1,) * (model_output.ndim - 1))
        x0 = model_input - model_output * sigma
        scaled = timestep * 10.0
        c_skip = 0.5 ** 2 / (scaled ** 2 + 0.5 ** 2)
        c_out = scaled / (scaled ** 2 + 0.5 ** 2) ** 0.5
        return c_out * x0 + c_skip * model_input

    @staticmethod
    def noise_scaling(sigma, noise, latent_image, max_denoise=False):
        sigma = sigma.view(()) if sigma.nelement() == 1 else sigma.view(sigma.shape[:1] + (1,) * (noise.ndim - 1))
        noise = noise * torch.sqrt(1.0 + sigma ** 2.0) if max_denoise else noise * sigma
        noise += latent_image
        return noise


def ksampler_sigmas(schedule: LcmSchedule, steps: int, denoise: float = 1.0) -> torch.Tensor:
    """KSampler.set_steps with scheduler sgm_uniform (comfy samplers.normal_scheduler(sgm=True)), on the CPU."""
    def sgm_uniform(n):
        start = schedule.timestep(schedule.sigma_max)
        end = schedule.timestep(schedule.sigma_min)
        timesteps = torch.linspace(start, end, n + 1)[:-1]
        return torch.FloatTensor([float(schedule.sigma(ts)) for ts in timesteps] + [0.0])

    if denoise is None or denoise > 0.9999:
        return sgm_uniform(steps)
    if denoise <= 0.0:
        return torch.FloatTensor([])
    return sgm_uniform(int(steps / denoise))[-(steps + 1):]


def comfy_noise(latent: torch.Tensor, seed: int) -> torch.Tensor:
    """comfy.sample.prepare_noise: one CPU randn over the whole latent batch from torch.manual_seed(seed)."""
    generator = torch.manual_seed(seed)
    return torch.randn(latent.size(), dtype=latent.dtype, layout=latent.layout, generator=generator, device="cpu")


LOOP_NOISE_SEED_OFFSET = 0x10_0B  # the loop-noise generator's seed = seed + this (its own stream)
LOOP_NOISE_HARMONICS = (1.0, 0.5, 0.25)


def periodic_noise(generator: torch.Generator, n_frames: int, chw, harmonics) -> torch.Tensor:
    """Loop noise (exp `loop_noise`): P_f = Σ_k c_k·(cos(kθ_f)·A_k + sin(kθ_f)·B_k), θ_f = 2π·f/N, with A_k, B_k
    white Gaussian (4, h, w) drawn from `generator` and Σ c_k² = 1 → every frame exactly N(0, I), smooth in time,
    periodic over the N frames (white in space). (N, 4, h, w) float32 on the CPU."""
    c = torch.tensor(harmonics, dtype=torch.float64)
    c = c / c.norm()
    k = torch.arange(1, len(c) + 1, dtype=torch.float64)
    theta = 2 * math.pi * torch.arange(n_frames, dtype=torch.float64)[:, None] * k / n_frames
    w = torch.cat([c * torch.cos(theta), c * torch.sin(theta)], dim=1).float()  # (N, 2K)
    ab = torch.randn((2 * len(c), *chw), generator=generator, dtype=torch.float32)
    return torch.einsum("fj,jchw->fchw", w, ab)


# ---------------------------------------------------------------------------
# ADE looped uniform context windows (animatediff/context.py)
# ---------------------------------------------------------------------------

def ordered_halving(val: int) -> float:
    return int(f"{val:064b}"[::-1], 2) / (1 << 64)


def looped_windows(num_frames: int, step: int, length: int = 16, overlap: int = 5, stride: int = 1,
                   closed_loop: bool = True) -> list[list[int]]:
    """create_windows_uniform_looped: windows of `length`, `overlap` frames shared, offset by ordered_halving(step)."""
    if num_frames < length:
        return [list(range(num_frames))]
    windows = []
    context_stride = min(stride, int(np.ceil(np.log2(num_frames / length))) + 1)
    for context_step in 1 << np.arange(context_stride):
        pad = int(round(num_frames * ordered_halving(step)))
        for j in range(int(ordered_halving(step) * context_step) + pad,
                       num_frames + pad + (0 if closed_loop else -overlap),
                       (length * context_step - overlap)):
            windows.append([e % num_frames for e in range(j, j + length * context_step, context_step)])
    return windows


def even_windows(num_frames: int, step: int, length: int = 16, min_overlap: int = 5) -> list[list[int]]:
    """Windows mode "even" (pipeline.WINDOWS, default since 2026-10-22 at min_overlap 5): the fewest windows that keep
    every overlap ≥ `min_overlap`, k = ⌈n / (length − min_overlap)⌉, their starts spaced evenly round the ring,
    rotated by the same per-step offset as `looped_windows`. min_overlap 5 = today's count, seams spread evenly."""
    if num_frames < length:
        return [list(range(num_frames))]
    k = math.ceil(num_frames / (length - min_overlap))
    pad = int(round(num_frames * ordered_halving(step)))
    return [[(pad + round(j * num_frames / k) + e) % num_frames for e in range(length)] for j in range(k)]


def timing_s(timers: dict) -> dict:
    """`Denoiser.timers` (CUDA event pairs per key) → GPU seconds per key; synchronises."""
    torch.cuda.synchronize()
    return {k: round(sum(a.elapsed_time(b) for a, b in v) / 1000, 3) for k, v in timers.items()}


FUSE = ("flat", "pyramid", "overlap-linear", "gauss-sigma")


def fuse_weights(method: str, length: int, overlap: int, sigma: torch.Tensor) -> list[float]:
    """ADE's fuse methods (context.py create_weights_*): each frame's weight in a window's fused prediction.
    flat = 1 (the graph's); pyramid = 1, 2, …, 8, 8, …, 1; overlap-linear = linear ramps over the `overlap` frames at
    both ends (ADE skips them on an open clip's first / last window, a closed loop has none); gauss-sigma = a Gaussian
    whose std narrows from 9 frames (sigma ≥ 4) to 1 (sigma 0)."""
    if method == "flat":
        return [1.0] * length
    if method == "pyramid":
        return [float(min(i + 1, length - i)) for i in range(length)]
    if method == "overlap-linear":
        w = torch.ones(length)
        w[:overlap] = torch.linspace(1e-37, 1, overlap)
        w[-overlap:] = torch.linspace(1, 1e-37, overlap)
        return w.tolist()
    if method == "gauss-sigma":
        std = 1.0 + 8.0 * (min(4.0, float(sigma.mean())) / 4.0)
        ax = np.linspace(-(length - 1) / 2., (length - 1) / 2., length)
        w = np.exp(-0.5 * np.square(ax) / np.square(std))
        return list(w * ((length + 1) // 2) / np.linalg.norm(w))
    raise ValueError(f"unknown fuse method {method!r}; known: {FUSE}")


# ---------------------------------------------------------------------------
# Per-step model function
# ---------------------------------------------------------------------------

def common_upscale(samples, width: int, height: int, method: str = "nearest-exact"):
    """comfy.utils.common_upscale(crop="center") for 4-D batches."""
    old_w, old_h = samples.shape[-1], samples.shape[-2]
    old_aspect, new_aspect = old_w / old_h, width / height
    x = y = 0
    if old_aspect > new_aspect:
        x = round((old_w - old_w * (new_aspect / old_aspect)) / 2)
    elif old_aspect < new_aspect:
        y = round((old_h - old_h * (old_aspect / new_aspect)) / 2)
    s = samples.narrow(-2, y, old_h - y * 2).narrow(-1, x, old_w - x * 2)
    return F.interpolate(s, size=(height, width), mode=method)


@dataclass
class Control:
    """One ControlNet application (ACN_AdvancedControlNetApply_v2 on positive and negative): `hint` is the full
    clip's control images (frames, 3, H, W) in [0, 1]."""
    model: object
    hint: torch.Tensor
    strength: float
    start_percent: float = 0.0
    end_percent: float = 1.0
    sigma_range: tuple = ()


@dataclass
class Motion:
    """ADE_ApplyAnimateDiffModel: the injected modules' shared state + flag, and its keyframe-free settings."""
    state: object          # motion.MotionState
    enabled: list          # motion.inject's flag
    scale: float = 1.0
    effect: float = 1.0
    start_percent: float = 0.0
    end_percent: float = 1.0
    sigma_range: tuple = ()


@dataclass
class Denoiser:
    unet: object
    schedule: LcmSchedule
    positive: torch.Tensor           # (1, 77, 768) fp32 text conditioning
    negative: torch.Tensor
    cfg: float = 1.0
    cfg_steps: int | None = None     # cfg for steps < cfg_steps, then exactly 1.0 (ADE cfg keyframes); None = all
    nag: dict | None = None          # NAG settings (render.nag_settings; attention.nag), production default; None = off
    nag_steps: int | None = None     # NAG for steps < nag_steps, then off; None = all
    attn: AttnState = field(default_factory=AttnState)
    motion: Motion | None = None
    control: Control | None = None
    context_length: int = 16         # ADE_LoopedUniformContextOptions; 0 = no context windows
    context_overlap: int = 5
    fuse: str = "flat"               # how overlapping windows' predictions are averaged (fuse_weights)
    dtype: torch.dtype = torch.float16
    trace: list | None = None        # debugging: (input x, sigma, context, denoised) per UNet call
    windows: dict | None = None      # {"mode": "even", "min_overlap": k} = `even_windows`; None / "ade" = ADE's
    cn_once: bool = True             # ControlNet once per frame per step, sliced per window (`_control_all`);
                                     # False = once per window (ADE / ACN's way; same pixels, ≈ 1 s slower at HD)
    timers: dict | None = None       # exp: CUDA event pairs per "control" / "unet" call (`timing_s`); None = off

    def prepare(self) -> None:
        """ADGS.initialize: the percent ranges → sigmas (model_sampling.percent_to_sigma)."""
        for part in (self.motion, self.control):
            if part is not None:
                part.sigma_range = (self.schedule.percent_to_sigma(part.start_percent),
                                    self.schedule.percent_to_sigma(part.end_percent))

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor, step: int) -> torch.Tensor:
        """evolved_sampling_function: (frames, 4, h, w) float32 + per-frame sigmas → the CFG'd denoised latent."""
        cfg = self.cfg if self.cfg_steps is None or step < self.cfg_steps else 1.0
        self.attn.nag = self.nag if self.nag and (self.nag_steps is None or step < self.nag_steps) else None
        if self.attn.nag is not None:
            self.attn.nag_context = self.negative.to(self.unet.device, self.dtype)
        use_uncond = not math.isclose(cfg, 1.0)
        n = x.shape[0]
        sliding = self.context_length and n > self.context_length
        if self.motion is not None:
            self._motion_step(sigma)
        if not sliding:
            cond, uncond = self._calc_cond_batch(x, sigma, None, n, use_uncond)
        else:
            cond = torch.zeros_like(x)
            uncond = torch.zeros_like(x)
            counts = torch.zeros((n, 1, 1, 1), device=x.device)
            tiling = self.windows or {}
            if tiling.get("mode", "ade") == "even":
                wins = even_windows(n, step, self.context_length, tiling.get("min_overlap", self.context_overlap))
            else:
                wins = looped_windows(n, step, self.context_length, self.context_overlap)
            pre = self._control_all(x, sigma, use_uncond) if self.cn_once else None
            for idxs in wins:
                c, u = self._calc_cond_batch(x[idxs], sigma[idxs], idxs, n, use_uncond, pre)
                w = torch.Tensor(fuse_weights(self.fuse, len(idxs), self.context_overlap, sigma))
                w = w.to(device=x.device).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                cond[idxs] += c * w
                uncond[idxs] += u * w
                counts[idxs] += w
            cond /= counts
            uncond /= counts
        return uncond + (cond - uncond) * cfg

    def _motion_step(self, sigma):
        """MotionModelGroup.prepare_current_keyframe: scale always; effect only inside the sigma range."""
        m = self.motion
        m.state.scale = 1.0 if m.scale is None or math.isclose(m.scale, 1.0) else m.scale
        curr_t = sigma[0]
        if curr_t > m.sigma_range[0] or curr_t < m.sigma_range[1]:
            m.state.effect = 0.0
        else:
            m.state.effect = None if math.isclose(m.effect, 1.0) else m.effect

    @contextmanager
    def _timed(self, key):
        if self.timers is None:
            yield
            return
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        yield
        b.record()
        self.timers.setdefault(key, []).append((a, b))

    def _calc_cond_batch(self, x, sigma, idxs, full_length, use_uncond, pre=None):
        """comfy _calc_cond_batch for [cond, uncond] on one window: one UNet call over the chunks (uncond first),
        returns (cond, uncond) denoised; the missing uncond is the 0 that comfy's 0 / 1e-37 gives. `pre`: every frame's
        ControlNet residuals from `_control_all` (sliced to `idxs` here) instead of running it on this window."""
        chunks = [1, 0] if use_uncond else [0]
        f = x.shape[0]
        input_x = torch.cat([x] * len(chunks))
        sig = torch.cat([sigma] * len(chunks))
        context = torch.cat([(self.positive, self.negative)[c].expand(f, -1, -1) for c in chunks])
        st = self.attn
        st.cond_or_uncond, st.original_shape = chunks, tuple(input_x.shape)
        st.sub_idxs, st.full_length = idxs, full_length
        if self.motion is not None:
            self.motion.state.video_length = f
        xc = self.schedule.calculate_input(sig, input_x).to(self.dtype)
        t = self.schedule.timestep(sig).float()
        ctx = context.to(self.dtype)
        if pre is not None:
            residuals = [r[:, idxs].reshape(-1, *r.shape[2:]) for r in pre[0]], \
                pre[1][:, idxs].reshape(-1, *pre[1].shape[2:])
        else:
            with self._timed("control"):
                residuals = self._control(input_x, sig, ctx, idxs, len(chunks))
        kwargs = {}
        if residuals is not None:
            kwargs = {"down_block_additional_residuals": residuals[0], "mid_block_additional_residual": residuals[1]}
        with self._timed("unet"):
            eps = self.unet(xc, t, encoder_hidden_states=ctx, return_dict=False, **kwargs)[0].float()
        out = self.schedule.calculate_denoised(sig, eps, input_x)
        if self.trace is not None:
            self.trace.append({"x": input_x.cpu(), "sigma": sig.cpu(), "c": context.cpu(), "out": out.cpu()})
        out = out.chunk(len(chunks))
        by = dict(zip(chunks, out, strict=True))
        return by[0], by.get(1, torch.zeros_like(x))

    def _control_all(self, x, sigma, use_uncond):
        """`cn_once` (default since 2026-10-22, window-tiling Part B): ControlNet is 2-D, so a frame's residuals don't
        depend on its window. Runs it once per frame, in consecutive context_length-frame chunks (the last one wraps
        round the ring, so every call has a window's batch shape) → (down list, mid), each (n_chunks, n, ...) in
        `_calc_cond_batch`'s [uncond, cond] order; None while the ControlNet is off at this sigma."""
        c = self.control
        if c is None or sigma[0] > c.sigma_range[0] or sigma[0] < c.sigma_range[1]:
            return None
        chunks = [1, 0] if use_uncond else [0]
        n, L = x.shape[0], self.context_length
        downs = mid = None
        with self._timed("control"):
            for s in range(0, n, L):
                idxs = [(s + e) % n for e in range(L)]
                input_x = torch.cat([x[idxs]] * len(chunks))
                sig = torch.cat([sigma[idxs]] * len(chunks))
                ctx = torch.cat([(self.positive, self.negative)[k].expand(L, -1, -1) for k in chunks]).to(self.dtype)
                d, m = self._control(input_x, sig, ctx, idxs, len(chunks))
                if downs is None and not self._store_fits([*d, m], n, L):
                    self.cn_once = False  # sticky for this sampler: per-window ControlNet, same pixels
                    return None
                if downs is None:
                    downs = [r.new_empty((len(chunks), n, *r.shape[1:])) for r in d]
                    mid = m.new_empty((len(chunks), n, *m.shape[1:]))
                take = min(L, n - s)
                for full, r in zip([*downs, mid], [*d, m], strict=True):
                    full[:, s:s + take] = r.view(len(chunks), L, *r.shape[1:])[:, :take]
        return downs, mid

    @staticmethod
    def _store_fits(first: list, n: int, L: int) -> bool:
        """`cn_once` keeps every frame's residuals on the GPU (≈ 50 MB per frame at 1 MP): ≈ 10 GB for a 24 s render,
        which a 24 GB card can't hold next to its models. True if the whole store fits in free VRAM (driver free +
        the allocator's cached slack) minus TEXTUREFLOW_CN_ONCE_HEADROOM_GB (default 4: the window's UNet pass);
        else `_control_all` falls back to once per window (docs/reference/local-gpu.md)."""
        need = sum(r.numel() * r.element_size() for r in first) * n / L
        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        headroom = float(os.environ.get("TEXTUREFLOW_CN_ONCE_HEADROOM_GB", 4)) * 1e9
        if need + headroom <= free:
            return True
        print(f"[sampling] cn_once off: residual store {need / 1e9:.1f} GB + {headroom / 1e9:.0f} GB headroom > "
              f"{free / 1e9:.1f} GB free; ControlNet per window", flush=True)
        return False

    def _control(self, input_x, sig, ctx, idxs, n_chunks):
        """ACN ControlNetAdvanced.sliding_get_control + control_merge_inject (no masks, weights 1)."""
        c = self.control
        if c is None:
            return None
        if sig[0] > c.sigma_range[0] or sig[0] < c.sigma_range[1]:
            return None
        hint = c.hint if idxs is None else c.hint[idxs]
        hint = common_upscale(hint, input_x.shape[3] * 8, input_x.shape[2] * 8).to(input_x.device, self.dtype)
        if hint.shape[0] != input_x.shape[0]:
            hint = hint.repeat(n_chunks, 1, 1, 1)[:input_x.shape[0]]
        xc = self.schedule.calculate_input(sig, input_x)
        t = self.schedule.timestep(sig)
        down, mid = c.model(xc.to(self.dtype), t.to(self.dtype), encoder_hidden_states=ctx, controlnet_cond=hint,
                            return_dict=False)
        down = [d * c.strength for d in down]
        return down, mid * c.strength


# ---------------------------------------------------------------------------
# The sampler
# ---------------------------------------------------------------------------

def reshape_mask(mask: torch.Tensor, shape) -> torch.Tensor:
    """comfy.utils.reshape_mask for 4-D latents: bilinear to the latent size, channels repeated."""
    m = F.interpolate(mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])), size=shape[2:], mode="bilinear")
    if m.shape[1] < shape[1]:
        m = m.repeat((1, shape[1], 1, 1))[:, :shape[1]]
    if m.shape[0] < shape[0]:
        m = m.repeat((math.ceil(shape[0] / m.shape[0]), 1, 1, 1))[:shape[0]]
    return m


def sample(denoiser: Denoiser, latent: torch.Tensor, seed: int, sigmas: torch.Tensor, noise_mask=None,
           differential: bool = True, callback=None, loop_noise: dict | None = None) -> torch.Tensor:
    """KSampler(lcm) on `latent` (unscaled VAE latent, or zeros) → the sampled latent, unscaled (like the node's
    output). `noise_mask`: SetLatentNoiseMask's mask (frames, H, W) or None; `differential`:
    DifferentialDiffusion(strength=1) thresholds it per step. `callback(i, total)` after each step.
    `loop_noise` (exp knob, lab): {rho, per_step, harmonics} mixes `periodic_noise` into the start noise and the
    re-noise after step i < per_step (True = every step) as √(1−ρ)·today's + √ρ·periodic; None draws nothing extra
    (today's pixels). Without a diffusion mask the start noise is a no-op: the white mask blurs to 0.9999998, step
    0's DifferentialDiffusion threshold is exactly 1.0, so m = 0 and step 0's result is replaced by the latent; the
    first re-noise (per_step 1) is the effective start noise."""
    dev = denoiser.unet.device
    sched = denoiser.schedule
    noise = comfy_noise(latent, seed)
    mix = None
    if loop_noise:
        rho = float(loop_noise["rho"])
        loop_gen = torch.Generator().manual_seed(seed + LOOP_NOISE_SEED_OFFSET)
        harmonics = loop_noise.get("harmonics", LOOP_NOISE_HARMONICS)

        def mix(indep):
            p = periodic_noise(loop_gen, indep.shape[0], indep.shape[1:], harmonics).to(indep.device, indep.dtype)
            return math.sqrt(1 - rho) * indep + math.sqrt(rho) * p

        noise = mix(noise)
        per_step = loop_noise.get("per_step", False)
        mixed_steps = len(sigmas) if per_step is True else int(per_step)
    noise = noise.to(dev)
    latent = latent.to(dev)
    sigmas = sigmas.to(dev)
    if torch.count_nonzero(latent) > 0:
        latent = latent * SCALE_FACTOR
    mask = reshape_mask(noise_mask, latent.shape).to(dev) if noise_mask is not None else None
    denoiser.prepare()
    max_sigma, s0 = float(sched.sigma_max), float(sigmas[0])
    max_denoise = math.isclose(max_sigma, s0, rel_tol=1e-05) or s0 > max_sigma
    x = sched.noise_scaling(sigmas[0], noise, latent, max_denoise)
    generator = torch.Generator(device=x.device)
    generator.manual_seed(seed)
    s_in = x.new_ones([x.shape[0]])
    ts_to, ts_from = sched.timestep(sched.sigma_min), sched.timestep(sigmas[0])
    if sigmas[-1] > sched.sigma_min:
        ts_to = sched.timestep(sigmas[-1])
    n_steps = len(sigmas) - 1
    for i in range(n_steps):
        sigma = sigmas[i] * s_in
        if mask is not None:  # KSamplerX0Inpaint (+ DifferentialDiffusion's denoise_mask_function)
            m = mask
            if differential:
                threshold = (sched.timestep(sigma[0]) - ts_to) / (ts_from - ts_to)
                m = (mask >= threshold).to(mask.dtype)
            keep = 1. - m
            x = x * m + sched.noise_scaling(sigma, noise, latent) * keep
        denoised = denoiser(x, sigma, i)
        if mask is not None:
            denoised = denoised * m + latent * keep
        x = denoised
        if sigmas[i + 1] > 0:
            step_noise = torch.randn(x.size(), dtype=x.dtype, layout=x.layout, device=x.device, generator=generator)
            x = sched.noise_scaling(sigmas[i + 1], mix(step_noise) if mix and i < mixed_steps else step_noise, x)
        if callback:
            callback(i + 1, n_steps)
    return x.to(torch.float32) / SCALE_FACTOR

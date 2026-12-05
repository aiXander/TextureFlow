"""texture_flow() steps 6–11 without ComfyUI: weights → conditioning → start latent → the LCM first pass.

`Models` names every weight as a `tflab.manager.Need` and gets it from its `ModelManager` (loaded once, kept while
the budget allows, prefetched in parallel by `pipeline.texture_flow`); `first_pass`
takes what steps 1–5 already computed (style images, style masks, control frames, hint, noise mask) and returns
the sampled latent, unscaled, exactly where ComfyUI's KSampler [205] hands it to VAEDecode [207].

Each argument maps to one graph node or constant (`pipeline.py` names in brackets): the IP-Adapter slots
[84..106] (one per style, weight IPADAPTER_WEIGHT, "V only", the style's k-means mask), the ControlNet
[134, 133] (strength, start 0, end CN_END_PERCENT, both cond and uncond), AnimateLCM [194..204] (motion_scale,
effect MOTION_EFFECT, off after AD_END_PERCENT, looped 16 / 5 windows), the start latent [121, 123, 120, 126,
409] (VAE-encoded control frames, the empty latent inside the diffusion mask when denoise ≈ 1) and KSampler
lcm / sgm_uniform with DifferentialDiffusion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from tflab.manager import ModelManager, Need
from tflab.native import models as M
from tflab.native.attention import AttnState, IPSlot, set_unet_processors
from tflab.native.ipadapter import CLIPVisionH, IPAdapterPlus
from tflab.native.motion import MotionModel, inject
from tflab.native.sampling import Control, Denoiser, LcmSchedule, Motion, ksampler_sigmas, sample

CLIP_VISION = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"   # IPAdapterUnifiedLoader "PLUS (high strength)"
IPADAPTER = "ip-adapter-plus_sd15.safetensors"
EMBEDDINGS = ("NEG_EMBED_STABLE_YOGI_V3", "FastNegativeV2")    # `embedding:<name>` in the lab's negatives


@dataclass
class Stack:
    """One checkpoint ready to sample: UNet (LoRA merged, motion injected, ComfyUI attention processors), VAE,
    text encoder, and the per-call state its processors and motion modules read."""
    sd: M.SD15
    attn: AttnState
    motion: MotionModel
    motion_on: list = field(default_factory=lambda: [True])


def _import_hf() -> None:
    """The loaders' first imports, in the calling thread before background loads start (`Need.pre`)."""
    import diffusers.loaders.single_file_utils  # noqa: F401
    import safetensors.torch  # noqa: F401
    from diffusers import ControlNetModel, UNet2DConditionModel  # noqa: F401
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer  # noqa: F401


class Models:
    """The native weights, from the ComfyUI-layout weights tree at `root` (models/<folder>/<name>). Each one is a
    `Need` (`need_stack` / `need_controlnet` / `need_ipadapter`) that `manager` loads and keeps; without one
    (native/slices.py) a private `ModelManager` loads on first use and keeps one checkpoint at a time, as before."""

    def __init__(self, root: str, motion_model: str = "AnimateLCM_sd15_t2v.ckpt",
                 lora: str | None = "AnimateLCM_sd15_t2v_lora.safetensors", manager: ModelManager | None = None):
        self.root, self.motion_name, self.lora = root, motion_model, lora
        self.manager = manager if manager is not None else ModelManager()
        self.schedule = LcmSchedule()

    def path(self, folder: str, name: str) -> str:
        return M.weight(self.root, folder, name)

    def need_stack(self, checkpoint: str) -> Need:
        """The checkpoint (UNet + AnimateLCM LoRA, VAE, CLIP text + TI embeddings) with the motion module injected."""
        files = (self.path("checkpoints", checkpoint), self.path("animatediff_models", self.motion_name),
                 *((self.path("loras", self.lora),) if self.lora else ()))
        return Need(f"stack:{checkpoint}", lambda: self._load_stack(checkpoint), files=files, pre=_import_hf,
                    measure=lambda st: (st.sd.unet, st.sd.vae.model, st.sd.text.model, st.motion))

    def need_controlnet(self, name: str) -> Need:
        return Need(f"controlnet:{name}", lambda: M.load_controlnet(self.path("controlnet", name)),
                    files=(self.path("controlnet", name),), pre=_import_hf)

    def need_ipadapter(self) -> Need:
        """CLIP-ViT-H + IP-Adapter plus (IPAdapterUnifiedLoader "PLUS (high strength)")."""
        return Need("ipadapter", self._load_ipadapter, pre=_import_hf,
                    files=(self.path("clip_vision", CLIP_VISION), self.path("ipadapter", IPADAPTER)))

    def stack(self, checkpoint: str) -> Stack:
        return self.manager.get(self.need_stack(checkpoint))

    def _load_stack(self, checkpoint: str) -> Stack:
        # the motion module is its own 1.8 GB file: read beside the checkpoint when a job prefetches
        motion = self.manager.background(
            lambda: MotionModel.load(self.path("animatediff_models", self.motion_name), device=M.device()))
        embeddings = {n: p for n in EMBEDDINGS
                      if (p := self._embedding(n)) is not None}
        sd = M.load_checkpoint(self.path("checkpoints", checkpoint), f"{self.root}/comfy/sd1_tokenizer",
                               lora=self.path("loras", self.lora) if self.lora else None, embeddings=embeddings)
        attn = AttnState()
        set_unet_processors(sd.unet, attn)
        st = Stack(sd=sd, attn=attn, motion=motion.result())
        st.motion_on = inject(sd.unet, st.motion)
        return st

    def _embedding(self, name: str) -> str | None:
        from pathlib import Path

        for ext in (".pt", ".safetensors"):
            p = Path(self.path("embeddings", name + ext))
            if p.exists():
                return str(p)
        return None

    def controlnet(self, name: str):
        return self.manager.get(self.need_controlnet(name))

    def ipadapter(self) -> IPAdapterPlus:
        return self.manager.get(self.need_ipadapter())

    def _load_ipadapter(self) -> IPAdapterPlus:
        cv = CLIPVisionH.load(self.path("clip_vision", CLIP_VISION), device=M.device())
        return IPAdapterPlus(self.path("ipadapter", IPADAPTER), cv, device=M.device())


def composite_masked(destination: torch.Tensor, source: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """LatentCompositeMasked at (0, 0), resize_source False (comfy_extras/nodes_mask.py::composite)."""
    import math

    def to_batch(t, n):
        if t.shape[0] > n:
            return t.narrow(0, 0, n)
        if t.shape[0] < n:
            return t.repeat([math.ceil(n / t.shape[0])] + [1] * (t.ndim - 1)).narrow(0, 0, n)
        return t

    destination = destination.clone()
    source = to_batch(source.to(destination.device), destination.shape[0])
    if mask is None:
        mask = torch.ones_like(source)
    else:
        mask = mask.to(destination.device, copy=True)
        mask = F.interpolate(mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])),
                             size=(source.shape[-2], source.shape[-1]), mode="bilinear")
        mask = to_batch(mask, source.shape[0])
    return mask * source + (torch.ones_like(mask) - mask) * destination


@dataclass
class ControlSpec:
    controlnet: str          # weights file name (pipeline.CONTROLNETS)
    hint: torch.Tensor       # (frames, H, W, 3) in [0, 1], the preprocessor's output looped to n_frames
    strength: float
    end_percent: float = 1.0


NAG_KEYS = {"scale", "tau", "alpha", "where", "fraction", "mid", "latent_pass"}


def nag_settings(nag: dict | None, steps: int) -> tuple[dict | None, int | None]:
    """NAG settings (pipeline's default or exp `nag`; docs/reference/native.md "Guidance: NAG") →
    (Denoiser.nag, Denoiser.nag_steps): NAG on the first `fraction` of the steps (rounded like cfg_fraction), the
    paper's SD1.5 values for missing keys."""
    if not nag:
        return None, None
    unknown = set(nag) - NAG_KEYS
    if unknown:
        raise ValueError(f"unknown nag key(s) {sorted(unknown)}; known: {sorted(NAG_KEYS)}")
    if nag.get("where", "all") not in ("all", "ip", "text"):
        raise ValueError(f"nag where must be all | ip | text, not {nag['where']!r}")
    cfg = {"scale": 2.0, "tau": 2.5, "alpha": 0.375, "where": "all", "mid": True, **nag}
    return cfg, math.floor(cfg.get("fraction", 1.0) * steps + 0.5)


def path_slots(embeds: list[tuple], style_fields: dict, ip_weight: float, ip_weight_type: str, dev,
               ipa: IPAdapterPlus | None = None, styles: torch.Tensor | None = None) -> list[IPSlot]:
    """Lab style paths (docs/TODO/style-fields.md phase 3) → the IP slots. `embeds`: (cond, uncond) per style;
    `style_fields`: "regions" = one mask per region ((frames, H, W)), "weights" = per region its (frames, n_styles)
    envelope (`fields.envelopes`), "blend":
    - "attention": one slot per style, mask = Σ over regions of region mask × that style's envelope (a sum of
      attention outputs, like today's borders, now also over time);
    - "lerp" / "slerp": one slot per region whose embedding moves per frame (`fields.blend_embeds`);
    - "clip": the same, but the per-frame mix is a lerp of CLIP's hidden states (`ipa.hidden` of `styles`), each frame
      then through the Resampler (`ipa.project`): the in-between style is what the Resampler makes of a mixed image
      feature, not a mix of two finished token sets.
    Without paths (every region holds one style) both equal today's slots."""
    from tflab import fields

    regions, weights, how = style_fields["regions"], style_fields["weights"], style_fields["blend"]
    uncond = embeds[0][1]  # the zero image's embeds: the same for every style
    slots = []
    if how == "attention":
        for i, (cond, unc) in enumerate(embeds):
            if not any(bool((w[:, i] > 0).any()) for w in weights):
                continue
            mask = sum(r.float() * w[:, i].to(r.device).reshape(-1, 1, 1)
                       for r, w in zip(regions, weights, strict=True))
            slots.append(IPSlot(cond, unc, ip_weight, mask.to(dev, torch.float16), ip_weight_type))
        return slots
    stacked = torch.cat([c for c, _ in embeds])  # (n_styles, 16, 768)
    hidden = torch.cat([ipa.hidden(styles[i:i + 1]) for i in range(len(embeds))]) if how == "clip" else None
    for r, w in zip(regions, weights, strict=True):
        used = torch.nonzero((w > 0).any(dim=0)).flatten().tolist()
        if len(used) == 1:
            cond = stacked[used[0]:used[0] + 1]
        elif how == "clip":
            mixed = torch.einsum("fs,std->ftd", w.to(hidden.device, torch.float32), hidden.float())
            cond = ipa.project(mixed.to(hidden.dtype))
        else:
            cond = fields.blend_embeds(stacked, w, how)
        slots.append(IPSlot(cond, uncond, ip_weight, r.to(dev, torch.float16), ip_weight_type))
    return slots


def _denoiser(models: Models, st: Stack, *, styles, style_masks, n_styles: int, cfg: float, motion_scale: float,
              motion_effect: float, motion_end: float, ip_weight: float, negative_text: str,
              control: ControlSpec | None, use_motion: bool, context_length: int, trace,
              fuse: str = "flat", prompt: str = "", ip_weight_type: str = "linear", windows: dict | None = None,
              cn_once: bool = True, timers: dict | None = None, style_blend: str = "attention",
              style_fields: dict | None = None) -> Denoiser:
    """Steps 6–9: prompts, the IP-Adapter slots, the ControlNet, AnimateLCM → the per-step model function.
    Lab (docs/TODO/style-fields.md): `style_blend` "tokens" = one softmax over every slot's tokens
    (`attention.UNetAttnProcessor._joint`); `style_fields` = per-region style paths (`path_slots`)."""
    sd = st.sd
    dev = M.device()
    # -- 6. prompts
    positive = sd.text(prompt)
    negative = sd.text(negative_text)
    # -- 7. IP-Adapter slots (one per style; the graph's empty extra slots add exactly 0)
    st.attn.slots = []
    st.attn.blend = style_blend
    if styles is not None and style_fields is not None:
        ipa = models.ipadapter()
        st.attn.to_kvs = ipa.to_kvs
        st.attn.slots = path_slots([ipa.embeds(styles[i:i + 1]) for i in range(n_styles)], style_fields, ip_weight,
                                   ip_weight_type, dev, ipa, styles)
    elif styles is not None:
        ipa = models.ipadapter()
        st.attn.to_kvs = ipa.to_kvs
        for i in range(n_styles):
            cond, uncond = ipa.embeds(styles[i:i + 1])
            st.attn.slots.append(IPSlot(cond, uncond, ip_weight, style_masks[i].to(dev, torch.float16),
                                         ip_weight_type))
    # -- 8. ControlNet
    ctrl = None
    if control is not None:
        ctrl = Control(models.controlnet(control.controlnet), control.hint.movedim(-1, 1), control.strength,
                       0.0, control.end_percent)
    # -- 9. AnimateLCM
    st.motion_on[0] = use_motion
    motion = Motion(st.motion.state, st.motion_on, motion_scale, motion_effect, 0.0, motion_end) if use_motion \
        else None
    return Denoiser(sd.unet, models.schedule, positive, negative, cfg=cfg, attn=st.attn, motion=motion,
                    control=ctrl, context_length=context_length, fuse=fuse, trace=trace, windows=windows,
                    cn_once=cn_once, timers=timers)


def first_pass(models: Models, *, checkpoint: str, styles: torch.Tensor | None, style_masks, n_styles: int,
               control_fit: torch.Tensor, noise_mask: torch.Tensor | None, denoise: float, steps: int, seed: int,
               cfg: float, motion_scale: float, motion_effect: float, motion_end: float, ip_weight: float,
               negative_text: str, control: ControlSpec | None = None, full_denoise_at: float = 0.999,
               cfg_steps: int | None = None, fuse: str = "flat", nag: dict | None = None,
               use_motion: bool = True, context_length: int = 16, callback=None,
               trace: list | None = None, loop_noise: dict | None = None, prompt: str = "",
               ip_weight_type: str = "linear", windows: dict | None = None, cn_once: bool = True,
               timers: dict | None = None, style_blend: str = "attention",
               style_fields: dict | None = None) -> torch.Tensor:
    """Steps 6–11 up to the sampled latent (unscaled fp32, on the GPU). `styles` None = no IP-Adapter;
    `noise_mask` None = no SetLatentNoiseMask (diffuse everywhere); `cfg_steps` = cfg only for the first that many
    steps, then 1.0 (None = throughout). `nag`: NAG settings (`nag_settings`), None = off. `windows` / `cn_once` /
    `timers`: see `Denoiser`."""
    st = models.stack(checkpoint)
    den = _denoiser(models, st, styles=styles, style_masks=style_masks, n_styles=n_styles, cfg=cfg,
                    motion_scale=motion_scale, motion_effect=motion_effect, motion_end=motion_end,
                    ip_weight=ip_weight, negative_text=negative_text, control=control, use_motion=use_motion,
                    context_length=context_length, trace=trace, fuse=fuse, prompt=prompt,
                    ip_weight_type=ip_weight_type, windows=windows, cn_once=cn_once, timers=timers,
                    style_blend=style_blend, style_fields=style_fields)
    den.cfg_steps = cfg_steps
    den.nag, den.nag_steps = nag_settings(nag, steps)
    # -- 10. start latent
    shape_latent = st.sd.vae.encode(control_fit)
    source = torch.zeros_like(shape_latent) if denoise >= full_denoise_at else shape_latent
    latent = composite_masked(shape_latent, source, noise_mask)
    # -- 11. KSampler
    sigmas = ksampler_sigmas(models.schedule, steps, denoise)
    try:
        return sample(den, latent, seed, sigmas, noise_mask=noise_mask, callback=callback, loop_noise=loop_noise)
    finally:  # the slots' masks (≈ 383 MB fp16 per style at 24 s / 1 MP) would stay on the resident Stack
        st.attn.slots = []


def latent_pass(models: Models, *, checkpoint: str, frames: torch.Tensor, styles: torch.Tensor | None, style_masks,
                n_styles: int, steps: int, denoise: float, seed: int, cfg: float, motion_scale: float,
                motion_effect: float, motion_end: float, ip_weight: float, negative_text: str,
                fuse: str = "flat", nag: dict | None = None, callback=None,
                loop_noise: dict | None = None, prompt: str = "", ip_weight_type: str = "linear",
                windows: dict | None = None, style_blend: str = "attention",
                style_fields: dict | None = None) -> torch.Tensor:
    """Step 12's KSampler [232]: the upscaled frames VAE-encoded, re-sampled at `denoise` by the first pass's
    model (IP-Adapter, AnimateLCM, windows) without ControlNet or noise mask → the latent, unscaled."""
    st = models.stack(checkpoint)
    den = _denoiser(models, st, styles=styles, style_masks=style_masks, n_styles=n_styles, cfg=cfg,
                    motion_scale=motion_scale, motion_effect=motion_effect, motion_end=motion_end,
                    ip_weight=ip_weight, negative_text=negative_text, control=None, use_motion=True,
                    context_length=16, trace=None, fuse=fuse, prompt=prompt, ip_weight_type=ip_weight_type,
                    windows=windows, style_blend=style_blend, style_fields=style_fields)
    if nag and nag.get("latent_pass"):
        den.nag, den.nag_steps = nag_settings(nag, steps)
    sigmas = ksampler_sigmas(models.schedule, steps, denoise)
    latent = st.sd.vae.encode(frames)
    del frames  # the caller holds no other reference (pipeline step 12): ≈ 3 GB at 24 s / 1536 px
    try:
        return sample(den, latent, seed, sigmas, noise_mask=None, callback=callback, loop_noise=loop_noise)
    finally:
        st.attn.slots = []


def decode(models: Models, checkpoint: str, latent: torch.Tensor) -> torch.Tensor:
    """VAEDecode [207]: (frames, H, W, 3) in [0, 1] on the CPU."""
    return models.stack(checkpoint).sd.vae.decode(latent)

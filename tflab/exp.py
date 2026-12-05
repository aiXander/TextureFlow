"""Lab-only experiment overrides for `pipeline.texture_flow(exp=...)` (docs/reference/lab.md, "Experiment batches").

`exp` is a flat dict of knobs; every knob is optional and an absent knob means production behaviour, so
`exp=None` / `{}` renders exactly what production renders. Production (`deploy.py`) never passes one; only
`lab.py` does (`Lab.render(args, files, exp)`). Unknown keys raise, so a typo can't silently render the control.

GPU-side helpers the knobs need (TCD sampler, reference ControlNet, RIFE 4.26 loading) live here too, imported lazily so
this module stays importable without torch.
"""

from __future__ import annotations

# knob → what it does (the pipeline step it touches)
KNOBS = {
    # 6–12 the whole diffusion
    "native": "steps 6–12 through tflab/native (default; latents bit-identical); False = the ComfyUI nodes (lab). "
              "Unset, any knob outside pipeline.NATIVE_KNOBS picks the ComfyUI nodes",
    # 1 / 11 first pass
    "width": "first-pass width, overrides the validated arg (may be off the spec's 32-step: 768×432 = 16:9)",
    "height": "first-pass height (see width)",
    "steps": "first-pass steps, replaces the n_steps·denoise^0.75 formula",
    "steps_delta": "added to the formula's step count (Q6: steps − 2)",
    "cfg": "first-pass cfg (its first cfg_fraction of steps; exactly 1.0 skips the uncond pass); with guidance 'cfg' "
           "default pipeline.CFG_SCHEDULE, with NAG 1.0 (> 1 = cfg + NAG)",
    "cfg_fraction": "share of first-pass steps at cfg, then 1.0 (1.0 = throughout, the graph)",
    "cfg_hi_steps": "S1: cfg for exactly the first k first-pass steps, then 1.0 (overrides cfg_fraction)",
    "guidance": "'cfg' = the pre-NAG cfg schedule (pipeline.CFG_SCHEDULE) instead of NAG; parity sets it",
    "nag": "dict replacing production's NAG settings ({} = no guidance; native only; native/render.py nag_settings): "
           "scale φ (default the arg nag_scale), tau τ, alpha α, "
           "where all | ip | text, fraction of first-pass steps, mid (middle block's text), latent_pass "
           "(docs/reference/native.md \"Guidance: NAG\")",
    "sampler": "first-pass sampler_name (default lcm; 'tcd' = TCD, gamma from tcd_gamma)",
    "tcd_gamma": "TCD stochasticity γ (1.0 ≈ lcm)",
    "scheduler": "first-pass scheduler (default sgm_uniform)",
    # 4 / 7 style fields (docs/TODO/style-fields.md; native only, except style_softness)
    "style_softness": "style-region border width: the k-means masks' blur σ as a fraction of the short side "
                      "(default 0.1 = KMEANS_SOFTNESS; 0 = hard borders)",
    "style_blend": "'tokens' = every cross-attention attends once over all styles' IP tokens, biased per pixel by "
                   "log(mask) (a mix in conditioning space at borders); default 'attention' = a sum of one masked "
                   "attention per style",
    "style_paths": "regions that cycle through styles over the loop (tflab/fields.py): 'crossfade' = the whole frame "
                   "through every style in order and back; '1>2, 3' = region 1 cycles style 1 → 2 → 1, region 2 holds "
                   "style 3 (k-means clusters = regions)",
    "style_path_blend": "how a path mixes styles: 'attention' (default; per-style slots, envelopes on the masks) | "
                        "'lerp' | 'slerp' (one slot per region, its IP embedding interpolated per frame) | 'clip' (the "
                        "same, interpolating CLIP's hidden states before the Resampler)",
    "style_hold": "share of each path segment held at 100 % before the cosine fade (default 0: always moving)",
    "style_field": "phase 4: style regions generated as looping fields instead of band animation + k-means "
                   "(tflab/fields.py; ignores mapping_mode, borders still from style_softness): 'flow_noise' = "
                   "drifting organic blobs (seeded by the render seed) | 'edge_grow' = bands following the "
                   "diffusion mask's outline (else the frame border), growing inward over the loop",
    # 6 base model
    "base_model": "checkpoint path under models/checkpoints/ outside the spec's choices (lab-only SD1.5, e.g. "
                  "'SD15x/toonyou_beta6.safetensors'; explore02)",
    "vae": "VAE file under models/vae/ instead of the checkpoint's baked VAE",
    "negative": "'yogi' = + NEG_EMBED_STABLE_YOGI_V3 (the graph's), 'fastneg' = + FastNegativeV2; default none (L2)",
    "lcm_lora": "False drops the AnimateLCM LoRA (B2 Lightning)",
    # 7 IP-Adapter
    "ip_slots": "'all' = the graph's 6 chained slots, empty ones under empty masks (pre-S5 behaviour)",
    "ipa": "dict of extra IPAdapterAdvanced inputs (weight_type, embeds_scaling, layer_weights, enhance_tiles, "
           "enhance_ratio) + neg_noise = IPAdapterNoise inputs for image_negative (Q5)",
    # 8 ControlNet
    "controlnet_model": "ControlNet weights file instead of CONTROLNETS[preprocessor1]",
    "cn_end_percent": "ControlNet end_percent (default pipeline.CN_END_PERCENT)",
    "hint": "'raw' = the fitted control input itself is the hint (no preprocessor; seg ControlNets)",
    "reference": "dict: type ('reference_attn' | 'reference_adain' | 'reference_attn+adain'), strength (Q9)",
    # 9 AnimateDiff
    "motion_model": "motion module file instead of AnimateLCM",
    "beta_schedule": "ADE beta schedule instead of 'lcm avg(sqrt_linear,linear)'",
    "context": "'views_only' = context windows only inside the motion module (S2)",
    "fuse": "how overlapping context windows' predictions are averaged, both passes: 'flat' (the graph's; parity "
            "sets it) | 'pyramid' | 'overlap-linear' (native only) | 'gauss-sigma' (default, pipeline.FUSE); "
            "native/sampling.py fuse_weights",
    # 11 / 12 sampler noise (native only)
    "loop_noise": "overrides the arg; dict: rho (0–1, share of periodic noise), per_step (True = every LCM "
                  "re-noise, k = the first k; the arg uses 1 = the effective start noise without a diffusion mask), "
                  "harmonics (c_k, default (1, .5, .25)), latent_pass (also step 12) (pipeline.md, Loop noise)",
    "windows": "context windows, both passes (native; the ComfyUI path always runs ADE's): {'mode': 'even', "
               "'min_overlap': k} = ⌈n/(16−k)⌉ windows spaced evenly round the loop (default k 5 = pipeline.WINDOWS; "
               "k 4 rated 2/5 vs 3), {'mode': 'ade'} = the graph's hops of 11 (parity sets it). Windows stay 16 "
               "frames, AnimateLCM's training length (24 / 32 rendered 2026-10-22: terrible)",
    "cn_once": "False = ControlNet once per window (pre-2026-10-22; default True = once per frame, same pixels); "
               "set at all, info.first_pass_gpu_s times ControlNet vs UNet",
    # 11b auto levels
    "auto_levels": "levels-stretch strength, overrides the arg (0 = the graph's output; parity sets it)",
    # 12 / 13 upscale
    "upscale_resolution": "latent-pass resolution, may be outside spec's range (S4)",
    "upscale_cfg": "latent-pass cfg (default 1.0)",
    "upscale_steps": "latent-pass steps (default 4)",
    "upscale_denoise": "latent-pass denoise (default pipeline.UPSCALE_DENOISE, the graph's 0.38)",
    "esrgan_fast": "False = the graph's tiled fp32 path (leaf.esrgan_tiled) instead of leaf.esrgan_fp16 (S3)",
    "esrgan_model": "upscale model file instead of pipeline.ESRGAN_MODEL (B4)",
    # 14 RIFE
    "rife_ckpt": "RIFE checkpoint instead of rife47.pth (Q7)",
    "rife_scale": "RIFE scale_factor (default 1)",
    "rife_multiplier": "RIFE frame multiplier, overrides the arg (the graph's 3 = 24 fps; parity sets it)",
    # model loading (tflab/manager.py; native path)
    "prefetch": "False = each model loads at first use, serially (as before the manager); default: all in parallel "
                "from the start of the render",
    "model_budget_gb": "model manager VRAM budget for this job (default 95 % of the card): evicts unneeded models, LRU",
    "model_headroom_gb": "working memory the budget keeps free for the render (default max(8 GB, 25 % of the card))",
}


def check(exp: dict | None) -> dict:
    """`exp` validated (unknown knobs raise ValueError) → a plain dict, {} when unset."""
    exp = dict(exp or {})
    unknown = sorted(set(exp) - set(KNOBS))
    if unknown:
        raise ValueError(f"unknown exp knob(s) {unknown}; known: {sorted(KNOBS)}")
    return exp


# ---------------------------------------------------------------------------
# S1: switch sigma for "cfg CFG for the first k steps, then 1.0"
# ---------------------------------------------------------------------------

def cfg_switch_percent(model_sampling, scheduler: str, steps: int, denoise: float, k: int) -> float:
    """ADE keyframe start_percent that makes the cfg keyframe switch at step k (0-based) of a KSampler run
    with these steps / denoise. ADE switches when a keyframe's start sigma ≥ the current sigma; a keyframe
    at the midpoint between step k-1's and step k's sigma switches exactly at step k, for txt2img and img2img
    alike (a start_percent of 0 would be skipped on img2img: ADE drops a keyframe's guarantee_steps when it
    starts before the run's max sigma)."""
    import comfy.samplers

    if denoise is None or denoise > 0.9999:
        sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, steps)
    else:
        sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, int(steps / denoise))[-(steps + 1):]
    mid = (sigmas[k - 1] + sigmas[k]) / 2
    t = float(model_sampling.timestep(mid.reshape(1).float()))
    return 1.0 - t / 999.0


# ---------------------------------------------------------------------------
# Q6: TCD sampler (Zheng et al. 2024, "Trajectory Consistency Distillation") in k-diffusion form
# ---------------------------------------------------------------------------

def make_sample_tcd(gamma: float):
    """A k-diffusion sampler: x0 prediction, DDIM back to s = floor((1 − γ)·t_next), then fresh noise up to t_next.
    In k-diffusion's x = x0 + σ·ε form (eps-prediction SD1.5) the DDIM step is x_s = x0 + σ_s·ε̂ and the
    re-noising x_next = x_s + sqrt(σ_next² − σ_s²)·z. s ≤ 0 (always at γ = 1) takes `sample_lcm`'s exact update
    with the same noise-sampler calls, so γ = 1 reproduces lcm (the sanity check; ADE's LCM model sampling clamps
    sigma(t) for small t, so σ_s can't stand in for 0). γ < 1 keeps part of the predicted noise: more detail.
    (JettHu/ComfyUI-TCD works in VP space and does not reduce to lcm exactly, hence this rewrite.)"""
    import torch
    from comfy.k_diffusion.sampling import default_noise_sampler, trange

    @torch.no_grad()
    def sample_tcd(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None):
        extra_args = {} if extra_args is None else extra_args
        seed = extra_args.get("seed", None)
        noise_sampler = default_noise_sampler(x, seed=seed) if noise_sampler is None else noise_sampler
        ms = model.inner_model.inner_model.model_sampling
        s_in = x.new_ones([x.shape[0]])
        for i in trange(len(sigmas) - 1, disable=disable):
            denoised = model(x, sigmas[i] * s_in, **extra_args)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
            if sigmas[i + 1] <= 0:
                x = denoised
                continue
            noise = noise_sampler(sigmas[i], sigmas[i + 1])
            t_s = torch.floor((1 - gamma) * ms.timestep(sigmas[i + 1]))
            if t_s <= 0:
                x = ms.noise_scaling(sigmas[i + 1], noise, denoised)
            else:
                sigma_s = torch.minimum(ms.sigma(t_s), sigmas[i + 1])
                eps = (x - denoised) / sigmas[i]
                x = denoised + sigma_s * eps + (sigmas[i + 1] ** 2 - sigma_s ** 2).clamp(min=0).sqrt() * noise
        return x

    return sample_tcd


def register_sampler(name: str, fn) -> None:
    """Make `KSampler(sampler_name=name)` run `fn`: comfy.samplers.ksampler looks up sample_<name>, and
    KSampler.__init__ silently falls back to SAMPLERS[0] (euler) for a name missing from SAMPLERS."""
    import comfy.k_diffusion.sampling as kds
    import comfy.samplers

    setattr(kds, f"sample_{name}", fn)
    if name not in comfy.samplers.KSampler.SAMPLERS:
        comfy.samplers.KSampler.SAMPLERS.append(name)


# ---------------------------------------------------------------------------
# Q9: reference ControlNet, one unit per style under its region mask
# ---------------------------------------------------------------------------

def apply_reference(cfg: dict, positive, negative, styles, style_masks, n_styles: int, latent: dict, vae, node):
    """Advanced-ControlNet reference-only: each style image is a reference (VAE-encoded at the latent's size)
    that the UNet's self-attention (and/or AdaIN) borrows from, restricted to that style's region mask.
    cfg: type ('reference_attn' | 'reference_adain' | 'reference_attn+adain'), strength, style_fidelity."""
    ref = node("ACN_ReferenceControlNet", reference_type=cfg["type"], style_fidelity=cfg.get("style_fidelity", 0.5),
               ref_weight=1.0)[0]
    for i in range(n_styles):
        proc = node("ACN_ReferencePreprocessor", image=styles[i:i + 1], vae=vae, latent_size=latent)[0]
        positive, negative = node("ACN_AdvancedControlNetApply_v2", positive=positive, negative=negative,
                                  control_net=ref, image=proc, strength=cfg["strength"], start_percent=0,
                                  end_percent=1, mask_optional=style_masks[i])[:2]
    return positive, negative


# ---------------------------------------------------------------------------
# Q7: RIFE checkpoints the node can't load as released
# ---------------------------------------------------------------------------

def preload_rife(ckpt_name: str, opts: dict) -> None:
    """Load `ckpt_name` into `leaf.rife`'s model cache, minus training-only weights. The pack's released
    rife426.pth carries the distillation teacher (`teacher.*`) and `caltime.*`, which the inference IFNet
    doesn't have, so a strict load_state_dict fails; stripping them leaves exactly the inference net.
    `leaf.rife` then finds the cached model under its usual (ckpt, dtype, compile) key."""
    import torch

    from tflab import leaf, pipeline

    if (ckpt_name, opts["dtype"], opts["torch_compile"]) in leaf._RIFE_NETS:
        return
    sd = {k: v for k, v in torch.load(leaf.rife_path(pipeline.COMFY, ckpt_name), weights_only=False).items()
          if not k.startswith(("teacher.", "caltime."))}
    leaf.rife_net(pipeline.COMFY, ckpt_name, opts["dtype"], opts["torch_compile"], state_dict=sd)


def pad_frames(frames, multiple: int):
    """(N, H, W, C) frames edge-padded at the bottom/right to a multiple of `multiple`. RIFE 4.26 at
    scale_factor 0.5 runs its coarsest block at 1/32 scale and needs H, W divisible by 128, but the node pads to
    64 only (q1's 480 px → a size mismatch inside IFNet); crop the result back with [:, :H, :W]."""
    import torch.nn.functional as F

    h, w = frames.shape[1:3]
    ph, pw = -h % multiple, -w % multiple
    if not (ph or pw):
        return frames
    return F.pad(frames.movedim(-1, 1), (0, pw, 0, ph), mode="replicate").movedim(1, -1)



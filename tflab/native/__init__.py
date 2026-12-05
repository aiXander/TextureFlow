"""TextureFlow's diffusion steps in plain PyTorch, without ComfyUI (ComfyUI-exit phase 2, docs/TODO/comfyui-exit.md).

Structure and weights come from diffusers / transformers modules where those were measured bit-identical to
ComfyUI's (UNet, ControlNet, CLIP text); everything else — the VAE, CLIP vision, the arithmetic that defines
TextureFlow's look — is ported from the vendored code it replaces, op for op. `native/slices.py` checks it against
ComfyUI at the latent level: every rung, up to a full q1-like first pass, is bit-identical.

  attention.py   ComfyUI's attention functions (xformers for the UNet, SDPA for the motion module) as
                 diffusers attention processors, incl. the masked multi-slot IP-Adapter patch
  models.py      checkpoint → UNet (+ ComfyUI's fp16 LoRA merge), CLIP text (+ TI embeddings), VAE; ControlNet
  vae.py         ComfyUI's SD VAE Encoder / Decoder (diffusers' bf16 encode drifts)
  ipadapter.py   CLIP-ViT-H (ComfyUI's mixed fp16 / fp32 weights) + the "plus" Resampler + to_k_ip / to_v_ip
  motion.py      AnimateDiff-Evolved's motion module (per-frame GroupNorm, motion scale, effect) injected into
                 the diffusers UNet
  sampling.py    the ADE LCM sigma table, KSampler's step / denoise / mask logic, the LCM loop, ADE's looped
                 context windows
  render.py      `Models` (weights cached by name) + `first_pass`: texture_flow steps 6–11 → the sampled latent

Nothing here imports `comfy`.
"""

# Sprint: a trainable TextureFlow graph (ComfyUI exit phase 4)

Xander builds this next (2026-10-22: "keep as a docs/TODO sprint doc for now, I'll build this soon"). It is the
last phase of [comfyui-exit.md](comfyui-exit.md) and the prerequisite engineering of joint finetuning
([research-roadmap.md](research-roadmap.md) §3, route 1). It covers the graph only: no training objective, no
dataset, and no training compute (that needs Xander's go, `CLAUDE.md` blast radius).

**Done when** one optimizer step runs through one 16-frame window of the native first pass. At that step:

1. with the new adapters at their zero init, the forward pass is **bit-identical** to today's frozen native path
   (so the look starts exactly where production is);
2. `loss.backward()` leaves non-zero gradients on the adapter parameters only, and every base weight is unchanged;
3. one AdamW step changes the denoised output;
4. peak VRAM and seconds per step are reported.

The proof is a probe component (`native/components.py`, e.g. `c_grad`) at about $0.2 of GPU, plus
`native/slices.py` (`slices_models,slices_sampler`) still all identical.

## Starting point

`tflab/native/` is the whole diffusion (steps 6–12) in plain PyTorch, bit-identical to the ComfyUI nodes and,
since phase 3, the production default. File map, the gate and the ComfyUI quirks it reproduces:
[native.md](../reference/native.md). Inference entry points: `render.first_pass` / `latent_pass`, built from
`render._denoiser` (prompts, IP-Adapter slots, ControlNet, motion → `sampling.Denoiser`) and `sampling.sample`
(the LCM loop).

## What blocks gradients today (each with the fix)

| Where | Blocker | Fix |
|---|---|---|
| `pipeline.texture_flow` | everything runs under `torch.inference_mode()` | don't train through `texture_flow`: a new entry (e.g. `tflab/native/train.py`) builds the denoiser with `render._denoiser` and calls it directly |
| every loader (`models.py` UNet / ControlNet / text, `ipadapter.py`, `motion.py::MotionModel.load`, `vae.py`) | `.eval().requires_grad_(False)` | keep it: the bases stay frozen, and gradients flow only into adapters added on top |
| `models.merge_lora` | the AnimateLCM LoRA is fused into the fp16 UNet weights | **recommended:** leave it fused, because the frozen base then *is* today's look, and add a *new* trainable LoRA (peft `LoraConfig`, B zero-init) on top. Unfuse it into a peft adapter only if the AnimateLCM LoRA itself should train; an unfused LoRA moves pixels (fp16 merge rounding), so measure that against the frozen native path |
| `ipadapter.IPAdapterPlus.embeds` | `@torch.no_grad()` | fine while the IP-Adapter is frozen; drop it to train the Resampler / `to_kvs` |
| `vae.VAE.encode` / `decode` | outputs go to the CPU in fp32 (`.cpu()`), sized by free VRAM | start with a latent-space loss (no VAE in the graph). A pixel loss needs a GPU-side decode that keeps the graph |
| `sampling.sample` | the whole LCM loop (8 steps × context windows) | the gate and every distillation objective need only **one denoiser call at one sigma**: `Denoiser(x, sigma, i)` on a 16-frame latent with `context_length=16` = one window, no fusing. Differentiating the whole loop is a later, memory-bound option (truncated backprop) |
| DifferentialDiffusion (`sample`'s mask threshold) | `mask >= threshold` is a step function | not needed for the gate (train without a noise mask, or treat the mask as constant) |

## Things to watch

- **dtype:** the bases are fp16 (CLIP vision is mixed, `CLIPVisionH.KEEP_FP32`). Keep the adapter weights in fp32
  with autocast and the frozen bases in fp16. Both xformers' `memory_efficient_attention` (UNet,
  `attention.attention_xformers`) and SDPA (motion module, `attention_pytorch`) have backward kernels.
- **Memory:** 16 frames at 640×480 is a 16×4×60×80 latent through UNet + motion + ControlNet. That probably fits
  in 96 GB without checkpointing, but measure it. Before relying on diffusers' `enable_gradient_checkpointing()`,
  check that it still wraps blocks once `motion.inject` has put `_After` wrappers around them and
  `set_unet_processors` has installed custom processors.
- **The quirks stay:** CPU sigma table, no IP-Adapter on the mid block, per-frame GroupNorm, motion `effect`
  1.1 (all in native.md). An adapter placement that "fixes" one of them changes the look before any training.
- **Shared state:** `AttnState` (IPA slots, cond/uncond batch layout) and `MotionState` are per call, set by
  `Denoiser`. A training step must set them exactly as the sampler does, so call through `Denoiser`.

## Open decisions (Xander's)

- Which modules get adapters for the first run: UNet attention only, plus the motion module, plus the IP-Adapter
  projections or the ControlNet?
- The objective and the data: research-roadmap §3 (teacher = today's stack, student = adapters; DMD2 /
  consistency distillation; curated conditioning inputs, no target videos).

# TextureFlow upstream audit (2026-10-21)

All repos were `git fetch`ed and compared `<pin>..origin/HEAD` (default branch). Dates are commit dates. "Inference" means I read the code but did not run it.

## Summary

| Repo | Pin date | HEAD date (sha) | Behind | Verdict |
|---|---|---|---|---|
| ComfyUI | 2026-03-07 (v0.16.4) | 2026-10-20 (`7a283320`, v0.42.0+) | 1318 | **risky**: no SD1.5 speedup in core, some stability fixes |
| AnimateDiff-Evolved | 2025-08-05 | 2026-07-28 (`9257651`, v1.6.0) | 9 | nothing relevant (safe) |
| Advanced-ControlNet | 2025-08-06 | 2026-07-28 (`27a67fe`, v1.6.0) | 24 | small correctness fixes, low value |
| comfyui_controlnet_aux | 2025-03-12 | 2026-10-11 (`a587a4c`) | 100 | **risky**: DepthAnythingV2 attention bug at HEAD |
| ComfyUI_IPAdapter_plus | 2025-04-14 | same (`a0f451a`) | 0 | nothing (no upstream commits) |
| ComfyUI_essentials | 2024-12-07 | 2025-04-14 (`9d9f4be`) | 1 | nothing (README "maintenance mode") |
| eden_comfy_pipelines | 2026-03-10 | 2026-09-25 (`65b08a7`) | 1 | **bump candidate** (CPU speedups), seed caveat |
| ComfyUI-Frame-Interpolation | 2024-10-11 | 2026-03-29 (`26545cc`) | 35 | **bump candidate (top)**: RIFE fp16, batching, model cache |
| ComfyUI-VideoHelperSuite | 2025-03-26 | 2026-09-01 (`4d907be`) | 97 | **bump candidate**: colour/rounding fixes, NVENC 10-bit fix |

## ComfyUI (core)

The SD1.5 code we run is effectively frozen upstream. `openaimodel.py` changed only for SUPIR (`b9dedea5`). `cldm.py` did not change at all. `samplers.py` and `k_diffusion/sampling.py` only gained new samplers, MiniMax/multi-GPU work and logging; there is nothing for `lcm`/`sgm_uniform`. Most perf work went into the new big models (int8/fp8/w4a8 quant, the Comfy Compiler, CUDA graphs) and into the dynamic-VRAM loader, which `--highvram` turns off.

| sha | date | what / why it matters | impact |
|---|---|---|---|
| `bf4c9a08` | 2026-08-10 | Adds comfy-kitchen **int8 attention**, the `--use-ck-attention` flag and a `ModelAttentionBackend` node (pytorch or CK per model). It's the only new attention backend that could reach SD1.5's `CrossAttention`. `CrossAttention` now wraps q/k/v in `AttentionTensorContainer` (`b26625f2`, `c194dd00`); raw-tensor callers like IPAdapter still work. | speed (possible), quality risk |
| `804eb551`, `efd4e951` | 09-04, 08-13 | Comfy Compiler and CUDA graphs. They are wired only into MiniMax, LTX, Wan-animate, Qwen-Image-2.1, Fibo2, MOSS, Flux3 and the LLM text encoders (grep of HEAD). **SD1.5 does not benefit.** | none |
| `f73e8cde`, `40dbdc1b` | 07-29, 08-04 | SDPA backend priority (flash > cuDNN > efficient > math) now applies on Linux too; before, it was Windows-only. It only matters if we drop xformers via `--use-pytorch-cross-attention`. | speed (only with SDPA) |
| `08d809d1` | 05-23 | `--use-flash-attention` now beats xformers in backend selection. Default order is unchanged: sage, then xformers, then pytorch. | none by default |
| `6d18f4ad` | 06-10 | Forces `cudnn.benchmark` off after custom nodes import, unless `--fast autotune`. None of our packs set it (I checked), so nothing changes for us. | none |
| `77739723` | 08-27 | RAM limits and pinned-memory caps now respect the **cgroup memory limit** instead of host RAM. That is the Modal-container case. Inference: at the pin, pinning and caching are sized against the host's RAM. | stability |
| `b7a648ca`, `439bd807` | 07-09, 07-06 | Fixes models reloading between runs and skips unloading patchers the current workflow uses. Relevant to repeated renders on a warm container. | speed (warm runs, inference) |
| `03e51186` | 05-21 | ModelPatcherDynamic now restores weight backups before a clean reload, so LoRA is not applied twice. That path is dynamic-VRAM only, which we disable. | correctness (n/a with `--highvram`) |
| `1ac78180` | 05-04 | ControlNet load order is now deterministic, so speed no longer depends on load order. | minor |
| `735a0465` | 03-17 | VAE output post-processing is done in place, which lowers peak RAM on long decodes. | minor memory |
| `b5d32e6a`, `11c15d88` | 03-21 | Fixes for the opt-in `--fp16-intermediates` flag (`c711b8f4`). | none unless enabled |

**Bump risks:**
- requirements now pin `comfy-kitchen==0.2.39` and `comfy-aimdo==0.5.6`; our lock has 0.2.8 and 0.2.12.
- `av>=17.0.0`, which our lock already meets.
- `torchaudio` is dropped from requirements.
- Large frontend, assets and agent churn: assets are off unless `--enable-assets` (`0ebee95b`).
- torch 2.10 stays supported (README: 2.7 minimum).
- `cast_bias_weight` keeps its legacy 2-return form, so ADE/ACN at our pins still load. Inference: I traced this API, I didn't run it.

## AnimateDiff-Evolved
- `8c277d9` (2026-03-29): moves the motion-module `.to(dtype)` to after `load_state_dict`, and switches groupnorm to the offloadable `cast_bias_weight`. Inference: on Linux, comfy ops use the stock `load_state_dict`, which keeps the param dtype, so the fp32-weights bug only triggers on Windows. Impact for us: **none**.
- `8a0e706` (07-17): migrates to the V3 node API. Node ids we use are unchanged (`ADE_LoopedUniformContextOptions`, `ADE_UseEvolvedSampling`, `ADE_SigmaSchedule`, …). Requires ComfyUI ≥0.3.68. Impact: none (API churn).
- No context-window or sampling speed work.

## Advanced-ControlNet
- `a4f01ba` (07-17): fixes control-scheduling regressions in T2I sliding-context hints, LLLite timestep masks and SparseCtrl config. None of those are on our path. **correctness, n/a**
- `b5764c3` (07-17): `ACN_AdvancedControlNetApply_v2` returns early when the effect mask is all zero. Our workflow passes no `mask_optional`. **none**
- `0e70221`/`ff45185`: add an optional `inpaint_mask` input to Apply_v2; old prompts still validate. `0a0c10b`: V3 migration, ids kept.

## comfyui_controlnet_aux
- **`2123eb4` (2026-01-11), still at HEAD:** this commit rewrote DepthAnythingV2's `MemEffAttention` "for CU130 / xformers 0.0.33". It permutes q/k/v to `(B,H,N,D)` and pre-multiplies q by `scale`, then calls xformers `memory_efficient_attention`, which expects `(B,N,H,D)` and applies its own scale. The SDPA fallback also scales twice. Inference from the code: **DepthAnythingV2 depth maps would be wrong** whichever branch runs. Do not bump past this without reverting that file.
- `8ed6e34` (08-27): DWPose now converts RGB→BGR before detection. This matters only if our OpenPose option goes through DWPose. **correctness**
- `efd413f` (2025-12-10): keeps the DepthAnything(v1)/Zoe transformers pipeline on the model's device. `a167273` (01-27): uses cached HF models before downloading, which helps cold start and offline. Neither is DAv2.
- `6250fe0` (2025-06-11): DepthAnything **v1** rewrite. No speed commits for Canny, XDoG, AnyLine, OpenPose or DAv2.

## eden_comfy_pipelines
- `65b08a7` (2026-09-25): "Modernize". The commit message says every node id keeps its inputs, order, defaults and outputs; `MaskFromRGB_KMeans` is untouched. Changes that matter to us:
  - per-pixel Python loops in the mask-animation gradient renderer are now vectorized (I saw the `for r_idx … for c_idx … for k_scan` loops removed in `img_utils/animation.py`): **speed (CPU)**.
  - "local RNGs instead of reseeding global torch/python state": seeded outputs of random nodes may change. **reproducibility risk**

## ComfyUI-Frame-Interpolation (RIFE)
Our `workflow_api.json` **already sends** `dtype: float32`, `torch_compile: false` and `batch_size: 1` to `RIFE VFI`. The pinned node ignores them, since those inputs arrived after the pin.
- `d63c05b`, `d02c1d8` (2026-02-19): add the `dtype` option (fp16/bf16; the code comment claims "~2x faster"), batched (pair, timestep) tasks per GPU call, `torch.compile` and `inference_mode`. **speed**
- `b1fd5a4` (02-19): module-level model cache keyed by (ckpt, dtype, compile), so the RIFE weights aren't reloaded on every run. **speed (warm container)**
- `9e9822f`/`12a3613`: HF fallback URLs for checkpoints, which helps cold-start robustness. `5d8b5d2`: adds RIFE 4.17/4.26. `rife47.pth` is still listed; the default is now `rife49`.
- Inference: with a non-fp32 dtype the output IMAGE tensor is cast to that dtype, so check downstream nodes.

## VideoHelperSuite
- `97a57e3` (2025-07-26): frames are now rounded (+0.5) when converted to int. Before, they were truncated, which biases the image ≈0.5 LSB darker. **correctness**
- `b34d3ba`, `d1733bb`, `b9366c1`, `053e2be`: input is now tagged as RGB/bt709, and the `h265-mp4` format switches from `colorspace=…iall=bt601-6-625` to `scale=out_color_matrix=bt709` with explicit colour tags. This is a **colour change** in our final encodes (inference: more accurate). `c67ff3e`, `4ee72c0`: metadata fixes for player compatibility.
- `a11bcf4` (2025-04-06): `nvenc_hevc-mp4` now uses `p010le` for 10-bit. `17ad06a` adds NVENC AV1. No speed change to the default libx265 `-preset medium` path.

## Try first (ranked)

1. *(Measured 2026-10-21, `exp/rife-bump`: −44 s per HD render from the new loop; fp16/batch/compile no gain — `../reference/benchmarks.md`.)* **Bump Frame-Interpolation to `26545cc`** (or cherry-pick `d63c05b`+`d02c1d8`+`b1fd5a4`). Run with `dtype=float16`, `batch_size` 4/8/16 and `torch_compile` on/off. Measure RIFE node wall time, peak VRAM, and output PSNR against the fp32 baseline on `::smoke`.
2. *(Measured 2026-10-21, `exp/attention-backend`: no win — sage 1.0.6 can't do SD1.5 head dims; `../reference/benchmarks.md`.)* **Attention backend, no bump needed.** `sageattention 1.0.6` is already installed, and today xformers wins by default. A/B `--use-sage-attention`, `--use-pytorch-cross-attention` and the current xformers. Measure KSampler s/it (8-step LCM, 16-frame windows) and the visual diff. Also try `--fast autotune` (cudnn.benchmark; shapes are fixed per render) for UNet, VAE decode and RIFE convs.
3. *(Done 2026-10-21: bumped to `4d907be`, colour/rounding measured, NVENC not tried — `../reference/benchmarks.md`.)* **Final encode.** Time `VHS_VideoCombine` (libx265 10-bit, preset medium) in the current logs. If it's large, bump VHS to `4d907be` and test `nvenc_hevc-mp4` with `p010le`. Inference: this needs an ffmpeg with `hevc_nvenc` and the `video` driver capability in the Modal image. Compare time and file size, and eyeball colour (the bt709 change).
4. *(Measured 2026-10-21, `exp/eden-bump`: mask step ≈ 1.5–2× faster, output pixel-identical, seeds unaffected for our args — merged into local `main`, push pending.)* **Bump eden_comfy_pipelines to `65b08a7`.** Measure CPU time of `Animation_RGB_Mask` / `Extend_Sequence` / `MaskFromRGB_KMeans`, and confirm seeded outputs are still reproducible.
5. **Hold the ComfyUI and controlnet_aux bumps.** For ComfyUI, the only speed lever is CK int8 attention (`bf4c9a08`, needs comfy-kitchen 0.2.39). If you bump anyway, A/B `ModelAttentionBackend` against sage and verify the cgroup-RAM log line on Modal. For controlnet_aux, stay on the pin, or revert `depth_anything_v2/dinov2_layers/attention.py` from `2123eb4` before bumping.

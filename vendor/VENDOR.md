# Vendored code

`vendor/ComfyUI/` is upstream code at the pinned hashes below (`git archive`: tracked files only), then
pruned by `tools/prune.py` to the files a traced render touches (`vendor/touched.json` is the manifest it
pruned against). Rebuild: `uv run tools/vendor.py && uv run tools/prune.py vendor/touched.json`, then
re-apply the local patches listed at the bottom.

| Path | Upstream | Hash |
|---|---|---|
| `ComfyUI` (core) | https://github.com/Comfy-Org/ComfyUI | `a7a6335be538` |
| `custom_nodes/ComfyUI-AnimateDiff-Evolved` | https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved | `90fb1331201a` |
| `custom_nodes/ComfyUI-Advanced-ControlNet` | https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet | `2bde95a468ce` |
| `custom_nodes/comfyui_controlnet_aux` | https://github.com/Fannovel16/comfyui_controlnet_aux | `83463c2e4b04` |
| `custom_nodes/ComfyUI_IPAdapter_plus` | https://github.com/cubiq/ComfyUI_IPAdapter_plus | `a0f451a5113c` |
| `custom_nodes/ComfyUI_essentials` | https://github.com/cubiq/ComfyUI_essentials | `33ff89fd354d` |
| `custom_nodes/eden_comfy_pipelines` | https://github.com/edenartlab/eden_comfy_pipelines | **`65b08a73f856`** (lab bump, `vendor/pins.json`; reference: `17146e129dd4`) |
| `custom_nodes/ComfyUI-Frame-Interpolation` | https://github.com/Fannovel16/ComfyUI-Frame-Interpolation | **`26545cc2dd95`** (lab bump, `vendor/pins.json`; reference: `c336f7184cb1`) |
| `custom_nodes/ComfyUI-VideoHelperSuite` | https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite | **`4d907bee61e9`** (lab bump, `vendor/pins.json`; reference: `0a3b1eb433a9`) |

Full hashes: `reference/snapshot.json`, except packs listed in `vendor/pins.json` — lab-only bumps that
`tools/vendor.py` applies on top of the snapshot (the frozen reference keeps the snapshot's hash). Every
pin there gets its row above marked **bold**, with the reference hash next to it. Not vendored (graph plumbing only, replaced by plain Python in
`tflab/pipeline.py`; still present in the frozen reference): ComfyUI-Crystools, rgthree-comfy,
was-node-suite-comfyui, ControlFlowUtils, ComfyUI-KJNodes.

Licences: ComfyUI and several packs are GPL-3.0; each pack's LICENSE file is kept. Fine in a private
repo; publishing this repo means publishing it under GPL-3.0.

## Upstream status (audited 2026-10-21, `<pin>..origin/HEAD` per repo)

What a future bump should know before starting. Measured bumps: `docs/reference/benchmarks.md` (dated sections).

| Pack | Behind | Verdict |
|---|---|---|
| ComfyUI core | 1318 (HEAD `7a283320`, v0.42+) | **Hold.** The SD1.5 path (`openaimodel.py`, `cldm.py`, `samplers.py` for lcm/sgm_uniform) is effectively frozen upstream; the perf work (Comfy Compiler, CUDA graphs, int8/fp8 quant) targets only the new big models. A bump drags in `comfy-kitchen==0.2.39` / `comfy-aimdo==0.5.6` (lock: 0.2.8 / 0.2.12) and drops `torchaudio`. Only possible speed lever: comfy-kitchen int8 attention (`bf4c9a08`, `--use-ck-attention`), a quality risk. Cherry-pick if they ever bite: `77739723` (RAM / pinned-memory limits follow the container's cgroup, not host RAM), `b7a648ca` + `439bd807` (no model reloads between runs on a warm container). |
| comfyui_controlnet_aux | 100 (HEAD `a587a4c`) | **Hold.** `2123eb4` (still at HEAD) rewrote DepthAnythingV2's `MemEffAttention` with q/k/v in the wrong layout for xformers and the scale applied twice (read from the code, not run): depth maps would be wrong. Bump only with that file reverted. Also upstream: `8ed6e34` DWPose RGB→BGR fix (matters only if our OpenPose path goes through DWPose), `a167273` cached-HF-model lookup. |
| AnimateDiff-Evolved | 9 | Nothing for us (V3 node API migration; node ids unchanged; a Windows-only dtype fix). |
| Advanced-ControlNet | 24 | Small fixes on branches we don't use (T2I sliding context, LLLite, SparseCtrl). |
| IPAdapter_plus, essentials | 0 / 1 | Nothing upstream. |
| eden_comfy_pipelines, Frame-Interpolation, VideoHelperSuite | — | **Bumped** (bold rows above). Unused upside: VHS `nvenc_hevc-mp4` with `p010le` (needs `hevc_nvenc` + the `video` driver capability in the image); RIFE's `dtype` / `batch_size` / `torch_compile` inputs gave no gain. |

## Pruning

Pruned 2026-10-21 against a trace of 42 renders (every case in `tflab/cases.py` minus `TRACE_SKIP`):

| Part | Files | Python lines |
|---|---|---|
| core | 714 → 449 | 169,469 → 155,789 |
| ComfyUI-Advanced-ControlNet | 30 → 25 | 7,558 → 7,558 |
| ComfyUI-AnimateDiff-Evolved | 62 → 46 | 16,797 → 16,797 |
| ComfyUI-Frame-Interpolation | 82 → 20 | 21,356 → 3,771 |
| ComfyUI-VideoHelperSuite | 41 → 15 | 4,053 → 3,987 |
| ComfyUI_IPAdapter_plus | 34 → 7 | 2,966 → 2,966 |
| ComfyUI_essentials | 23 → 11 | 4,893 → 4,352 |
| comfyui_controlnet_aux | 1,431 → 111 | 241,559 → 10,174 |
| eden_comfy_pipelines | 111 → 21 | 11,247 → 9,127 |
| **total** | **2,528 → 705** | **479,898 → 214,521** (117 MB → 12 MB) |

Frame-Interpolation re-pruned 2026-10-21 after the bump (92 → 22 files, 25,127 → 4,536 lines): the same
manifest plus the two VFI packages the new `__init__.py` imports at boot (`vfi_models/atm`, `vfi_models/momo`;
their heavy imports are lazy). `vendor/touched.json` carries them.

eden_comfy_pipelines re-pruned 2026-10-21 after the bump to `65b08a7` (107 → 23 files, 6,371 → 5,619 lines):
the same manifest plus the new `prompt_utils/` package (`__init__.py`, `nodes.py`, `comfy_prompt_reader.py`) that
the new `__init__.py` imports at boot; `vendor/touched.json` carries them.

VideoHelperSuite re-pruned 2026-10-21 after the bump to `4d907be` (45 → 15 files, the same 15 as before;
no new boot imports — `nodes.py` now imports `comfy_api.v0_0_2`, already in the core tree).

File-level only: a file that is imported stays whole. Core keeps most of its lines because ComfyUI
imports every model architecture (`comfy/ldm/*`: Flux, Wan, HunyuanVideo, …) and API node at startup;
cutting those needs code edits to the import sites, not deletion — a candidate next pass.

## Local patches

One row per patch: file, what changed, why, where it came from. Search the tree for
`textureflow-lab patch` to find them all.

| File | Change | Why |
|---|---|---|
| `custom_nodes/comfyui_controlnet_aux/src/custom_controlnet_aux/depth_anything_v2/dinov2_layers/attention.py` | `MemEffAttention.forward` falls back to the plain attention when the input is fp32 on a GPU with compute capability ≥ 10 | Blackwell (B200 sm_100, RTX PRO 6000 sm_120): xformers 0.0.35's only fp32 kernel is built for ≤ sm_90, so DepthAnythingV2 (fp32) crashed with "No operator found for memory_efficient_attention_forward". Older GPUs keep the xformers path, so L40S parity is untouched. (2026-10-21, N1) |
| `custom_nodes/ComfyUI-Advanced-ControlNet/adv_control/control_reference.py` (`get_effective_attn_mask_or_float`) | The masked reference-attention strength grid is sized with ceil division (`-(-h//div)`) instead of floor | The UNet's stride-2 downsamples round up, so at heights/widths not divisible by 64 (640×480: 60 latent rows → 8 at the middle block, `60//8` = 7) the mask had fewer tokens than the attention and reference ControlNet with a mask crashed ("size of tensor a (80) must match … (70)"). Only reached with a masked `ACN_ReferenceControlNet`, which production never builds (lab exp `reference`, batch 1 Q9). (2026-10-21) |
| `custom_nodes/comfyui_controlnet_aux/utils.py` (new `cached_detector`) + `node_wrappers/depth_anything_v2.py`, `openpose.py`, `anyline.py` (the MTEED/TEED load) | The three wrappers get their detector from `cached_detector(cls, device, *from_pretrained_args)`, which loads it once per (class, device, args) and keeps it for the process, instead of `from_pretrained()` + `del` on every call. Logs each load with its VRAM. Only the preprocessors `tflab/pipeline.py::CONTROLNETS` can reach that load weights are patched; Lineart / PidiNet / the other AnyLine merge modes still reload. | Every render reloaded the weights: DepthAnythingV2 2.0 s of a 2.1 s warm preprocess. Detectors keep no state between calls; cache hit vs miss checked pixel-identical (L40S). (2026-10-21, `exp/cheap-wins`) |
| `custom_nodes/ComfyUI-Frame-Interpolation/vfi_models/rife/rife_arch.py` (module top) | `device` comes from `comfy.model_management.get_torch_device()` only when ComfyUI has loaded that module; otherwise `torch.device(torch.cuda.current_device())` (what it returns on CUDA) | Production no longer loads ComfyUI (ComfyUI-exit phase 3: `tflab.leaf.rife` imports this file directly), and importing `comfy.model_management` cold would run ComfyUI's arg parsing and device setup. Same device, same pixels. (2026-10-22) |

# The pipeline (`tflab/pipeline.py`)

`texture_flow(**args)` is the production TextureFlow graph (`reference/workflow_api.json`, 159 nodes)
rewritten as one top-to-bottom function in 15 numbered steps; graph node ids are in brackets in the code,
so any step can be traced back to the graph. Built 2026-10-20 in WZRD (`deploy/textureflow/tf_pipeline.py`),
moved here 2026-10-21.

## How it runs ComfyUI without ComfyUI

- **Steps 6–12 run `tflab/native/` by default** (ComfyUI-exit phase 3, 2026-10-22): the `if native:` branch
  before step 6, plain PyTorch with latents bit-identical to the ComfyUI nodes ([native.md](native.md)).
  Production never loads ComfyUI (`Renderer(comfy=False)`). Everything below describes the **ComfyUI path**
  under `else`, which the lab keeps (`Renderer(comfy=True)`) for `exp={"native": False}` and for any exp knob
  outside `NATIVE_KNOBS` (`sampler`, `ipa`, `reference`, …: those pick it automatically;
  `native: True` with one of them raises). On a process without ComfyUI the ComfyUI path raises.
- `boot_comfy(*flags, root=...)` imports ComfyUI's `main.py` in-process from the tree at `root` (default
  `COMFY` = `/root/ComfyUI`; `tflab/service.py::Renderer` passes its `comfy_root`), once per process: CLI
  args, custom paths, prestartup scripts, node registration — the pattern of pydn/ComfyUI-to-Python-Extension), creates the `PromptServer` some
  packs register routes on at import, then `nodes.init_extra_nodes()`. No HTTP server, no prompt queue.
- `node(class_type, **inputs)` runs a node through ComfyUI's own call path
  (`execution._async_map_node_over_list` → `resolve_map_node_over_list_results` →
  `get_output_from_returns`), so V1 and V3 nodes, list mapping and output unwrapping behave exactly as in
  a server run. `cached_node` memoises loaders (what ComfyUI's output cache keeps between prompts).
- Everything that is graph *plumbing* — Eden_Math / Eden_Float constants, the switch nodes, DataMonitor
  formulas, pass-throughs, previews, debug saves, the always-off second ControlNet (node 182) — is plain
  Python. The diffusion steps 6–12 call the vendored node code through `node()`.
- **The leaf steps run `tflab/leaf.py`** (ComfyUI-exit phase 1, 2026-10-21): each node's code copied out of
  `vendor/` without the node API or `comfy` imports (style/media loading, `ImageResize+` with ComfyUI's PIL
  lanczos, RGB bands, k-means masks, grow/blur, the five preprocessors via `custom_controlnet_aux` directly,
  ESRGAN fp16 + tiled paths via `spandrel`, RIFE via the vendored `rife_arch.IFNet`, the VHS encode as one
  ffmpeg call with VHS's exact args and ffmpeg pick). Each function's docstring names its node and pin;
  `native/components.py::c_leaf` checks all of them against their nodes on every branch (bit-identical except
  RIFE, at its floor, and k-means, below). `pipeline.save_video` stays a module attribute: `parity` wraps it.
- `info.denoiser` says which path a render took (`native` | `comfy`), `info.attention` the UNet attention
  function (`attention_xformers` on both).

## The steps and their cost centres

| Step | What | Node code |
|---|---|---|
| 1 | frame budget (8 fps × n_seconds, ≤ 1.25× for control loops), steps = max(4, n_steps·denoise^0.75) | — |
| 2 | style images: `LoadRandomImage`'s semantics on the given list (order kept), `ImageResize+` to 1024² | leaf (eden, essentials) |
| 3 | control ("shape") input → frames, fit to w×h | leaf (eden `Eden_AllMediaLoader`, essentials) |
| 4 | style mapping: animated RGB bands (`Animation_RGB_Mask`) or the shape input itself → k-means masks, one per style | leaf (eden) |
| 5 | diffusion mask (where sampling may change pixels): grow + blur | leaf (core, essentials) |
| 6 | checkpoint + AnimateLCM LoRA + prompts (positive = arg `prompt`, spec 2.0.0, default "" = the graph's; fixed negative) | core |
| 7 | one chained `IPAdapterAdvanced` per style, style i under mask i (the graph always chains six, missing styles under empty masks; those add exactly zero, so the pipeline skips them since 2026-10-21 — S5, first pass pixel-identical). Weight 1.25, `weight_type` = arg `ip_adapter_weight_type` (spec 2.0.0, default linear = the graph's; native: `attention.ip_layer_weight`, [native.md](native.md)) | IPAdapter_plus |
| 8 | preprocessor (always runs: it is the control preview; detectors with weights stay loaded per process, `leaf._DETECTORS`) + optional ControlNet | leaf (controlnet_aux), Advanced-ControlNet |
| 9 | AnimateDiff-LCM, looped uniform context (16 frames, overlap 5, closed loop; native: the same window count spaced evenly, `pipeline.WINDOWS`, since 2026-10-22; overlaps fused by `pipeline.FUSE` = gauss-sigma, the graph flat), DifferentialDiffusion | AnimateDiff-Evolved |
| 10 | start latent: encoded shape input, replaced by empty latent inside the mask when denoise ≥ 0.999 | core |
| 11 | first pass: KSampler lcm / sgm_uniform → VAE decode. Guidance: NAG at φ `nag_scale` on every step, cfg 1.0 (spec 2.0.0, [native.md](native.md) "Guidance: NAG"; native only); `info.guidance` records it. Lab exp `guidance: cfg` = the old cfg schedule (`cfg` on the first round(fraction × steps) steps, then exactly 1.0; ComfyUI path: ADE cfg keyframes at the midpoint sigma, `exp.cfg_switch_percent`; native: `Denoiser.cfg_steps`; `info.cfg_steps`). Graph: cfg 1.5 throughout. Optional loop noise (`loop_noise`, native only, below) | core |
| 11b | auto levels (not in the graph, 2026-10-21): `stretch_levels`, one linear curve for the whole loop from its brightness (max-channel) percentiles `LEVELS_CLIP` (5 % → black, 99.8 % → white at strength 1), same on R/G/B, gain ≤ `LEVELS_MAX_GAIN`; arg `auto_levels` 0–1 scales both points. Output = `first_pass_video` and the input of 12–14. ≈ 0.09 s on GPU at HD | — |
| 12 | optional latent upscale second pass (6 steps since batch 2c — the graph: 4; denoise 0.38; NAG like the first pass, graph cfg 1.5) | core |
| 13 | optional ESRGAN ×2 (runs whenever `upscale_esrgan`, even with `use_upscale` off), then one stretch to the exact output size | leaf (spandrel) |
| 14 | seamless loop: append frame 0, RIFE ×`rife_multiplier` (default 4 → 32 fps; the graph ×3 → 24 fps), drop the duplicate (`RIFE_OPTS`: dtype / compile / batch) | leaf (Frame-Interpolation's `rife_arch`) |
| 15 | encode the four mp4s | leaf (VideoHelperSuite's ffmpeg args) |

`info.stage_s` holds the wall time of each step (CUDA-synced at the boundaries). The optional
`progress` argument reports the same step names as they finish, plus ComfyUI progress-bar ticks;
`None` (the default) installs nothing ([service.md](service.md#progress)).

**Sizes** (spec 2.0.0, 2026-10-22; output size since 1.3.0; the graph took the first pass's `width` / `height`).
`output_width` × `output_height` (default 1920×1080) is the only size arg; every stage takes the output's shape on a
16-px grid (`contract.snap_size`, each side snapped on its own). **`contract.first_pass_size` is the one place that
decides the first pass**, used by the pipeline (step 1), by `resolve_args` (it rejects a first pass over
`MAX_FIRST_PASS_MP` 2.4 MP) and by the reference path (`lab.py::_render_ref` injects it as the graph's width /
height): with `use_upscale`, `density` megapixels; **without, the output size itself** (half per side when
ESRGAN's ×2 follows; Xander's call, so `density` only matters with the latent pass; a low-res preview is now
arg `draft`, below). Step 12 (`latent_input`) takes the pixel count of a 16:9
frame `upscale_resolution` wide, never fewer than the first pass, and step 13 stretches once to the exact size
(skipped when already exact). Legacy `width` / `height` (callers before 2.0.0, WZRD recipes) still work:
`contract._legacy_size` turns them into the output size + density that render the same first pass, with a
warning; `tflab/cases.py` was converted to output sizes (`UP_320` = a 320² first pass under the latent pass). 1920×1080 at the default density = 768×432 →
1024×576, the batch-2b sweet spot; 1920×640 → 992×336 → 1328×448. Why density is the size dial, not a quality
one, and why no aspect "buckets": batch `20261022-res` (`experiments/plan_res.py`; verdict in
[../research/00-overview.md](../research/00-overview.md), row S8).

**Draft and finish** (args `draft` + `finish_from`, spec 2.2.0, 2026-10-22; plan + WZRD hand-off:
[draft-pick-finish.md](../TODO/draft-pick-finish.md)). `texture_flow` has two stages with a resume point between
them: the **first-pass stage** (steps 1–11: setup, conditioning, sampling) and the **finish stage** (VAE decode,
11b, 12–15). `draft=True` runs the first-pass stage, 11b, 14 and 15 at the first pass's own size
(`contract.first_pass_size` of the *final's* args: the draft is that final's first pass, not a low-res render)
and skips 12, 13 and the stretch; ESRGAN isn't even loaded. `resume={"latent", "previews"}` skips steps 5, 8
(preprocessor + ControlNet, not loaded: `job_needs(first_pass=False)`) and 10–11, reruns 2–4 (the latent pass's
IP-Adapter conditioning and style masks need them, ≈ 1 s), calls `model_manager().wait_all()` before the latent
pass draws its noise, and copies the draft's two preview mp4s instead of encoding them. `keep_latent` hands the
sampled latent back (CPU fp32) for `tflab/service.py` to save as a bundle (`tflab/drafts.py`, [deploy.md](deploy.md)
"Draft bundles"). Native path only: `resume` with the ComfyUI path raises (`draft` works on both). `info.stage` =
`full` | `draft` | `finish`; a finish's `stage_s` has `resume` instead of `diffusion_mask` / `controlnet` /
`sample`. Gates (2026-10-22, RTX PRO 6000): a normal render through the split is pixel-identical to `main` (q1,
`ab` vs a baseline rendered at `e2c8303`, 17.9 vs 18.1 s). `lab.py::draft_finish` (q1 + latent pass + ESRGAN,
1280×960 output, 656×496 first pass, one container): finish vs full render first pass **pixel-identical**, both
previews byte-identical, final SSIM 0.98 (RIFE noise); full 44.7 s (first on the container, cold encoders), draft
14.6 s, finish 26.2 s (latent pass 13.8, RIFE 4.3, encode 5.9); bundle 6.7 MB. The VAE-chunking trap below did not
bite at this size (one chunk either way); long HD drafts may split differently on the finish's container: SSIM ≈ 1,
from one frame on. `deploy.py::draft_check`: a finish on another container decodes the first pass pixel-identically.

**Loop noise** (arg `loop_noise`, spec 1.6.0, 2026-10-22; not in the graph, native only, 0 = today's pixels). An
aesthetic dial Xander picked from batch `20261022-loop-noise` (`experiments/plan_loopnoise.py`): "higher values
create more static video where the shape control is not changing, so the shape control peers through more easily
(possibly allowing a lower controlnet strength) … another aesthetic dial, not better/worse". Rated 0.5 = today
(3/5) on q1, 0.25 2/5, 0.75 1/5. Mechanism (`native/sampling.py::periodic_noise`, `sample`): P_f = Σ_k c_k·(cos kθ_f·A_k +
sin kθ_f·B_k), θ_f = 2π·f/N, c ∝ (1, .5, .25) normalised, so each frame's P_f is exactly N(0, I), smooth in time,
periodic over the first pass's N frames, white in space; mixed as √(1−ρ)·today's + √ρ·P from its own generator
(seed + `LOOP_NOISE_SEED_OFFSET`), so ρ 0 draws nothing extra. The arg mixes the start noise and the **first
re-noise only** (`per_step` 1): without a diffusion mask the start noise itself is a no-op ([native.md](native.md)
"Traps", step 0), so the first re-noise is what the render really starts from. Rejected in the batch: mixing every
step's re-noise (rated 1–2/5; breaks into noisy texture from ρ 0.25, AnimateDiff can't denoise noise that doesn't
average out across a window). First-pass jerk rises with ρ (hd15 0.16 → 0.32 at 0.5; [benchmarks.md](benchmarks.md))
— that is the denser texture, not window jumps. No speed cost. The exp knob `loop_noise` (dict) overrides the arg
and still reaches every-step mixing, other harmonics and the latent pass (`tflab/exp.py`). The ComfyUI path raises
for `loop_noise` > 0.

## Traps

- **Graph literal floats are load-bearing.** `FPS = 8.000000000000002`, `MOTION_EFFECT = 1.1000000000000003`, … are
  the graph's own values (UI float noise). Rounding them shifts frame timing / step boundaries and breaks
  pixel parity.
- **Production departs from the graph on purpose since 2026-10-21** (experiment batch 1, Xander's review):
  cfg (now args: 1.6 on the first 70 % of first-pass steps then 1.0, latent pass 1.0, since the 2026-10-22 bisect;
  `CFG` keeps the graph's 1.5000000000000002), `CN_END_PERCENT` 0.6 (was 1), `ESRGAN_MODEL`
  2x-NomosUni compact through `esrgan_fp16` (was RealESRGAN_x2plus, tiled fp32), and `NEGATIVE_PROMPT` without
  the Yogi embedding (looked identical without it); plus step 11b auto levels, default strength 1 (the graph has none), and RIFE ×4 → 32 fps (arg `rife_multiplier`, spec 1.5.0, 2026-10-22: Xander wants more in-between frames to slow loops down live; the graph ×3 → 24 fps, still `OUTPUT_FPS`'s literal). `REFERENCE_EXP` is the exp dict that puts the graph's values back; `lab.py::parity`
  renders the lab side with it, so the frozen-reference gate still proves the code paths. A new departure goes
  into both the constant and `REFERENCE_EXP` (with its `tflab/exp.py` knob), or parity starts failing.
- **RIFE is nondeterministic on GPU:** the final video differs run to run at SSIM ≈ 0.97 even with
  identical inputs. `first_pass_video` (all diffusion work) is deterministic — judge parity there.
  (2026-10-21: the RIFE node alone, fed identical frames twice, differs by ≤ 1 LSB — so the 0.97 floor
  comes from somewhere between the node and the encoded file, not the RIFE kernels; unexplained.)
- **The graph's k-means (`MaskFromRGB_KMeans`) was nondeterministic**: CUDA `scatter_add_` float atomics in
  its Lloyd update made the node differ from itself (masks ± 8e-3 on a 6-cluster GIF), so colour-region renders
  (`map_shape_input_to_ip_masks`, e.g. q1) never reproduced themselves — the likely cause of the q1 misses in
  the parity history below. `leaf._kmeans` sums per cluster with plain reductions: deterministic, and within
  that noise of the node. q1 reproduces itself since 2026-10-21 (`9d7295b`).
- **`ensemble=True` is a no-op** (both the old and the bumped Frame-Interpolation): the node calls
  `IFNet(img0, img1, t, scale_list, fast_mode, ensemble)` positionally into
  `forward(..., scale_list, training, fastmode, ensemble=False)`, so `fast_mode` lands on `training`,
  `ensemble` on `fastmode`, and ensembling never runs. Harmless (it's what every render ever did).
- **VAE decode batch size depends on free VRAM, so the first pass does too.** `comfy/sd.py` `VAE.decode`
  splits the frames into chunks of `int(free_vram / memory_used_decode)`, budgeting ≈ 1.5 GB per 768×448
  frame (bf16; scales with pixel area). A different chunking changes the cuDNN kernels → frames from the
  split point onward differ by up to ≈ 30–80 LSB (SSIM ≈ 0.98–0.99, invisible); latents are unaffected.
  Two renders are bit-comparable only when each saw the same free VRAM at decode. Consequences: (1)
  `parity` frees the other side before each render (`isolate`, default) — reference server and lab share
  one GPU, and whoever holds VRAM shifts the other's split; (2) on L40S (≈ 40 GB free) any render needing
  > ≈ 26 frames' budget (q3: 30 frames) splits even alone, so warm-vs-cold containers can differ; RTX PRO
  6000 (96 GB) keeps the quick suite in one chunk; (3) long renders in production (e.g. 120 frames)
  always split, at a point set by what that container has loaded — same args are not bit-reproducible
  across warm/cold containers. The cond/uncond UNet batching in `comfy/samplers.py` is also
  free-VRAM-dependent, but stays batched (≈ 39 GB seen vs ≈ 5 GB needed) in every case measured.
- `CONTROLNETS` mirrors api.yaml's `preprocessor1` remap and spec.yaml's `preprocessor1` choices; `Renderer.boot` asserts both (and `tools/spec_check.py` checks them locally).
- Seeds: omitted / -1 / "random" → `contract.resolve_args` draws one; parity forces both sides to 1234.
- The ComfyUI server path uses fresh per-request input paths, so its output cache only ever reuses the
  loaders — the same thing `cached_node` caches. There is no hidden cache advantage on either side.

## Parity history

2026-10-21 (batch-1 adoptions, L40S, `--only q1`): **q1_regions_img2img misses the frozen reference** — first pass
SSIM 0.981, deterministic (the same lab and reference frames at HEAD, before S5 `2847c01^` and with `REFERENCE_EXP`), so it
predates batch 1 and is not noise; uninvestigated (q1 is the newer GIF-img2img + colour-region case). The lab
side is unchanged by the adoptions, which is what the gate is for now.

2026-10-20 (WZRD, L40S, 14 cases covering every branch): `first_pass_video`, `control_signal_preview`,
`mapping_motion_preview` pixel-identical in every case; final video SSIM 0.964–0.996 (= RIFE noise:
script-vs-script 0.971 vs script-vs-ComfyUI 0.970 on smoke). Script render time 5–30 % below ComfyUI's on
the same container (a constant 1.5–4 s of server/graph overhead).

2026-10-21 (this repo, L40S, all 14 cases, vendored + pruned tree vs the frozen reference): same result —
first pass, control and mapping previews pixel-identical in all 14; final SSIM 0.965–0.996, equal to
lab-vs-lab noise in every case; lab 15 % faster in total (251 s vs 295 s of render time).

2026-10-21 (`exp/render-core`, rendering through `tflab/service.py::Renderer`, L40S, all 14): first pass,
control and mapping previews pixel-identical in all 14; final SSIM 0.964–0.996; ref 294 s vs lab 177 s.

2026-10-21 (`exp/q1-parity`, quick suite q1/q2/q3, L40S): without isolation all three first passes
mismatched (max_abs 33–84, SSIM 0.984–0.994) — and so did the frozen reference against *itself* on a
second render, while lab-vs-lab matched. Every deviant render diverged from one frame to the end (the VAE
decode chunk boundary, see Traps), and the vendored tree was byte-identical to upstream at the pins on the
render path (before the `exp/cheap-wins` detector patch). With `isolate` (each side frees the GPU first): all three pixel-identical, run sequentially on
one container. The full suite never saw it: at 320–384 px the 16–20 frames fit one decode chunk.

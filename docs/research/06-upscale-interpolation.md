# 06 — Post-diffusion stages: upscale, frame interpolation, output (research, 2026-10-21)

Scope: everything after the first-pass VAE decode — the optional latent-upscale second pass (pipeline
step 12), RealESRGAN_x2plus → 1920 px (step 13), loop + RIFE 4.7 ×3 to 24 fps (step 14), encode (step 15),
and what WZRD does with the files. Baseline on the RTX PRO 6000, `bench_hd_15s` (120 frames, 768×448 →
1280 latent pass → ESRGAN → 1920, `docs/reference/benchmarks.md`): **upscale_pass 63 s, esrgan 36 s,
rife 6.9 s, encode 8 s** of a ≈ 165 s render (209 s was the total before the RIFE bump cut rife 51 → 6.9 s).

## What the code does today (read before picking anything)

Facts from `tflab/pipeline.py` and the vendored nodes that change the ranking:

- **ESRGAN runs in fp32, tiled, one tile at a time.** `comfy_extras/nodes_upscale_model.py::ImageUpscaleWithModel`
  never casts the model to half; it tiles every frame at 512² with 32 px overlap (a 1280×747 frame = 6
  tiles ≈ 1.6× the frame's pixels) and loops frames sequentially. 121 frames in 36 s = **3.4 fps**.
- **ESRGAN overshoots and throws pixels away.** 1280 long side ×2 = 2560, then `resize` down to 1920.
  ≈ 44 % of ESRGAN's output pixels are discarded.
- **The "latent" pass is a pixel hires-fix:** resize the decoded frames to 1280, VAE-encode, KSampler
  (LCM, 4 steps at denoise 0.38, **cfg 1.5 → 2 UNet calls per step**, full AnimateDiff context windows),
  VAE-decode. So 63 s ≈ 8 UNet evaluations over 120 frames at 2.8× the first pass's pixels + a 1280 VAE
  encode/decode (≈ 10 s, extrapolated from the VAE rows in `benchmarks.md`).
- **RIFE** runs at 1920 (after ESRGAN, on the 121 looped frames), `rife47.pth`, `scale_factor=1`. The
  vendored Frame-Interpolation node (`26545cc`) already ships `rife426.pth` support; its fp16 / batch /
  compile inputs were measured to give nothing (`benchmarks.md`, RIFE pack bump). RIFE is no longer a speed
  target — only a quality one.
- The loop is closed at interpolation: frame 0 is appended, RIFE interpolates the last→first gap, the
  duplicate is dropped. Any replacement interpolator or *temporal* upscaler must preserve that (see
  "Loop seam" below).

## 1. Ranked shortlist

| # | Name | What it is | Why it might help | SD1.5? | Speed / quality claim (source) | Maturity | License | Risk to the look | Effort | Links |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Same ESRGAN, run properly** (fp16/bf16, untiled, batched, channels_last; later `torch.compile`/TensorRT) | Call the same `RealESRGAN_x2plus.pth` through spandrel directly in half precision, whole frames, several frames per batch | 36 s stage is 17 % of the HD render and is running in the slowest possible mode | n/a (post) | traiNNer-redux bench: ESRGAN 2× (pixel-unshuffle = x2plus's arch) **18.7 fps fp16, 24.8 fps channels_last** at 640×480 on a 4090 ([benchmarks](https://trainner-redux.readthedocs.io/en/dev/benchmarks.html)); ComfyUI fp16 upscale node author measured 2.2–2.6× vs fp32 at 67.6 dB PSNR ([WeightFerry](https://comfy.icu/node/WeightFerryUpscaleWithModelHalf)). **Estimate 36 s → 10–17 s** | spandrel 0.4.2 already in `requirements.lock` (MIT, active 2026-04) | BSD-3 (Real-ESRGAN) | **None** (same weights; fp16 ≈ 45–67 dB from fp32) | S | [spandrel](https://github.com/chaiNNer-org/spandrel), [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |
| 2 | **Fix the resolution plan** (latent pass at 960–1024 so ESRGAN ×2 lands on ~1920) | Arg / constant change: stop rendering 2560 px to throw 44 % away | Cuts both the latent pass and ESRGAN by the pixel ratio | yes | Pixel arithmetic: 1024 → 0.64× pixels (pass ≈ 63 → ~42 s, ESRGAN ≈ 36 → ~23 s); 960 → 0.56× (≈ 36 s / 20 s), ESRGAN output exactly 1920 | `upscale_resolution` is already a spec arg (range 1024–1536; 960 needs the minimum lowered, a non-breaking widening) | — | **Medium**: pass 2 re-diffuses at 1.25–1.33× instead of 1.67×, so SD's own fine texture is coarser; judge on a sheet | S | `tflab/spec.yaml` `upscale_resolution` |
| 3 | **Cheaper second pass: cfg 1.0, 3 steps** | In step 12 only: `cfg=1.0` (ComfyUI then skips the uncond batch) and/or `UPSCALE_STEPS` 4 → 3 at the same denoise | Pass 2 only refines (denoise 0.38); the negative prompt / TI embedding already shaped pass 1 | yes | Halves UNet calls: ≈ 63 → ~35 s (cfg 1), ~28 s (cfg 1 + 3 steps). Community LCM+AnimateDiff advice: CFG 1–2 for LCM, gains flatten past ~4–6 steps ([tutorial notes](https://lilys.ai/vi/notes/comfyui-20260813/lcm-animatediff-hd-turbo)) — anecdotal, measure | trivial constants | — | **Low–medium**: lost negative in pass 2 may let a little "people/text" creep back; slightly softer refine | S | `tflab/pipeline.py` step 12 |
| 4 | **Fast 2× SR net** — off the shelf (Compact / SPAN), then a **custom one distilled from our own pipeline** | Swap x2plus for a 0.6–2.6 M-param 2× net; later train a Compact/SPAN on (first-pass frame → today's final 1920 frame) pairs so one tiny net reproduces "latent pass + ESRGAN" | 10–30× faster than ESRGAN; the distilled version could replace the 63 s pass *and* the 36 s ESRGAN | n/a (post) | Same bench, 2× fp16 @ 640×480, 4090: **Compact 149 / 246 fps (CL)**, SPAN 84 fps, SPAN_S 102 fps vs ESRGAN 18.7 ([benchmarks](https://trainner-redux.readthedocs.io/en/dev/benchmarks.html)) → est. **1.5–4.5 s** for our 121 frames | OpenModelDB permissive picks: [2x-NomosUni-compact-otf-medium](https://openmodeldb.info/models/2x-NomosUni-compact-otf-medium), [2x-NomosUni-span-multijpg](https://openmodeldb.info/models/2x-NomosUni-span-multijpg) (CC-BY-4.0, 2024-01), [2x-ModernSpanimationV1](https://openmodeldb.info/models/2x-ModernSpanimationV1) (MIT); training: [traiNNer-redux](https://github.com/the-database/traiNNer-redux) | CC-BY-4.0 / MIT / BSD | **Medium–high off the shelf** (x2plus's degradation-trained smoothing is part of the painterly look; others are sharper/cleaner). **Low for the distilled one** (teacher = today's output, so the look is the target by construction) | S (swap) / M (distil) | [Phhofm models](https://github.com/Phhofm/models), [SPAN](https://github.com/hongyuanyu/SPAN) |
| 5 | **RIFE 4.26 / 4.25 + `scale_factor` 0.5** | Newer Practical-RIFE weights; flow estimated at half res | Fewer ghosting/tearing artefacts on big 8 fps jumps; maintainer: "4.24+ is quite suitable for post-processing of some diffusion model generated videos" | n/a | README recommends 4.25 for most scenes; 4.26 "a little bit better for artifacts", difference very small ([README](https://github.com/hzwer/Practical-RIFE), [#112](https://github.com/hzwer/Practical-RIFE/issues/112)); `--scale 0.5` recommended for 4K-class motion | 4.25/4.26 dated 2024-09; no newer RIFE planned (maintainer moved to LLM work, [#144](https://github.com/hzwer/Practical-RIFE/issues/144)); `rife426.pth` already supported by the vendored node | MIT | **Low** (interpolated frames only; crossfade-vs-warp character may shift slightly on morphs) | S | [Frame-Interpolation node](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) |
| 6 | **FlashVSR v1.1 / FlashVSR+** (bigger swing) | One-step, streaming diffusion VSR on a Wan2.1-1.3B-class backbone, 4× | Could replace *both* the latent pass and ESRGAN: first pass 768×448 → 4× → downscale to 1920, temporally consistent | no (own video model) | ~17 fps for 768×1408 output on one A100, ~12× faster than prior one-step VSR ([arXiv 2510.12747](https://arxiv.org/abs/2510.12747)); FlashVSR+ (2026-10-13): up to 2× DiT speedup, −45 % memory, untiled 4K on a 24 GB 4090 ([arXiv 2610.17552](https://arxiv.org/abs/2610.17552)) → est. 10–25 s for 120 frames at 1920 | v1.1 2025-11, 1.9k★, 9k HF downloads/month; FlashVSR+ 2026-10 (very new); ComfyUI node [1038lab/ComfyUI-FlashVSR](https://github.com/1038lab/ComfyUI-FlashVSR) | Apache-2.0 (code; v1.1 weights card Apache-2.0; FlashVSR+ weights license not stated) | **High**: realism-restoration prior trained on real video will "re-photograph" painterly textures; streaming = causal, so the loop seam needs wrap-padding | M | [FlashVSR](https://github.com/OpenImagingLab/FlashVSR), [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus), [weights](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1) |
| 7 | **Attention cuts at high res in pass 2**: ToDo (token downsampling) or HiDiffusion's MSW-MSA only | Training-free attention patches on the UNet's top blocks | Pass 2 runs at 1280 where self-attention cost dominates | yes (SD1.5 designed) | ToDo: up to 2× at common sizes, 4.5× at 2048² ([arXiv 2402.13573](https://arxiv.org/abs/2402.13573), IJCAI 2024); HiDiffusion 1.5–6× vs prior hi-res methods ([arXiv 2311.17528](https://arxiv.org/abs/2311.17528)); jankhidiffusion author: MSW-MSA "a big performance boost for SD 1.5 at high res" (anecdotal) | ToDo 2024, no maintained ComfyUI node found; [jankhidiffusion](https://github.com/blepping/comfyui_jankhidiffusion) Apache-2.0, active | Apache-2.0 | **Medium**: changes spatial attention → texture changes; untested with AnimateDiff-Evolved's patched attention + IP-Adapter masks | M | as linked |

Expected stacking for the HD case if 1 + 2 (at 1024) + 3 land: ESRGAN 36 → ~7–11 s, latent pass 63 → ~22–28 s,
i.e. **≈ 165 s → ≈ 96 s** (≈ −69 s) with the same models. Pick 4 (distilled) is the route to removing ~90 s outright.

## 2. Candidate details

### 1. Same ESRGAN, run properly (do this first)

- **Evidence.** The current node: fp32, 512² tiles + 32 px overlap, one tile per call, frames in sequence
  (vendored `comfy_extras/nodes_upscale_model.py`). traiNNer-redux's table (RTX 4090, 1×3×480×640, 5 warm
  runs) lists `esrgan use_pixel_unshuffle=True 2x fp16` — the x2plus architecture — at 18.70 fps, 24.75 fps
  channels_last, 0.70 GB VRAM. Scaling by pixels (our frame is 3.1× larger) gives ~6–8 fps on a 4090 →
  15–20 s for 121 frames; the RTX PRO 6000 is somewhat faster than a 4090 in fp16 tensor throughput, so
  ~10–17 s, before compile. A TensorRT FP16 ESRGAN node claims a further 3–4× over PyTorch
  ([ComfyUI-Upscaler-Tensorrt](https://github.com/yuvraj108c/ComfyUI-Upscaler-Tensorrt)), but engines are
  shape-specific (every output aspect ratio = a new engine build); try `torch.compile(mode="max-autotune")`
  first.
- **Where it slots.** Step 13. `docs/TODO/comfyui-exit.md` phase 1 already plans "ESRGAN → spandrel
  directly"; do it there: `ModelLoader().load_from_file(...)`, `.half()` (spandrel reports
  `supports_half` / `supports_bfloat16` per arch), `memory_format=torch.channels_last`, batches of 4–8
  whole frames (96 GB makes tiling pointless), then the same `resize` to 1920.
- **A/B.** Not pixel-identical by construction (fp16). Run `lab.py::run --case upscale_esrgan` (one render,
  ESRGAN on, latent 1024) before/after and compare the ESRGAN output frames: expect PSNR ≥ 45 dB vs fp32 and
  an invisible sheet; stage seconds from `info["stage_s"]["esrgan"]`. One `bench_hd_15s` run (≈ $0.18)
  for the headline number.
- **Caveats.** bf16 drifts more from fp32 than fp16 for ESRGAN (WeightFerry note) — prefer fp16. Clamp
  output to [0, 1] as the node does.

### 2. Fix the resolution plan

- **Evidence.** Pure arithmetic: today the pass renders 1280×~747, ESRGAN makes 2560×~1494, and resize keeps
  1920×~1120 (56 % of the pixels). Both stages scale ~linearly with pixels at these sizes (the per-step cost
  ratio pass-2/pass-1 in `benchmarks.md` is ≈ 2.6 for 2.8× pixels).
- **Where it slots.** `upscale_resolution` default 1280 → 1024 (in range today) or 960 (lower the spec
  minimum to 960 — a widening, so a minor `version` bump under rule 8).
- **A/B.** Arg-only, so `lab.py::run --case bench_hd_15s` with `upscale_resolution` 1280 / 1024 / 960 and a
  side-by-side sheet of final frames. This is a look decision for Xander, not a metric one: what pass 2
  contributes is SD-scale micro-texture, and its scale relative to the final 1920 frame changes.
- **Caveats.** If the pass-2 detail at 1280 is what he likes, keep 1280 and instead replace ESRGAN's
  ×2-then-shrink with a ×1.5 path (ESRGAN on a 0.75× downscale, or the distilled net in pick 4).

### 3. Cheaper second pass (cfg 1, 3 steps)

- **Evidence.** Pass 2 is 8 UNet evaluations/frame (4 steps × cond+uncond). ComfyUI's sampler drops the
  uncond batch when `cfg == 1.0`, halving UNet work; the 1280 VAE encode/decode (~10 s) is unaffected.
  The research roadmap already lists "test cfg 1.0 with the existing LCM LoRA" for pass 1; pass 2 is the
  safer place to try it first because denoise 0.38 keeps pass-1 structure and colour.
- **Where it slots.** Step 12: new constants `UPSCALE_CFG`, and `UPSCALE_STEPS` 4 → 3 (KSampler with
  denoise 0.38 builds a ⌊steps/denoise⌋-step schedule and runs the last `steps`; check the sigma table
  rather than assume).
- **A/B.** It's an experiment: `lab.py::ab --only q3 --label pass2-cfg1` (q3 is the quick case with the
  latent upscale; rule 9 one render) + one `bench_hd_15s`. Watch for faces/text creeping in where the
  negative TI embedding no longer acts.
- **Caveats.** Context windows (16 frames, overlap 5 ≈ 1.45× frame work) also apply in pass 2; a smaller
  overlap only in pass 2 is a further cheap knob (low denoise → seams matter less), but needs ADE context
  options per sampler call.

### 4. Fast 2× SR net, then distil the whole upscale stage

- **Evidence (speed).** traiNNer-redux 2× fp16 rows (4090, 640×480): compact 149.2 fps (246.4 CL, 0.6 M
  params), ultracompact 281.9, span 83.7, span_s 102.2, artcnn_r8f64 97.1, vs esrgan-unshuffle 18.7. Slower
  "quality" archs are no faster than ESRGAN: realplksr 9.0, mosr 9.6, rcan 5.9 (rcan_unshuffle 20.6),
  omnisr 7.9, swinir_s 1.0, hat_s 0.64, dat_2 0.29, atd 0.35 fps.
- **Evidence (quality / license).** OpenModelDB (671 models; JSON data last updated 2026-08-14) has very few
  2× models aimed at AI imagery: only the 2023 Lexica set (2x-LexicaRRDBNet / _Sharp, 2x-LexicaSwinIR;
  CC-BY-4.0, "no degradations, for AI-generated outputs") — same arch/speed as x2plus or slower. Most
  recent and best-reviewed 2× models are **CC-BY-NC-SA** (Kim2091's AnimeSharpV2/V3/V4, UltraSharpV2,
  StarSample V2 2026-02, LiveActionV1). Fast general ones:
  2x-NomosUni-compact-otf-medium / -span-multijpg(-ldl) (Helaman, CC-BY-4.0, universal, light
  degradation), 2x-ModernSpanimationV1 (MIT, animation), Real-ESRGAN's own 2× compact
  `realesrganv2-animevideo-xsx2` (BSD-3, 2021).
- **The distillation idea.** Generate N thousand (first-pass frame, final 1920 frame) pairs from the
  current pipeline across recipes (we already render them; WZRD's `library.db` has Xander's rated
  renders and args), train a 2× or 2.5× SPAN/Compact (or a tiny temporal variant fed 3 neighbouring frames)
  with traiNNer-redux. Teacher = today's latent pass + ESRGAN, so the look is preserved by construction;
  inference ~2–5 s instead of ~99 s. Same philosophy as the roadmap's track 3 (pipeline as teacher). Risk:
  the latent pass hallucinates new detail guided by IP-Adapter style; a 1–3 M-param net learns an average
  of that, so expect "slightly less invented detail" — measure against Xander's ratings, not PSNR.
- **A/B.** Off-the-shelf swap: `run --case upscale_esrgan` with the model name swapped (models into a
  `textureflow-lab-*` volume, never `textureflow-models`), sheet vs x2plus. Distilled: held-out recipes,
  sheet + a blind 0–9 rating pass in WZRD's Studio.
- **Caveats.** Per-frame SR is temporally stable only as far as the input is; Compact/SPAN are
  deterministic so they don't add flicker, but they can't fix it either. Check spandrel supports the arch
  (SPAN, Compact, RealPLKSR, MoSR, RCAN all supported in spandrel ≥ 0.4.1).

### 5. RIFE 4.26 / 4.25, scale_factor 0.5

- **Evidence.** Practical-RIFE README (MIT, pushed 2026-08): 4.25 (2024-09-19, "more flow blocks", anime
  "significantly improved") is the recommended default; 4.26 (2024-09-21) needs mod-64 input in the
  upstream script ([#109](https://github.com/hzwer/Practical-RIFE/issues/109)); 4.25.lite and 4.22.lite
  exist; "4.24+ is quite suitable for post-processing of some diffusion model generated videos". The
  vendored node's checkpoint table has `rife47`, `rife49`, `rife417`, `rife426` (4.25 isn't listed; 4.26
  disables `ensemble` and uses a 5-level `scale_list`).
- **Where it slots.** Step 14: `ckpt_name="rife426.pth"` (weights into a lab volume), and try
  `scale_factor=0.5`: flow is estimated at half resolution, which handles the large per-frame jumps of
  8 fps abstract motion at 1920 px better and is cheaper.
- **A/B.** Final video only (RIFE is nondeterministic: final-video SSIM ≈ 0.97 is noise, CLAUDE.md
  debugging priors), so judge on a slowed-down side-by-side of a fast-morph case + `stage_s["rife"]`.
- **Caveats.** Check 1920×1120 vs mod-64 in the node's padding path for 4.26 (1120 is not a multiple of 64).

### 6. FlashVSR v1.1 / FlashVSR+ (the only video upscaler fast enough to matter)

- **Evidence.** One-step streaming VSR with locality-constrained sparse attention and a tiny conditional
  decoder; ~17 fps at 768×1408 output on an A100; designed and "strongly recommended" for 4×. The v1
  Block-Sparse-Attention kernel is only validated on A100/A800 (limited on H200, unknown on RTX 50 /
  Blackwell); FlashVSR+ (2026-10-13) adds Triton / plain-SDPA backends and claims untiled 4K on a 4090.
- **Where it slots.** Replace steps 12 + 13: first-pass frames (768×448) → FlashVSR 4× (3072×1792) →
  resize to 1920. Lab-only experiment in its own image layer (Wan VAE + DiT weights, ~6 GB).
- **A/B.** Cost: one render ≈ boot + 15–25 s. Compare to the full current stack on `bench_hd_15s` frames.
- **Caveats.** (a) Trained to restore *real* degraded video: expect sharpened, photographic micro-detail
  replacing SD1.5's painterly texture — the main risk. (b) Streaming = causal: the first frames have no
  past context, so the loop seam can pop; wrap-pad (prepend the last ~8–16 frames, append the first ones,
  crop). (c) Third-party ComfyUI ports have shipped without the sparse-attention module and lose quality
  (README warning).

### Loop seam (applies to every temporal model)

Per-frame upscalers (ESRGAN, Compact, SPAN) can't break the loop. Anything with temporal state — FlashVSR,
SeedVR2, RealBasicVSR, a temporal distilled net, or a multi-frame interpolator — must see the clip
circularly: pad with the wrapped frames on both ends, process, crop back to the original range, then do the
existing frame-0-append + RIFE closure. The current RIFE step is already correct (it interpolates the
last→first gap).

### Output for projection (no change recommended)

- **Encode** is 8 s. Blackwell RTX PRO 6000 has 9th-gen NVENC (adds 4:2:2 H.264/HEVC, better HEVC/AV1;
  [PNY](https://www.pny.com/nvidia-rtx-pro-6000-blackwell)); `VENDOR.md` already notes the unused
  `nvenc_hevc-mp4` + `p010le` path needs `hevc_nvenc` and the `video` driver capability in the image
  (unverified on Modal — test `ffmpeg -encoders | grep nvenc` in a container). Upside ≤ ~6 s; low priority.
- **HAP.** WZRD already transcodes the mp4 to HAP locally (`render-core/src/video.rs` handles Hap1 and
  HapY = HAP Q; WZRD's own doc says HAP "is 2–10× the mp4 and regenerates in seconds"). Producing HAP on
  Modal would multiply transfer size for no gain — keep mp4 as the master. If banding shows in dark additive
  gradients, prefer HAP Q (BC3 YCoCg) over plain HAP (BC1) and keep the hevc10 master.

## 3. Checked and rejected

| Candidate | Reason |
|---|---|
| **SeedVR2 3B/7B** ([paper](https://arxiv.org/abs/2506.05301), [ComfyUI node](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler), Apache-2.0) | Community H100 number: 149 frames 480p→1080p in ≈ 361 s (≈ 2.4 s/frame, [model card](https://huggingface.co/numz/SeedVR2_comfyUI)) → ~5 min for our clip vs 36 s; realism prior ("plastic" look reported) |
| **STAR** ([repo](https://github.com/NJU-PCALab/STAR)), **VEnhancer** ([repo](https://github.com/Vchitect/VEnhancer)) | Multi-step T2V-model-based VSR, minutes per clip; no license file on either |
| **Upscale-A-Video** ([repo](https://github.com/sczhou/Upscale-A-Video)) | S-Lab non-commercial license, multi-step, last push 2024-09 |
| **DOVE** ([repo](https://github.com/zhengchen1999/DOVE), NeurIPS 2025) | One-step but on CogVideoX1.5-5B (heavy; CogVideoX model-license terms); realism restoration |
| **RealBasicVSR** ([repo](https://github.com/ckkelvinchan/RealBasicVSR)) | 2022, 4× for degraded real video, mmediting stack; superseded |
| **InfVSR / UltraVSR / DUO-VSR / FastVSR** ([InfVSR](https://arxiv.org/abs/2510.00948), [UltraVSR](https://arxiv.org/abs/2505.19958)) | 2025–26 research one-step VSR; realism-restoration target, weights/maintenance unclear; FlashVSR is the representative to test |
| **DAT2 / HAT / ATD / SwinIR / DRCT 2× or 4×** (incl. 4x-UltraSharpV2 DAT2, 4x-LexicaHAT, 4x-LexicaDAT2) | 15–65× slower than fp16 ESRGAN in the traiNNer-redux table (0.29–1.0 fps @ 640×480) — would turn 36 s into 10+ min |
| **RealPLKSR / MoSR / RCAN / OmniSR 2×** (incl. AnimeSharpV2 RPLKSR/MoSR, AnimeSharpV4 RCAN) | No faster than fp16 ESRGAN (6–21 fps vs 18.7); Kim2091's models CC-BY-NC-SA |
| **Kim2091 / StarSample / LiveAction / Adore models** (2024–2026) | anime/live-action targeted |
| **Tile ControlNet hires fix / Ultimate SD Upscale** ([USDU](https://github.com/ssitu/ComfyUI_UltimateSDUpscale), [TiledDiffusion](https://github.com/shiimizu/ComfyUI-TiledDiffusion)) | Adds a ControlNet forward or tile overlap → *slower*; tiling exists for low VRAM, irrelevant on 96 GB; tile seams under AnimateDiff. Only worth it to push denoise higher for more detail (a quality, not speed, experiment) |
| **DemoFusion / ScaleCrafter / FouriScale / Kohya Deep Shrink** ([DemoFusion](https://github.com/PRIS-CV/DemoFusion), [ScaleCrafter](https://github.com/YingqingHe/ScaleCrafter), [FouriScale](https://github.com/LeonHLJ/FouriScale)) | Methods for generating *directly* at high res; a full-step 1280 first pass costs ≈ 2.6× today's 39 s, more than the current 4-step low-denoise pass 2. DemoFusion is multi-pass and slower still |
| **HiDiffusion RAU-Net** ([repo](https://github.com/megvii-research/HiDiffusion)) | Solves object duplication when generating from scratch at high res — we don't have that problem (pass 2 is img2img). Only its MSW-MSA attention is a candidate (shortlist #7) |
| **GIMM-VFI** ([repo](https://github.com/GSeanCDAT/GIMM-VFI), [kijai node](https://github.com/kijai/ComfyUI-GIMM-VFI)) | S-Lab non-commercial license; community timing 25–53 s vs RIFE 9 s on the same clip; "cottage cheese" artefacts on extreme frames ([wanx notes](https://wanx-troopers.github.io/vfi.html)) |
| **FILM** ([repo](https://github.com/google-research/frame-interpolation), Apache-2.0) | Good on large motion, but 5–10× slower than RIFE and repo inactive since 2024-08; keep as a quality fallback only if RIFE 4.26 still ghosts on fast morphs |
| **AMT** ([repo](https://github.com/MCG-NKU/AMT)) | CC-BY-NC-4.0, 2023 |
| **EMA-VFI / VFIMamba** ([EMA-VFI](https://github.com/MCG-NJU/EMA-VFI), [VFIMamba](https://github.com/MCG-NJU/VFIMamba)) | 2023/2024 benchmark models, slower than RIFE, no maintenance; no evidence of a perceptual win on abstract content |
| **LDMVFI / diffusion VFI** ([LDMVFI](https://github.com/danier97/LDMVFI), [SPEED 2026](https://arxiv.org/abs/2607.15585)) | Seconds per frame, research code; for us the interpolated frames are crossfade-like morphs where RIFE is already adequate |
| **Diffuse at 12 fps, RIFE ×2** | +50 % frames in both diffusion passes (≈ +50 s on the HD case) to shorten RIFE gaps; AnimateDiff's per-frame motion stays the same, so the loop also plays 1.5× slower unless motion_scale/frame count change — a look change at a large cost. Not worth it while RIFE ×3 is acceptable |
| **RIFE fp16 / batching / torch.compile / TensorRT** | fp16/batch/compile measured: no gain (`benchmarks.md`); RIFE is 6.9 s, TensorRT also has GridSample regressions in TRT 10 ([vs-mlrt](https://github.com/AmusementClub/vs-mlrt)) |
| **HAP encoding on Modal** | WZRD transcodes locally in seconds; HAP is 2–10× bigger to transfer |

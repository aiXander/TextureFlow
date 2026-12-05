# TextureFlow component-upgrade scan — overview (2026-10-21)

**Status:** batch 1 (2026-10-21) tested Xander's picks; batches 2 / 2b / 2c (HD 16:9, same day) settled the latent pass + first-pass steps. The
table below is the live status of every candidate — **start here when picking next steps**; the numbered files
hold the evidence. Numbers: `docs/reference/benchmarks.md` ("experiment batch 1"); batches 2 / 2b / 2c:
the same file ("experiment batch 2", "batches 2b + 2c"); harness: `docs/reference/lab.md` ("Experiment batches").

## Status of every candidate (updated 2026-10-21)

Not a commercial project (Xander, 2026-10-22): weight and code licences are no constraint; don't flag them.

IDs are the walkthrough's (`index.html`): S = speed, L = licence (retired), Q = look, N = new capability, B = big swing.

| ID | Candidate | Status | Evidence / why |
|---|---|---|---|
| S1 | CFG schedule → NAG | **superseded by NAG** (spec 2.0.0: arg `nag_scale` 5 on every step of both passes, cfg args removed); before that cfg 1.6 on the first 70 % of first-pass steps (spec 1.4.0) | batch 1's cfg 1.0 throughout cost the HD look (bisect 2026-10-22: rated 2 vs 4); benchmarks.md "bisect". Follow-up **NAG** (cfg's push inside the cross-attentions at cfg-1 cost, exp knob `nag`, branch `exp/nag-guidance`): stamp `20261022-nag-guidance`: NAG rated 3/5 against cfg's 4 / 2 on the two HD cases with the 70 % schedule; NAG on every step of both passes "looks great" (Xander) → adopted; sampling 32 → 22 s on HD. Open: vs cfg 1.5 everywhere, τ / α untuned ([native.md](../reference/native.md) "Guidance: NAG") |
| S2 | Views-only context | **rejected** | HD window-seam jitter: first-pass jerk 0.15 → 0.49; invisible on short clips |
| S3 | ESRGAN fp16 batched | **adopted** | identical look; ESRGAN 37 → 11 s with Nomos |
| S4 | Latent pass resolution × steps (+ first-pass steps) | **adopted** (batches 2b + 2c, spec 1.2.0): latent 1024 · 6, `n_steps` 10 | first-pass steps were the lever (~10 effective); 1024 beat 1280; latent denoise 0.3–0.55 rendered in 2c, skipped unrated (stays 0.38) |
| S5 | One IP-Adapter slot per style | **adopted** (already default, `2847c01`) | pixel-identical |
| S6 | ControlNet end 0.6 | **adopted** | "lock in CN end = 0.6"; shape still holds |
| S8 | Resolution buckets: does SD1.5 + AnimateDiff prefer some first-pass sizes (then render the target in the nearest good bucket and stretch to it)? | **rejected: no buckets** (Xander 2026-10-22, `experiments/plan_res.py`, stamp `20261022-res`) | aspect ratio 1:1 … 3:1 and 9:16 at 0.33 MP "all looks similar"; 64-px grid no gain; square "subtle". Pixel count is a **content-density dial, not a quality dial** (more pixels = more leaves / faces in the scene); preference flips per case (hd_regions best at 512×288 4/5, worst 1280×720 1/5; hd_scribble 2/5 → 4/5 from 1024×576 up). So render the target aspect directly and pick the pixel count for the content scale wanted. One seed per size. First-pass diffusion time depends on pixels only (≈ 12 s at 0.33 MP, any shape); render 32 s at 0.15 MP → 118 s at 0.92 MP. Follow-up built: output-size mode (`output_width` / `output_height` + `density`, spec 1.3.0; [pipeline.md](../reference/pipeline.md)) |
| PI-Q2 | Window blending (`docs/research/pipeline-ideas.html` Q2): weight each context window's prediction by how central a frame is, instead of a flat average | **adopted: gauss-sigma** (`pipeline.FUSE`, on main 2026-10-22; exp `fuse`, `experiments/plan_fuse.py`, stamp `20261022-window-blending`) | first-pass jerk on the 15 s case 0.159 flat → 0.067 overlap-linear / 0.079 pyramid / 0.079 gauss-sigma; 7 s cases −5 to −20 %; motion amount and speed unchanged; ratings (3 cases, sum of 1–5) flat 6, pyramid 8, overlap-linear 8, gauss-sigma 9 (never below 3) ("tiny differences, close to random"); [benchmarks.md](../reference/benchmarks.md) "window blending" |
| S7 | torch.compile + CUDA graphs | deferred | graphs specialise per resolution / frame count; production args vary |
| L2 | Yogi negative embedding | **dropped: plain text negative** | looked identical to FastNegativeV2 and Yogi |
| Q1 | Darkness LoRAs | **proposed: batch 3 group D** (deferred) | not rendered; cfg 1.0 lifted the black floor (HD < 16 luma 25 → 13 %, benchmarks.md batch 1); fixed by pipeline step 11b auto levels (2026-10-21, `auto_levels`, haze 11.3 → 4.6) — LoRAs only for a low-key composition |
| PI-Q1 | Loop noise: diffusion noise correlated in time, periodic over the loop (pipeline-ideas Q1) | **adopted as an aesthetic dial** (arg `loop_noise`, spec 1.6.0, default 0; branch `exp/loop-noise`, Xander 2026-10-22; [pipeline.md](../reference/pipeline.md) "Loop noise") | start noise only: "more static video … the shape control peers through more easily … another aesthetic dial", 0.5 rated like today, 0.75 1/5; every-step mixing rejected (1–2/5, breaks from ρ 0.25). Jerk rises with ρ (denser texture). Side finding: without a diffusion mask the start noise and step 0's UNet call are thrown away ([native.md](../reference/native.md) Traps) |
| Q2 | Dark Sushi "Darker" | **proposed: batch 3 group D** (deferred) | not rendered |
| Q3 | ControlNet++ | **dropped** (batch 2c's renders never rated; Xander skipped them 2026-10-22) | batch 2: ControlNet++ canny 3/5 vs v1.1 1/5; v1.1 seg 3, ControlNet++ seg 2; "need higher-quality renders" |
| Q4 | QR Code Monster v2 | **proposed: batch 3 group C** (deferred) | not rendered |
| Q5 | IP-Adapter variants | **dropped** as a default (style transfer / InstantStyle 1/5; kmeanv, ClipVision Enhancer, noise negative 3–4/5, no adopt); the weight types are an agent arg since spec 2.0.0 (`ip_adapter_weight_type`, default linear) | look worse or no better |
| Q6 | TCD sampler | **dropped** | γ < 1 gives colour artefacts; γ 1 = lcm |
| Q7 | RIFE 4.26 | **not adopted** | no visible difference; needs two loading workarounds |
| Q8 | vae-ft-mse | **dropped** (batch 2); Detail Slider LoRA deferred | near identical at HD; control "a tiny tiny bit better" |
| Q9 | Reference ControlNet | **dropped** | slow; also needed a vendored ceil fix (`vendor/VENDOR.md`) |
| N1–N5 | Reactive schedules, per-region motion, projector render passes, SAM 3 regions, motion LoRAs | N2 + a periodic (beat-synced) N1 **proposed: batch 3 group M** (deferred); N3–N5 open, unreviewed | new WZRD capabilities (01, 04, 07); `ADE_MultivalDynamic` in `tflab/pipeline.py` already takes a mask |
| B1 | Distil our own few-step student | open, unreviewed ($60–100, ask) | needs the native port (`docs/TODO/comfyui-exit.md`) |
| B2 | AnimateDiff-Lightning | **dropped as wired** | "bad; needs different wiring" — retry only with its own recipe (07) |
| B3 | Reward model of Xander's taste | open, unreviewed | blocked on ratings (`library.db`: 9 texture_flow renders, 0 rated) |
| B4 | Tiny upscaler | **off-the-shelf part adopted: 2x-NomosUni compact** | "looks better and is faster"; training our own net still open |
| B5 | StreamDiffusion live mode | open, unreviewed | |
| B6 | Wan VACE look test | open, unreviewed (≈ $3) | |
| B7 | ipiv Morph v3 recipe | open, unreviewed | |
| B8 | FlashVSR+ one-step video SR | open: harness built (`experiments/flashvsr.py`, own image), blocked on RTX PRO 6000 (`docs/reference/benchmarks.md`), never rendered | |
| PI-E5 | Style fields (pipeline-ideas E5, [style-fields.md](../TODO/style-fields.md)): soft borders, blending in IP-Adapter conditioning space at borders, style crossfades A → B → A over the loop | **adopted, spec 2.1.0** (deployed; then spec 2.3.0, deployed: `mapping_mode: flow_noise` (3/5, an option), `style_paths`, `style_hold` 0.5 (3 vs 2), batch `20261022-fields`; edge_grow 1–2/5 lab only; CLIP-space blend undecided): args `style_softness` 0.2 (rated at 0.3; Xander lowered the default to 0.2, unrendered) + `style_blend` tokens by default, `mapping_mode: crossfade`; lerp / slerp crossfade blends lab-only (looked identical to attention). Xander: soft borders "def working … make it default", tokens 0.3 "more like a faded transition". (exp `style_softness` / `style_blend` / `style_paths` + `style_path_blend`; batch `experiments/plan_style.py`, stamp `20261022-style-fields`, 14 renders, ≈ $0.30; the 2 `release` renders: spec defaults = tok03 pixel-identical) | knobs unset = pixel-identical to 03a32e9 (q1 + q2 first passes). q2 first-pass SSIM vs today: softness 0 → 0.76, 0.3 → 0.67; tokens blend at today's width 0.92, at 0.3 0.68 (vs attention at 0.3: the pair to compare); q1 tokens @ 0.25 0.82. Tokens is not slower (q2 `sample` 8.4 vs 9.0 s: one SDPA instead of one attention per style). Crossfade (crowd ↔ lava, 6 s): attention / lerp / slerp look close in stills; the look lags the weights (the 50/50 frame reads mostly as the style it came from) |
| S9 | Window tiling (pipeline-ideas S2): even context windows (exp `windows`) + ControlNet once per frame (`cn_once`) | **both adopted** (`pipeline.WINDOWS`, `cn_once`; on main 2026-10-22): ControlNet once per frame (pixel-identical, "a keeper") and even spacing at today's count (A1, rated 3 = today, "more spread out and even"); fewer windows (A2) rejected 2/5; overlap 8 / 10 rendered, kept at 5; 24 / 32-frame windows terrible | A2 −7 to −12 % render; overlap 8 / 10 cost +25–30 % / +62–70 % diffusion time (benchmarks.md "window tiling") |

**Production after batch 1** (`tflab/pipeline.py`; graph's original values in `pipeline.REFERENCE_EXP`): HD case
157 → 99 s, look changed on purpose. In production since 2026-10-22.

Research only: no code changed, no GPU spent. Eight agents each scanned one part of the pipeline; their
reports are the numbered files here. `index.html` is the user-facing walkthrough (with a feedback export; pre-batch-1 recommendations, the status table above wins) —
keep it in sync if you change a recommendation. `_brief.md` is the shared brief the agents worked from.

| File | Scope |
|---|---|
| [01-motion-modules.md](01-motion-modules.md) | AnimateLCM alternatives, context windows, motion LoRAs, loop methods |
| [02-samplers-speed.md](02-samplers-speed.md) | samplers/schedulers, few-step distillation, CFG tricks, inference speedups |
| [03-style-conditioning.md](03-style-conditioning.md) | IP-Adapter variants, weight types/layer targeting, multi-slot cost |
| [04-structure-control.md](04-structure-control.md) | ControlNets, preprocessors (depth/normal/SAM), projection-mapping control |
| [05-base-models-loras.md](05-base-models-loras.md) | SD1.5 checkpoints, darkness/detail LoRAs, embeddings, VAEs |
| [06-upscale-interpolation.md](06-upscale-interpolation.md) | latent pass, ESRGAN alternatives, video SR, RIFE versions |
| [07-community-and-paradigms.md](07-community-and-paradigms.md) | VJ community workflows, realtime, modern video models |
| [08-finetuning-eval.md](08-finetuning-eval.md) | distillation / preference finetuning methods, reward model, eval metrics, compute |

## The cross-cutting conclusions

1. **The SD1.5 ecosystem froze in 2024.** No newer general SD1.5 motion module (last: AnimateDiff-Lightning,
   2024-03), no better SD1.5 image adapter than `ip-adapter-plus_sd15`, no 2025–26 SD1.5 checkpoint worth testing
   for abstract textures. ipiv's Morph workflow (TextureFlow's ancestor) stopped at v3 in 2024; the community moved
   to reactivity and realtime. So the core parts stay; the wins are elsewhere.
2. **Biggest cheap wins are unused knobs in code we already vendor** (batch 1 measured them; status table above) (AnimateDiff-Evolved, Advanced-ControlNet,
   IPAdapter_plus) plus running models properly. Estimated (unmeasured) HD case today ≈ 165 s
   (sample 39, upscale pass 63, ESRGAN 36, RIFE 7, encode 8, rest 12; `docs/reference/benchmarks.md`, RTX PRO 6000;
   older notes say 209 s — that was before the RIFE bump). Stack of quick wins → ≈ 85–110 s:
   - CFG schedule (1.5 early → 1.0 late; 1.0 in the upscale pass): ComfyUI/ADE skip the uncond batch at exactly 1.0. 02, 06.
   - ADE "Views Only" context: windows only inside the motion module; UNet/CN/IPA run once per frame (−20–35 % sampling, est.). 01.
   - ESRGAN fp16, whole-frame, batched via spandrel (36 → 10–17 s, same weights). 06.
   - Latent pass at 960–1024 instead of 1280 (×2 ESRGAN overshoots to 2560 then shrinks; 44 % of pixels wasted). 06.
   - Skip empty IP-Adapter slots (always 6 today; pixel-identical expected). 03.
   - ControlNet `end_percent` ≈ 0.6 (ComfyUI skips CN outside its range). 04.
3. **Look upgrades that keep SD1.5:** darkness LoRAs (additive projection: grey = light veil), Dark Sushi "Darker", ControlNet++ (not canny), QR Code Monster v2 as a new choice, IP-Adapter
   layer targeting + ClipVision Enhancer, TCD sampler (γ=1 reproduces `lcm`), RIFE 4.26, explicit VAE per checkpoint.
4. **New capabilities for WZRD:** feature-reactive schedules (audio/MIDI/flow → IPA weight, mask dilation, motion
   scale, CN strength; must repeat exactly over the loop), per-region motion scale (ADE accepts masks), projector-
   camera render passes (depth/normal/flat-ID → normalbae CN + map-shape-to-regions), SAM 3 text-prompted regions,
   abstract motion LoRAs + MotionDirector on Xander's loops.
5. **Big swings:** progressive adversarial distillation with today's pipeline as teacher (MCM codebase,
   Apache-2.0; ≈ 20–30 GPU-h ≈ $60–100, needs Xander's go); AnimateDiff-Lightning (fast, high look risk);
   a tiny 2× SR net trained on our own (first pass → final) pairs to replace latent pass + ESRGAN; personal reward
   model (blocker: `library.db` has 9 texture_flow renders, none rated); StreamDiffusion (Daydream fork) as a live
   sibling mode; Wan VACE + loop args as a ≈ $3 look test; FlashVSR+ one-step video SR.
6. **No mainstream trainer does AnimateDiff motion-module training in 2026** → training lives in the native port
   (diffusers + peft), which is one more reason to do N2 (`docs/TODO/comfyui-exit.md`) first.

## What's open, roughly in order (each ≤ $5 unless marked)

Ranked proposal (2026-10-21, next-steps scout): [../TODO/experiment-batch-3.md](../TODO/experiment-batch-3.md); Xander's
review surface: `index.html` (rebuilt 2026-10-21: only open candidates, settled ones in its table).

1. Batch 3, **deferred by Xander 2026-10-21** (≈ $1.5–2): D darkness (Q1, Q2, early-step cfg), C QR Code Monster (Q4),
   M per-region motion + periodic ControlNet strength (N2, N1).
2. Track decisions: the ComfyUI exit port ([../TODO/comfyui-exit.md](../TODO/comfyui-exit.md); unblocks S7, B1, N5
   training, joint finetuning) and a rating page for B3 (`library.db`: 9 texture_flow renders, 0 rated).
3. Taste calls, later: B7 ipiv Morph v3 recipe, B2 Lightning with its proper recipe, B6 Wan VACE spike (≈ $3).
4. Need inputs from WZRD first: N3 projector render passes (a 3D model), N4 SAM 3 regions (facade photos).
5. ($60–100, ask) B1 distillation pilot, after the native port.

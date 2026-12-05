# 01: Motion modules and temporal machinery for SD1.5 (research, 2026-10-21)

**The question:** what could replace or improve TextureFlow's motion stack. Today that stack is the
`AnimateLCM_sd15_t2v.ckpt` motion module plus its LCM LoRA, sampled at 8 steps with CFG 1.5, through
AnimateDiff-Evolved (ADE) looped uniform context windows (16 frames, overlap 5, closed loop, fuse `flat`),
motion scale ≈ 1.1, at 8 fps. All of it lives in `tflab/pipeline.py` step 9 ("AnimateDiff-LCM with looped
context windows"), plus the sampler settings in steps 11 and 12 (first pass, latent-upscale pass).

**Bottom line:**

1. Nobody has trained a new general SD1.5 motion module since AnimateDiff-Lightning (March 2024). Every
   candidate is a 2023–2024 artefact. The SD1.5 motion community went quiet around September 2024:
   Banodoco's Steerable Motion moved to Wan VACE, and the newest uploads in 2025–2026 are a handful of
   motion LoRAs. ADE upstream has had no new features since March 2025 (v1.6.0, 2026-07, only migrated the
   node API).
2. The real wins are inside the stack we already vendor, and none of them needs new weights.
   **Views-only context**, which windows only the motion module and runs everything else once per frame,
   should cut 20–35 % of UNet+ControlNet work (an estimate, not yet measured). **A CFG schedule** drops the
   uncond pass on later steps. **Masked/per-frame motion scale** gives each region of the surface its own
   amount of motion.
3. The biggest single speed lever is swapping the motion module for **AnimateDiff-Lightning** (4 steps,
   CFG 1): about 4× fewer UNet calls in the first pass. It is also the biggest risk to the look, so it
   needs a careful A/B.
4. **Motion LoRAs on AnimateLCM**, either downloaded or trained with MotionDirector on Xander's own loops,
   are the cheapest quality/look lever. They are also the natural first step of the "finetune the whole
   stack" roadmap.

## How the current loop costs scale (why context options matter)

`create_windows_uniform_looped` (vendored ADE `animatediff/context.py`) steps windows by
`context_length − overlap = 11` frames around the closed loop. Every window runs the **whole** UNet,
ControlNet and IP-Adapter, so the number of frames processed is:

| clip (8 fps) | windows | frames processed | overhead vs one pass per frame |
|---|---|---|---|
| 3 s = 24 frames | 3 | 48 | **2.00×** |
| 6 s = 48 | 5 | 80 | 1.67× |
| 9 s = 72 | 7 | 112 | 1.56× |
| 15 s = 120 | 11 | 176 | **1.47×** |

On top of that, CFG 1.5 doubles every call. This applies to both diffusion passes, so the 63 s
latent-upscale pass pays it too. ADE also shifts the windows by a different offset at every step
(`pad = round(num_frames * ordered_halving(step))`). That per-step rotation is the same idea Mobius
(SIGGRAPH 2025) published as "latent shift" for looping, so our looping trick is already state of the art
in kind.

## 1. Ranked shortlist

| # | Name | What it is (1 line) | Why it might help TextureFlow | SD1.5? | Speed/quality claim (source) | Maturity | License | Risk to the look | Effort | Links |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **ADE "Context Options◆Views Only" + "Looped Uniform View Options" (closed loop)** | Sliding windows applied only inside the motion module's temporal attention; the spatial UNet, ControlNet and IP-Adapter run once per frame on the full batch | Removes the 1.47–2× window overhead from everything except the motion module, in both passes. This is FreeNoise's "window-based attention fusion" | yes (same weights) | ADE README: "sliding context windows across whole unet (Context Options) and/or within motion module (View Options)". FreeNoise paper: +17 % time vs +255 % for prior long-video methods ([arXiv 2310.15169](https://arxiv.org/abs/2310.15169)). **Our estimate: −20 to −35 % sampling time** (unmeasured) | in the vendored ADE (`nodes_context.py` `ViewsOnlyContextOptions`, `LoopedUniformViewOptionsNode`); diffusers equivalent `enable_free_noise()` (no closed loop) | Apache-2.0 (ADE) | low–medium: fusion happens per temporal layer instead of per noise prediction, so pixels move; likely fewer window seams | S | [ADE](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved), [FreeNoise](https://github.com/AILab-CVC/FreeNoise) |
| 2 | **CFG schedule via ADE custom-CFG keyframes** | Keep CFG 1.5 for the first steps, drop to 1.0 for the rest; ADE skips the uncond call on steps where CFG = 1 | Cuts UNet calls by about 25–40 % depending on where the switch happens; can also make the upscale pass CFG-1 | yes | AnimateLCM author: "CFG=1 halves sampling cost", recommends 1–2 ([G-U-N/AnimateLCM](https://github.com/G-U-N/AnimateLCM)). Code check: `evolved_sampling_function` skips uncond when `cfg_multival == 1.0` (vendored `animatediff/sampling.py:627`) | vendored; graph already has `ADE_CustomCFGSimple` | — | medium: the negative prompt + `NEG_EMBED_STABLE_YOGI_V3` lose grip on late steps (people/text creeping back in?), and IP-Adapter style contrast drops | S | [ADE](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) |
| 3 | **AnimateDiff-Lightning (ByteDance) 4-step / 8-step motion module** | Motion module distilled (progressive adversarial) from AnimateDiff v2 across several SD1.5 checkpoints; the base UNet stays untouched, no LCM LoRA | First pass goes from 8 steps × 2 (CFG) = 16 UNet evals to 4 × 1 = **4 evals**; works with ControlNet, IP-Adapter and context windows; best with stylized checkpoints | yes | Paper Table 2: lower FVD than AnimateLCM on 14 of 16 base-model/step combos; says AnimateLCM "shows artifacts at 4 steps… over-exposes and differs from the base model's style even at 8 steps" ([arXiv 2403.12706](https://arxiv.org/html/2403.12706v1)) | 2024-03; 1,014 likes, ~30k downloads/month; ADE-native; diffusers `MotionAdapter` | CreativeML OpenRAIL-M (commercial OK with use restrictions) | **high**: different motion prior (v2), crisper base-model look, no LCM softness. The "over-exposed, off-tone" AnimateLCM look may be part of what Xander likes | S to try, M to tune | [HF](https://huggingface.co/ByteDance/AnimateDiff-Lightning) |
| 4 | **Motion LoRAs on AnimateLCM: existing abstract ones + our own via MotionDirector** | Low-rank adapters on the motion module only; trained on one or a few clips (MotionDirector), loaded with ADE "Load AnimateDiff LoRA" | Gives each loop a motion character (swirl, liquid, kaleidoscope, tunnel, shatter) at zero runtime cost, and trains on Xander's own favourite loops / top-rated renders. The cheapest first "finetune the stack" step | yes | Community proof that LCM-trained motion LoRAs work: 9 "LCM-t2v lora" abstract motions by UnstableCreature, SPIRAL, SHATTER ("trained on LCM"), abstract_liquid (2025-07, has an AnimateLCM version) | 2024–2025 Civitai; trainer [kijai/ComfyUI-ADMotionDirector](https://github.com/kijai/ComfyUI-ADMotionDirector) (last push 2024-11, 187★); diffusers supports motion LoRAs | per file: abstract_liquid, SPIRAL, SHATTER allow selling outputs; **UnstableCreature's set does not** (Civitai "RentCivit" only); our own = ours | low (strength 0.5–0.8) to high (overfit LoRAs reproduce their training clip) | S (download) / M (train) | see §2.4 |
| 5 | **Masked and per-frame motion scale (ADE multival)** | `scale_multival` / `effect_multival` accept a float, a per-frame list, or a (per-frame) mask (`ADE_MultivalScaledMask`) | Per-region motion amount: reuse the animated style masks or the diffusion mask so, say, a building's frame stays calm while panels churn. A periodic per-frame list ("breathing") stays loop-safe | yes | ADE README: "Scale and Effect multival inputs (floats, lists of floats, masks)" | vendored, unused (we pass one float) | — | low (opt-in) | S | [ADE](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) |
| 6 | Context-window micro-tuning: `fuse_method` (`flat` → `pyramid` / `overlap-linear`), overlap 5 → 4 (**fuse settled 2026-10-22: gauss-sigma adopted**, [00-overview](00-overview.md) PI-Q2) | Weights each window's prediction when blending overlaps; fewer overlapping frames = fewer windows | Possibly fewer temporal seams/flicker; overlap 4 = 10 windows instead of 11 at 15 s (−9 %) | yes | `overlap-linear` added 2025-03-09 (ADE commit "Added overlap-linear fuse method"); `pyramid` is ADE's default | vendored | — | low | S | [ADE commits](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved/commits/main) |
| 7 | ADE multi-GPU context splitting | Splits context windows across several GPUs in one container | Wall-clock for long HD renders (same GPU-seconds) | yes | ADE commits 2025-01-29 "Implement multigpu acceleration via context splitting" | vendored (needs ComfyUI MultiGPU nodes) | — | none | M | [ADE](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) |
| 8 | SparseCtrl scribble / RGB (AnimateDiff v3) | Extra encoder conditioning only a few keyframes (sketch/RGB) | Could pin the shape input at a few frames and let the rest morph freely, a "looser" alternative to per-frame ControlNet | trained for v3 MM | Paper: keyframe-sparse control ([arXiv 2311.16933](https://arxiv.org/abs/2311.16933)) | 2023-12; Advanced-ControlNet node; diffusers `AnimateDiffSparseControlNetPipeline` | Apache-2.0 (weights in guoyww repo) | medium–high: trained against v3, untested with AnimateLCM; adds a ~2 GB encoder pass | M | [HF scribble](https://huggingface.co/guoyww/animatediff-sparsectrl-scribble) |
| 9 | Warped-noise motion LoRA for AnimateDiff v3 (Go-with-the-Flow) | v3 motion LoRA trained so optical-flow-warped noise from a source video steers motion | When the shape input is a motion clip, its motion could drive the texture's motion directly | v3 only | Go-with-the-Flow: CVPR 2025 oral, same inference cost ([arXiv 2501.08331](https://arxiv.org/abs/2501.08331)) | LoRA 2025-01, 15 likes, no samples; needs kijai's ComfyUI-VideoNoiseWarp | Apache-2.0 | high (v3 MM, not AnimateLCM) | M | [HF](https://huggingface.co/spacepxl/animatediffv3_warpednoise_motionlora) |

## 2. The top candidates in detail

### 2.1 Views-only looped context (shortlist #1)

**What it is.** ADE has two windowing layers. *Context Options* window the whole UNet call: what we use
now. *View Options* window only the temporal attention inside the motion module. "Context Options◆Views
Only [VRAM⇈]" (`ViewsOnlyContextOptions`, schedule `view_as_context`) puts the full batch through the
UNet once and lets only the motion module slide windows (`LoopedUniformViewOptionsNode` has
`closed_loop`, `view_overlap`, `fuse_method`). The windowed temporal attention with fused outputs is
FreeNoise's "window-based attention fusion"
([arXiv 2310.15169](https://arxiv.org/abs/2310.15169), ICLR 2024).

**Expected win.** Resnets, spatial attention, cross-attention, IP-Adapter and ControlNet are per-frame
operations. Today they run 176 times for 120 frames; with views they run 120 times. Only the motion
module still pays the overlap. If the motion module is about 30 % of UNet FLOPs and ControlNet about 40 %
of a UNet, sampling should drop **≈ 22 % at 15 s and ≈ 35 % at 3 s**, on both the first pass and the
upscale pass. These are back-of-envelope numbers to measure, not results.

**Where it slots.** Step 9: swap `ADE_LoopedUniformContextOptions(16, 1, 5, closed_loop=True, "flat")`
for `ADE_ViewsOnlyContextOptions(view_opts_req=ADE_LoopedUniformViewOptions(16, 1, 5, closed_loop=True,
fuse_method=…))`.

**Caveats.**
- VRAM: the full batch goes through at once. At 768×448 × 120 frames × 2 (CFG) that should fit in 96 GB.
  The 1280 px upscale pass (≈ 14 k tokens/frame) may not. Fallback: an outer Context Options window of
  48–64 frames (looped) with inner 16-frame views. ADE supports `view_options` on any context node.
- Pixels change, so this is an experiment (`ab`), not a parity refactor.
- Do **not** combine with `noise_type="FreeNoise"` blindly. ADE's `_convert_to_freenoise` copies shuffled
  noise *forward* (`range(0, video_length − context_length, delta)`) and is not circular, so the wrap
  frame gets no matched noise. It repeats content by design, which might even suit VJ loops, but it is
  a separate A/B.
- For the native port: diffusers' `enable_free_noise(context_length, context_stride,
  weighting_scheme="pyramid"|"flat"|"delayed_reverse_sawtooth", noise_type=…)` implements the same views
  idea but has **no closed-loop option** ([diffusers free_noise_utils.py](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/free_noise_utils.py)).
  Port ADE's 20-line `create_windows_uniform_looped` with it.

**A/B.** `uv run modal run --env wzrd lab.py::ab --label views-only` (quick 3-render suite: this touches
sampling). Report `stage_s["sample"]` and `stage_s["upscale_pass"]`, and look at the loop seam frame and
the window boundaries in the sheet.

### 2.2 CFG schedule (shortlist #2)

**What.** ADE's `ADE_CustomCFGKeyframe` chain feeds `custom_cfg` in sample settings, for example 1.5 for
`start_percent 0` and 1.0 from `start_percent 0.5`. On every step whose CFG is exactly 1.0, ADE skips the
uncond prediction (checked in vendored `sampling.py:621–627`). The custom-CFG multival also accepts a
mask: spatially varying CFG, such as strong guidance only inside the diffusion mask.

**Win.** At 8 steps with the switch at 50 %: 12 instead of 16 UNet calls (−25 %). Running the 4-step
upscale pass at CFG 1: −50 % there.

**Risk.** The negative prompt / textual-inversion embedding is the only thing keeping people and text
out, and it only acts through CFG. Sweep the switch point (0.25 / 0.5 / 0.75) and watch for figures and
washed-out IP-Adapter styles.

**Where.** Step 9 (`ADE_CustomCFGSimple` → keyframe chain); `KSampler cfg` stays 1.5 (ADE overrides).

**A/B.** `ab --label cfg-sched-50`.

### 2.3 AnimateDiff-Lightning (shortlist #3)

**What.** ByteDance's cross-model distilled motion module (1/2/4/8-step checkpoints). Only the motion
module was trained, initialised from AnimateDiff v2, against RealisticVision, epiCRealism, ToonYou,
IMP, Counterfeit and plain SD1.5; the base model stays frozen. So it needs **no LCM LoRA** and runs on
the raw checkpoint ([paper](https://arxiv.org/html/2403.12706v1),
[model card](https://huggingface.co/ByteDance/AnimateDiff-Lightning), license `creativeml-openrail-m`).

**Evidence.** The paper's FVD (vs 32-step AnimateDiff, no CFG for either) beats AnimateLCM in 14 of 16
cells. AnimateLCM wins only on the unseen DynaVision at 2 and 4 steps, which hints that generalisation to
unseen checkpoints like juggernaut_reborn is not guaranteed. The paper calls AnimateLCM blurry below 4
steps and "over-exposed, differs from the base model's style and tone even at 8 steps". That may be
exactly the "old weird" look Xander wants to keep. The card recommends stylized base models,
motion LoRAs at 0.7–0.8 for stronger motion, and "3 steps on the 2-step model".

**Where it slots.** Step 6: drop `LoraLoader(AnimateLCM_sd15_t2v_lora)`. Step 9: `MOTION_MODEL =
animatediff_lightning_4step_comfyui.safetensors`, beta schedule `sqrt_linear (AnimateDiff)`. Steps
11–12: sampler `euler`, scheduler `sgm_uniform`, CFG 1, steps 4. This is exactly the card's own ComfyUI
workflow (`KSampler … 4, 1, 'euler', 'sgm_uniform'`). Context windows, IP-Adapter, ControlNet and
DifferentialDiffusion stay unchanged.

**Win.** First pass 16 → 4 UNet evals (≈ 4× faster sampling). The upscale pass at 2 steps, CFG 1, also
gets ≈ 4× cheaper. Combined with views-only, the diffusion part of a 15 s HD render could drop from about
100 s to about 25–30 s (estimate).

**Caveats.**
- CFG 1 removes the negative prompt entirely (see 2.2).
- The distillation data is people/scenes, not abstract textures.
- Test the 8-step checkpoint too: it is closer to the teacher and still half the current calls at CFG 1.
- ADE Gen2 can stack several motion models. Mixing Lightning and AnimateLCM (e.g. 0.5/0.5) is an
  untested but cheap way to look for a middle ground.

**A/B.** Needs a new `MOTION_MODEL`/sampler branch in `pipeline.py` behind a lab flag; then
`ab --label lightning-4step` and `--label lightning-8step`. Judge on the sheet first, seconds second.
The weights must go into a `textureflow-lab-*` volume, never `textureflow-models`.

### 2.4 Motion LoRAs on AnimateLCM (shortlist #4)

**Existing abstract motion LoRAs that target AnimateLCM** (all verified to resolve; data from the
Civitai API, 2026-10-21):

| LoRA | Trained on | Motion | Outputs sellable? | Link |
|---|---|---|---|---|
| abstract_liquid (c0ok3d, 2025-07, v1.0 for v3 MM + v1.0_LCM for AnimateLCM) | AnimateLCM / v3 | liquid; "overfit, start at 0.5–0.6" | yes | [civitai 1665265](https://civitai.com/models/1665265) |
| TripMotion, Grid-based Geometric, Radial, Spider-web, Into the Abyss, Virus, CrashingClouds, FlowingTrails, UpUpUp (UnstableCreature, 2024-08, "LCM-t2v lora") | AnimateLCM | kaleidoscopic, mandala, tessellation, tunnel… | **no** (Civitai "RentCivit" only) | e.g. [706768](https://civitai.com/models/706768), [701109](https://civitai.com/models/701109) |
| SPIRAL (midjourney_man, 2024-07, "trained on LCM") / Tiled Spiral (2024-03) | AnimateLCM | water spiral / tornado | yes / sell only | [563799](https://civitai.com/models/563799), [328647](https://civitai.com/models/328647) |
| SHATTER (pxlpshr, 2024-02, "trained on LCM", 7.3k downloads) | AnimateLCM | shatter; 0.5 | yes | [312519](https://civitai.com/models/312519) |
| DC Kaleidoscope (DreamingComputers, 2025-02, "for VJ loops") | AnimateDiff (MM unstated) | kaleidoscope | yes | [1215528](https://civitai.com/models/1215528) |
| Cosmic Swirl, Tunnel Vision, Chromatic Flow, Phantom Flux… (UnstableCreature, 2024-09) | **v3** MM | swirls, vortices | no | [728161](https://civitai.com/models/728161) |

**Training our own.** MotionDirector ([arXiv 2310.08465](https://arxiv.org/abs/2310.08465)) trains
spatial + temporal LoRAs on one clip and keeps only the temporal (motion) LoRA. Kijai's ComfyUI nodes
([ComfyUI-ADMotionDirector](https://github.com/kijai/ComfyUI-ADMotionDirector), Apache-2.0, from
[ExponentialML/AnimateDiff-MotionDirector](https://github.com/ExponentialML/AnimateDiff-MotionDirector))
take any ADE motion model. The LCM-trained LoRAs above prove AnimateLCM works as the base. Reports:
16–32 frames per clip, a few hundred steps (DC Kaleidoscope: 200 steps). That is minutes on one GPU, far
under the $5 ask-first line.

Training data:
- Xander's own VJ loops.
- His 0–9 rated renders from WZRD's `library.db`: train on the 8–9s to amplify the motion he likes.

That makes this the first, cheapest experiment of the joint-finetuning roadmap
(`docs/TODO/research-roadmap.md`).

**Where.** Step 9: `ADE_AnimateDiffLoRALoader` → `motion_lora` input of `ADE_ApplyAnimateDiffModel`. A new
spec arg (`motion_style`?) is a minor `spec.yaml` bump (the breaking-change rule, load-bearing rule 8).
The LoRA can be merged into the motion module offline for zero runtime cost.

**Caveats.**
- Overfit LoRAs replay their training clip.
- Strength interacts with `motion_scale`.
- Check each license before shipping outputs.

### 2.5 Masked / per-frame motion scale (shortlist #5)

`ADE_ApplyAnimateDiffModel.scale_multival` (attention scale) and `effect_multival` (blend between the
image model and motion output) accept masks via `ADE_MultivalScaledMask(min, max, mask)`, and per-frame
float lists. For projection mapping:
- Pass a calm/still `min` on surface edges (from the k-means shape mask or the diffusion mask) and full
  motion inside panels.
- Or give each style region its own motion amount.

Keep any per-frame schedule periodic over the clip so the loop stays seamless. Zero compute cost.
`effect` is currently a fixed 1.1 (`MOTION_EFFECT`) and `scale` is the `motion_scale` arg.

**A/B.** One render (`ab --only q2`, the case with colour-region masks), with a scaled mask built from
`style_masks`.

## 3. Checked and rejected (or parked)

| Candidate | Why not (now) |
|---|---|
| AnimateDiff **v3** MM + v3 adapter LoRA ([guoyww](https://huggingface.co/guoyww/animatediff/tree/main), 2023-12) | Needs ~20–25 non-LCM steps at real CFG: ≈ 5× slower. Tutorials say it "doesn't surpass v2 across all dimensions". Useful only as a quality teacher for distillation, not for production. |
| **v2** and its 2023 finetunes: TemporalDiff (256 px training, [HF](https://huggingface.co/CiaraRowles/TemporalDiff)), AD Stabilized mid/high ("VERY experimental", [HF](https://huggingface.co/manshoety/AD_Stabilized_Motion)), Improved 3D / Improved Humans (Civitai, pickle-only), ZlikwidDiff | All 2023, all full-step, superseded by AnimateLCM/Lightning; pickle files are a security risk. |
| v3_mm_m1 (Civitai 322884) | Literally v3 weights minus 0.0001; a curiosity. |
| **LongAnimateDiff** (Lightricks, 16–64 frames, Apache-2.0, [HF](https://huggingface.co/Lightricks/LongAnimateDiff)) | 2023, full-step v2-style; bigger windows aren't worth losing few-step sampling. Views-only gives the same "whole clip at once" benefit for the spatial layers. |
| **Motion Consistency Model** (NeurIPS 2024, [yhZhai/mcm](https://github.com/yhZhai/mcm), 71★) | Research LoRA for ModelScope/AnimateDiff, 4 steps, no ComfyUI, unclear checkpoint/base; Lightning covers the same niche with real adoption. |
| **PCM** (Phased Consistency Model) | Released only image LoRAs (SD1.5/SDXL/SD3); no video weights ([repo](https://github.com/G-U-N/Phased-Consistency-Model)). Image few-step LoRAs (PCM/Hyper-SD/TCD) belong to the sampler/distillation research, possibly paired with Lightning. |
| Hyper-SD "video" | No video/motion release exists; only image LoRAs. |
| AnimateLCM-I2V / AnimateLCM-SVD-xt ([G-U-N/AnimateLCM](https://github.com/G-U-N/AnimateLCM)) | I2V: author says "less stable than hoped". SVD-xt is a different model (no SD1.5 IP-Adapter regions, no loops). |
| PIA (open-mmlab, Apache-2.0, last push 2024-08) | Animates one still image; we morph between up to 6 styles. ADE supports it, but it fights the region-style design. |
| AnimateAnything (2023) | Not an SD1.5 plug-in motion module; abandoned. |
| CameraCtrl / MotionCtrl (ADE-supported) | Camera trajectories for realistic scenes; abstract surface-hugging textures shouldn't move the camera. |
| **FreeInit** (ADE iteration options; diffusers `enable_free_init`) | Re-noise-and-resample iterations: 2–5× cost for smoother low frequencies; wrong direction. |
| **FreqPrior** (ICLR 2025, [fudan-zvg/FreqPrior](https://github.com/fudan-zvg/FreqPrior), 14★) | Built on FreeInit-style iterations (`--num_iters 3`); AnimateDiff example only; same cost problem. |
| **FreeLong / FreeLong++** ([2407.19918](https://arxiv.org/abs/2407.19918), [2507.00162](https://arxiv.org/abs/2507.00162)) | Fixes models that degrade when run beyond their native length in one window (LaVie, VideoCrafter, Wan, LTX). Our windows never exceed 16 frames; not our failure mode. |
| FIFO-Diffusion ([2405.11473](https://arxiv.org/abs/2405.11473)) | Diagonal denoising queue for infinite non-looping streams; many more model calls; no loop closure. |
| **Mobius** (SIGGRAPH 2025, [YisuiTT/Mobius](https://github.com/YisuiTT/Mobius), 184★) | Latent-shift looping for CogVideoX / VideoCrafter2. ADE's closed-loop windows with per-step rotation already do the equivalent for AnimateDiff. |
| Loopy ([2608.23090](https://arxiv.org/abs/2608.23090), 2026-08) | Shifts DiT positional embeddings into a circle. AnimateDiff's per-window sinusoidal PE has nothing equivalent to anchor; DiT-only. Relevant only if TextureFlow ever moves to a DiT video model. |
| LoopAnimate ([2404.09172](https://arxiv.org/abs/2404.09172)) / DreamLoop ([2601.02646](https://arxiv.org/abs/2601.02646)) | Image-to-loop for salient objects / cinemagraphs; no SD1.5 code found (LoopAnimate) or a large modern video model (DreamLoop). |
| MotionClone (ICLR 2025, [LPengYang/MotionClone](https://github.com/LPengYang/MotionClone), 526★, last push 2025-06) | Training-free motion transfer from a reference clip, but built on v3 MM + SparseCtrl with guidance over many steps; too slow and not AnimateLCM. Parked for "motion-clip input" ideas next to warped noise. |
| VideoGuide ([2410.04364](https://arxiv.org/abs/2410.04364)), IV-Mixed Sampler ([2410.04171](https://arxiv.org/abs/2410.04171)) | Training-free quality boosts that add model calls (teacher guidance / interleaved image-model steps); against the speed goal. |
| BroadWay ([2410.06241](https://arxiv.org/abs/2410.06241)) | Training-free temporal-attention tweak at zero extra cost (temporal self-guidance + Fourier motion boost). Couldn't find official code (guessed repo 404s), and no AnimateDiff numbers confirmed. **Parked**: worth a re-check, since it is zero-cost and touches the same temporal attention views-only does. |
| ADE ContextRef / NaiveReuse | Experimental cross-window consistency (reference-only attention to chosen frames / reusing early-step predictions). Would *reduce* morphing; parked. |
| DMD for AnimateDiff ([2412.05899](https://arxiv.org/abs/2412.05899)), V.I.P./ReDPO ([2508.03254](https://arxiv.org/abs/2508.03254), prunes AnimateDiff 67.5 % with DPO+SFT distillation), HARIVO, the SD temporal-attention paper [2603.17398](https://arxiv.org/abs/2603.17398) (2026, 25.8M params) | No usable released weights found. V.I.P./ReDPO is a good recipe reference for the roadmap's "distil with preference data" plan. |
| AnimateDiff-SDXL / HotshotXL | Not SD1.5; a different look. |
| "AnimateDiff style" LoRAs for modern video models: [Muapi/ltx-2-animatediff-lora](https://huggingface.co/Muapi/ltx-2-animatediff-lora), [Nebsh/LTX2_Animatediff_style](https://huggingface.co/Nebsh/LTX2_Animatediff_style), [Charlietooth MiniMax H3](https://huggingface.co/Charlietooth/Animatediff_style_Minimax_H3) ("continuous surreal transformations"), Wan 2.2 repos (2025–2026) | Interesting signal: people now try to *recreate* the AnimateDiff morph look on LTX-2/Wan. No model cards, licenses or samples; belongs to the "bigger swing" research. |

## 4. Verification notes

- Verified to resolve (WebFetch or HTTP 200, 2026-10-21): ADE GitHub (repo pushed 2026-07-28, 3.56k★,
  pinned `90fb1331201a` = 2025-08-06; only the 1.6.0 V3-node-API migration and a dtype fix are newer),
  AnimateDiff-Lightning HF, AnimateLCM HF + GitHub (MIT, last push 2024-10), guoyww/animatediff HF file
  list, ADMotionDirector, AnimateDiff-MotionDirector, every Civitai link in §2.4, spacepxl warped-noise
  LoRA, Go-with-the-Flow, FreeNoise (Apache-2.0, last push 2025-08), MotionClone, Mobius, all arXiv IDs
  above.
- Not verified: BroadWay code; DC Kaleidoscope's base motion module; whether SparseCtrl encoders behave
  with the AnimateLCM MM; actual FLOP share of the motion module/ControlNet (the views-only estimate
  needs a `stage_s` measurement).
- The ADE code facts (window maths, FreeNoise's non-circular shuffle, CFG-1 uncond skip, multival masks,
  view options) were read from the vendored copy in `vendor/ComfyUI/custom_nodes/ComfyUI-AnimateDiff-Evolved/`.

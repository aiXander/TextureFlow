# 07: Community workflows and paradigm alternatives (research, 2026-10-21)

Scope: (a) what the VJ / projection-mapping / AI-animation community uses now for TextureFlow-like work,
and which of their tricks TextureFlow lacks; (b) bigger-swing paradigm alternatives (realtime SD,
modern video DiTs, looping methods, style-reference video, UV/projection-aware generation, teacher
distillation), judged against the **"old, weird SD1.5 aesthetic"** and licence.

Research limits: Reddit and Civitai block the fetcher (HTTP 400/403), so community evidence comes from
GitHub READMEs, CivArchive mirrors, RunComfy/comfy.org workflow mirrors, derivative.ca and blogs.
Treat "community sentiment" claims as thin. "Verified" = the link was fetched on 2026-10-21 and said
what is claimed.

## TL;DR

- **Nobody has replaced the AnimateDiff + IP-Adapter morph look for abstract VJ loops.** The lineage
  TextureFlow comes from (ipiv's Morph) stopped at v3 (2024). The active SD1.5 work is in *control
  signals* (audio/MIDI/feature reactivity) and *realtime* (StreamDiffusion in TouchDesigner). Offline
  creators moved to Wan 2.x for "clean" video, and the 2026 guides call AnimateDiff the niche tool for
  "short looping animations, experimental motion, and creators who enjoy the nostalgia of older AI
  styles" ([promptquorum 2026 guide](https://www.promptquorum.com/power-local-llm/animatediff-video-generation-guide),
  [RunDiffusion](https://learn.rundiffusion.com/animatediff)). That is TextureFlow's niche, so the
  priority is the drop-in SD1.5 tricks below, not a model swap.
- **Best cheap wins (keep the look):** (1) feature/audio-reactive schedules on the knobs TextureFlow
  already has, (2) per-region motion amount through AnimateDiff-Evolved's mask-valued `scale`/`effect`,
  (3) the ipiv-v3 recipe (AnimateDiff v3 motion module + Hyper-SD LoRA) as an A/B against AnimateLCM.
- **Best bigger swing:** a **realtime SD1.5 sibling mode** (Daydream's StreamDiffusion fork: SD1.5 +
  IP-Adapter + multi-ControlNet + TensorRT, Apache-2.0). It keeps the checkpoints and IP-Adapter look
  but not the AnimateDiff motion. For offline, **Wan 2.1/2.2 VACE + Mobius latent-shift looping**
  (Apache-2.0, in Kijai's wrapper) is the strongest whole-model alternative, but it loses the look and
  has no per-region IP-Adapter equivalent.
- **Teacher distillation:** a modern DiT is a poor teacher for *the look* but a plausible teacher for
  *temporal coherence*. The cheapest test is VideoGuide (training-free, CVPR 2025, AnimateDiff as
  student). It costs about 2.6× sampling time and **cuts "dynamic degree" from 26.7 to 16.8**, so it
  likely kills the morphing. Test it, don't expect to ship it.

## 1. Ranked shortlist

### 1a. Community techniques to port into the SD1.5 pipeline (keep the look)

| # | Name | What it is | Why it might help TextureFlow | SD1.5? | Speed/quality claim | Maturity | License | Risk to look | Effort | Links |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Feature-reactive schedules** (RyanOnTheInside "Flex" nodes; Yvann nodes) | Extract per-frame features (audio RMS/onsets/stems, MIDI, optical-flow motion, depth, brightness) and drive node parameters per frame | WZRD is a VJ system: modulate IP-Adapter weight per style region, mask dilation, ControlNet strength, AD motion `scale`, by audio or by the control video's own motion. TextureFlow has no time-varying knob except its animated masks | yes | qualitative: "almost all nodes … can react to audio, MIDI, motion, time, color, depth, brightness" | Ryan: 866★, V2 rewrite, MIT. Yvann: 714★, v2.0 2024-11 | **MIT** (Ryan, verified); **GPL-3.0** (Yvann) | none (adds control) | S–M (it's per-frame float lists; reimplement natively, don't vendor) | [Ryan repo](https://github.com/ryanontheinside/ComfyUI_RyanOnTheInside) · [Yvann repo](https://github.com/yvann-ba/ComfyUI_Yvann-Nodes) |
| 2 | **Per-region motion amount** (ADE `scale`/`effect` as masks) | AnimateDiff-Evolved accepts a float, a float list *or a mask* for motion scale and motion-model effect | Reuse the per-style region masks: calm regions vs churning regions, or the logo still while the background boils. A projection-mapping natural | yes (already vendored ADE) | none published; it's an existing ADE input | in ADE Gen2, 773 commits | GPL-3.0 (ADE, already vendored) | low (a new axis of control; default unchanged) | S | [ADE README](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) |
| 3 | **ipiv Morph v3 recipe**: AnimateDiff **v3** motion module + **Hyper-SD** SD1.5 LoRA + DPM samplers | The last version of TextureFlow's ancestor swapped AnimateLCM for Hyper-SD + AD v3 | ipiv reports it "seems to result in improved quality, overall color and animation coherence". A direct A/B of the few-step + motion pair | yes | author's claim only (CivArchive page) | v1 → v2 (4 refs) → **v3 (last)**; 2024; nothing newer | AD v3: Apache-2.0 (guoyww repo); Hyper-SD: **licence not stated on HF card (unverified)** | **medium**: different motion module = different motion character | S (weights swap + sampler, A/B) | [CivArchive ipiv Morph](https://civarchive.com/models/372584) · [Hyper-SD](https://huggingface.co/ByteDance/Hyper-SD) |
| 4 | **FreeNoise noise type** for context windows | ADE `SampleSettings.noise_type = FreeNoise`: reuses and shuffles noise across overlapping context windows | Fewer window seams and drift in the 16-frame / overlap-5 looped windows, especially on 15 s renders | yes | FreeNoise paper: longer coherent AnimateDiff videos, no training | in ADE | GPL-3.0 (ADE) | low–medium (changes noise, so pixels change; motion gets a bit more repetitive) | S | [ADE README](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) |
| 5 | **Unsampling** (Inner Reflections) | Invert the source video to its noise (reverse sampling), then sample from that noise instead of random noise | For video/GIF control inputs on the img2img (`denoise`) path: much steadier structure than random-noise img2img | yes | "takes nearly twice as long" (runs diffusion twice), no extra VRAM | 2024 guide, still copied | n/a (technique) | medium (more faithful to input = less dreamy) | M | [Civitai guide (blocked; mirror)](https://www.runcomfy.com/comfyui-workflows/consistent-style-transfer-with-unsampling-in-stable-diffusion) · [CivArchive vid2vid guide](https://civarchive.com/articles/6366) |
| 6 | **Depth-parallax pre-pass** (DepthFlow) | 2.5D parallax shader animates a still image from its depth map | A still surface photo becomes a slow orbit/dolly control video, so motion hugs the surface's own geometry | n/a (pre-processing) | "up to 8k50fps … RTX 3060-class" | 1.6k★ | **AGPL-3.0**: network-service copyleft, flag for a paid endpoint. Rewrite the shader (~100 lines) instead | low | S | [DepthFlow](https://github.com/BrokenSource/DepthFlow) |
| 7 | **SparseCtrl keyframes** (Banodoco Steerable Motion, AnimateDiff branch) | RGB SparseCtrl + IP-Adapter batches to "travel between images" on a timeline | Time-varying style (style A → B → C over the loop) instead of only spatial regions | yes | none | 973★, active 2026 (now also a Wan/VACE branch) | see repo LICENSE (not read) | medium | M | [Steerable Motion](https://github.com/banodoco/steerable-motion) |
| 8 | **Motion LoRAs / MotionDirector** | Train small LoRAs on the motion module from example clips | Bake Xander's favourite motion (from top-rated renders) into a LoRA, which is the first rung of the joint-finetune goal | yes | n/a | ADE loads them; MotionDirector repo trains them | Apache-2.0 (MotionDirector, unverified) | low if trained on his own renders | M | [ADE motion LoRA notes](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) |

### 1b. Paradigm alternatives (bigger swings)

| # | Name | What it is | Why it might help | SD1.5? | Speed/quality claim | Maturity | License | Risk to look | Effort | Links |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **StreamDiffusion, Daydream fork** | Realtime img2img/txt2img with SD1.5/SD-Turbo/SDXL, multi-ControlNet + IP-Adapter, TensorRT, StreamV2V cached attention, TemporalNet v2, latent-feedback processors, live param updates | A **live TextureFlow** for WZRD shows: same checkpoints and IP-Adapter, driven by the surface feed, audio, masks. This is what dotsimulate's StreamDiffusionTD (the TouchDesigner standard) runs on | **yes** | README, 4090: LCM-LoRA + SD1.5-family 4 steps ≈ **37–38 fps**; SD-Turbo 1 step ≈ 94–106 fps | active fork, 865 commits, 30★ (powers Daydream API and StreamDiffusionTD) | **Apache-2.0** (verified) | **medium–high**: per-frame look kept, AnimateDiff motion lost (flicker or feedback-trails instead of morphing); no seamless loop | M–L (new backend, Spout/NDI out) | [daydreamlive/StreamDiffusion](https://github.com/daydreamlive/StreamDiffusion) · [StreamDiffusionTD post](https://derivative.ca/community-post/latest-streamdiffusiontd-release-sdxl-and-ipadapters/73236) |
| 2 | **Wan 2.1/2.2 VACE + Mobius latent-shift loop** | All-in-one Wan control model (reference images, control video, masks, inpaint) + training-free looping via Kijai's `WanVideoLoopArgs` | Best open offline route to style-image + control + mask + loop on a modern model | no | Wan2.1 T2V-1.3B: 5 s 480p ≈ 4 min on a 4090 unoptimised (card). With a 4-step lightx2v distill, ~15–30 s per 81 frames on RTX PRO 6000 (**my estimate, unverified**) | Wan2.1 VACE (2025), Wan2.2-VACE-Fun-A14B; Kijai wrapper 6.7k★ | **Apache-2.0** (Wan, VACE, wrapper: verified) | **high**: clean, physically plausible motion; reference = "style + subject" not IP-Adapter style; no per-region refs | L | [Wan2.1-VACE-14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B) · [Wan2.2-VACE-Fun-A14B](https://huggingface.co/alibaba-pai/Wan2.2-VACE-Fun-A14B) · [WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper) · [WanVideoLoopArgs](https://www.runcomfy.com/comfyui-nodes/ComfyUI-WanVideoWrapper/wan-video-loop-args) |
| 3 | **Loopy** (ACM TOG, 2026-08) | LoRAs for Wan2.2-T2V-A14B that make DiT temporal position embeddings circular, for seamless loops; RGB and **RGBA**; supports style transfer | The newest loop method; claims to beat Mobius and LatentMix across 5 backbones | no | qualitative "significant" gains | 26★, code + LoRAs 2026-08-24; needs LightX2V 4-step LoRAs; 8-GPU example | **not stated** (flag) | high | M (if a Wan path exists) | [paper](https://arxiv.org/abs/2608.23090) · [repo](https://github.com/WeChatCV/Loopy) |
| 4 | **Realtime Wan family**: StreamDiffusionV2, Self-Forcing, Krea Realtime 14B, LongLive, run in **Daydream Scope** | Causal/autoregressive few-step Wan distills streaming video-to-video; Scope adds a node UI, Spout/Syphon/NDI, LoRAs, realtime VACE | Live *video-model* VJing (prompt and ref switching mid-stream) | no | SDv2: 64.5 fps (1.3B) / 58.3 fps (14B) on **4×H100**. Self-Forcing: 17 fps on 1 H100. LongLive: 20.7 fps on 1 H100. Krea 14B: 11 fps on 1 B200. Realtime VACE adds 20–30 % latency, and **reference fidelity is "severely degraded"** | SDv2 MLSys 2026 best paper, Blackwell support 2026-05; Scope 453★ alpha | SDv2 / Self-Forcing / Krea: **Apache-2.0**. LongLive weights: **CC-BY-NC-SA** (flag). Scope GitHub: **CC BY-NC-SA 4.0 alpha** (HF README says Apache; conflicting, flag) | **high** (Wan look; style refs weak in causal mode) | L | [StreamDiffusionV2](https://github.com/chenfengxu714/StreamDiffusionV2) · [Scope](https://github.com/daydreamlive/scope) · [realtime VACE paper](https://arxiv.org/abs/2602.14381) · [Krea](https://huggingface.co/krea/krea-realtime-video) · [Self-Forcing](https://github.com/guandeh17/Self-Forcing) |
| 5 | **VideoGuide** (training-free teacher guidance) | During early denoising steps, blend a "guide" video model's denoised prediction into AnimateDiff's | The cheapest way to test "modern model as temporal-coherence teacher" on the *current* stack | yes (student) | AnimateDiff + VideoCrafter2 guide: subject consistency 0.918 → 0.961, smoothness 0.955 → 0.977, but **dynamic degree 26.7 → 16.8**; time 11.4 s → 29.7 s | CVPR 2025; no code link found | paper only | **medium–high** (less motion = less morph) | M | [arXiv 2410.04364](https://arxiv.org/abs/2410.04364) |
| 6 | **Wan2.2-Fun-5B-Control** | Wan 2.2 TI2V-5B with Canny/Depth/Pose/MLSD/trajectory control, 121 frames at 24 fps | Smallest, cheapest Wan control model for a first look-test of the Wan path | no | none published | alibaba-pai, 2025 | **Apache-2.0** (verified) | high | S (one ComfyUI render) | [HF](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control) |
| 7 | **LTX-2.x + IC-LoRAs** | Lightricks 19–22B audio+video DiT; IC-LoRAs for depth/pose/Canny; distilled 8-step | Fast, has control, native audio | no | distilled 8 steps, CFG 1 (no H100 timing found) | LTX-2.3 2026-03-05 | **LTX-2 community licence**: free under $10M ARR | high (clean); **no image-style adapter**, style only via LoRA | L | [IC-LoRA docs](https://docs.ltx.video/open-source-model/usage-guides/ic-lo-ra) · [licence PDF](https://static.lightricks.com/legal/ltx-2-open-weights-license-0.X.pdf) |
| 8 | **SyncMVD** (UV texturing) | Training-free multi-view-synchronised SD1.5 + depth/normal ControlNet painting of a mesh's UV texture | Only if WZRD gets 3D meshes of surfaces: view-consistent textures in UV space. Same SD1.5 family, so the look is kept | **yes** | none | 183★ | **MIT** (verified) | low | L (static textures; animation would need AnimateDiff in UV space, which is unexplored) | [SyncMVD](https://github.com/LIU-Yuxin/SyncMVD) |

## 2. Per-candidate notes (top picks)

### A1. Feature-reactive schedules (audio, MIDI, the control video's own motion)

**What:** The two community packs turn signals into per-frame float lists. RyanOnTheInside (MIT, V2
rewrite) extracts amplitude envelope, RMS, spectral centroid, onsets, chroma, stem-separated
instruments, MIDI velocity/pitch/CC, optical-flow motion, depth and brightness, and "Flex" nodes
modulate IP-Adapters, masks, images and particles with them. It also interoperates with Depthflow for
parallax. Yvann (GPL-3.0) does audio stems → IP-Adapter image switching on peaks, plus prompt and
weight schedules. Its example uses SD1.5 + Hyper-SD 8-step. RunComfy hosts an "Audioreactive Mask
Dilation" AnimateDiff workflow that grows masks with the beat
([RunComfy](https://runcomfy.com/comfyui-workflows/comfyui-audioreactive-mask-dilation-stunning-video-animation)).

**Where it slots:** a new optional `audio` (or `reactivity`) input in `tflab/spec.yaml` (a minor
version bump). The schedule then multiplies existing per-frame-capable knobs:
- IP-Adapter `weight` per style: IPAdapterAdvanced accepts per-frame weights through Cubiq's weight
  schedule nodes, or apply a per-frame multiplier on the attention mask;
- mask animation speed/dilation (`tflab` mask generators already make per-frame masks);
- ADE `scale`/`effect` (float list);
- ControlNet strength (Advanced-ControlNet supports per-frame strength).

Also a no-audio variant: drive these knobs from the *control video's optical flow*, so the texture
churns where the input moves. That suits projection mapping onto moving performers.

**A/B:** add a case with a fixed audio clip. Since this changes output by design, run `ab --only q1`
with the schedule flat (must equal baseline, a parity sanity check) and then active. Judge on the sheet.

**Caveats:** keep the loop. An audio-driven schedule must be periodic over the loop length, or the
loop seam breaks. Either loop the audio segment or window-blend the schedule's end into its start.
Reimplement the extraction natively (librosa-level code), don't vendor GPL nodes.

### A2. Per-region motion via ADE mask-valued `scale` / `effect`

**What:** ADE's README says Scale (motion amount) and Effect (motion-model influence) "accept floats,
lists of floats, or masks". TextureFlow already builds per-style region masks.

**Where:** step "motion" in `tflab/pipeline.py` (the ADE apply node). Pass a mask (e.g. region 0 = 1.2,
region 3 = 0.6) instead of the scalar `motion_scale ≈ 1.1`. Expose it as an optional per-style
`motion` list in spec.yaml.

**A/B:** `ab --only q2` (q2 is the colour-region style-mask case). Scalar-equivalent mask first
(expect pixel parity), then varied.

**Caveat:** low `effect` regions drift toward per-frame SD (flicker). Keep the range roughly 0.7–1.3.

### A3. ipiv Morph v3 recipe (AnimateDiff v3 + Hyper-SD), the ancestor's last step

**Evidence:** CivArchive mirror of ipiv's workflow: v1 → v2 ("4 reference images") → v3 ("Hyper-SD + v3
mm": Hyper-SD so the AD v3 motion model works with DPM and other samplers; "seems to result in improved
quality, overall color and animation coherence"). No later version exists. TextureFlow (Eden 2024)
forked before or alongside v3 and chose AnimateLCM.

**Where:** the "few-step" and "motion" rows: replace `AnimateLCM_sd15_t2v.ckpt` + AnimateLCM LoRA +
`lcm` sampler with `v3_sd15_mm.ckpt` + `Hyper-SD15-8steps-CFG-lora` (CFG-preserving, 5–8 guidance
scales) or the 8-step non-CFG LoRA + DPM++/DDIM-trailing. The beta schedule changes (sqrt_linear for
AD v3). New weights go to a `textureflow-lab-*` volume.

**A/B:** quick 3-render `ab` (it touches sampling, so rule 9 calls for the quick suite), equal steps,
compare stage seconds and the sheet. Expect a different motion character. This is a look decision for
Xander, not a metric win. Likely overlaps with the motion-module / few-step research agent: dedupe there.

**Caveat:** Hyper-SD licence not shown on its HF card. Check before shipping.

### B1. Realtime SD1.5 sibling mode (Daydream StreamDiffusion fork)

**What the community runs live:** dotsimulate's StreamDiffusionTD (Patreon-distributed TouchDesigner
operator) is the de facto realtime AI tool in TouchDesigner. It runs StreamDiffusion locally or through
the Daydream API (Livepeer), with ControlNets, IP-Adapter ("guide a video's style with a reference
image") and SDXL. An LDI 2026 class advertises "up to 30 FPS"
([LDI 2026](https://www.ldishow.com/event/live-design-international-2026/session/full-day-placeholder-2)).
The open engine underneath is `daydreamlive/StreamDiffusion` (Apache-2.0, verified). Its additions:
multi-ControlNet + IP-Adapter attachable and TensorRT-accelerated, **StreamV2V cached attention** for
less flicker (StreamV2V = ICLR 2025 feature-bank method, ~20 fps A100,
[paper](https://arxiv.org/abs/2405.15757)), TemporalNet v2 configs, chainable latent/image
pre/post-processors (incl. `latent_feedback`, TRT RealESRGAN), live parameter updates, and
prompt/seed blending. Benchmarks (4090): LCM-LoRA + an SD1.5 model, 4 steps ≈ 37–38 fps img2img.

**Why for TextureFlow:** it reuses juggernaut_reborn, the IP-Adapter Plus encoder, the ControlNet v1.1
set and LCM, so the *per-frame* look is the same family. For WZRD this is a different product: a live
mode where the surface camera/feed, audio and masks steer the texture in the room. Offline TextureFlow
stays the "quality loop renderer".

**What it loses:** the AnimateDiff motion module. Morphing comes from noise/seed blending and feedback
instead, so expect flicker or feedback-smear. There is no seamless loop and no 15 s planned
composition. Per-region styles would need IP-Adapter attention masks, which the fork does not
advertise.

**A/B:** not an `ab` case. A lab spike would be a Modal (or the 3090 desktop, see `docs/TODO/local-gpu.md`)
script feeding a test_inputs control video frame by frame with juggernaut + IP-Adapter + one ControlNet,
measuring fps and recording 10 s for Xander to judge. Cost under $1.

**Caveats:** realtime needs a local GPU near the projector (Modal round-trip latency is too high).
TensorRT engines are per-GPU-arch.

### B2. Wan VACE + looping: the offline whole-model alternative

**What:** Wan2.1-VACE (1.3B 480p / 14B 480–720p; Apache-2.0) takes text + optional control video +
mask + reference images, for R2V, V2V and masked V2V. Wan2.2-VACE-Fun-A14B (alibaba-pai, Apache-2.0)
adds Canny/Depth/Pose/MLSD/trajectory with reference image, multi-res 512/768/1024, 81 frames at
16 fps. Kijai's ComfyUI-WanVideoWrapper (Apache-2.0, 6.7k★) carries VACE, sliding context windows
(tested to 1,025 frames with 81-frame windows / 16 overlap) and **`WanVideoLoopArgs`, the Mobius
latent shift** (`shift_skip`, start/end percent) for seamless loops. Mobius
([arXiv 2502.20307](https://arxiv.org/abs/2502.20307), MIT, CogVideoX-5B / VideoCrafter2 code) builds a
latent cycle and shifts the first-frame latent toward the end at each step. It is training-free and
works for loops longer than the context. Banodoco's Steerable Motion now also has a Wan/VACE
"travel between images" branch (anchor images + VACE continuations + a 10-frame-overlap blender).

**Why it might help:** a modern model gives better coherence, higher native resolution (could drop
the latent-upscale pass and ESRGAN) and genuine masks/inpaint. Community ComfyUI pages pitch VACE V2V
as "a source video and a reference style image" → re-rendered video in the reference's look
([RunComfy](https://www.runcomfy.com/comfyui-workflows/vace-wan2-1-video-to-video-workflow)).

**What it loses (why it's not a drop-in):**
1. **Look:** clean, physically plausible motion. The morphing-dream quality is exactly what video-native
   models are trained out of. The 2026 guides frame AnimateDiff as kept for "nostalgia of older AI
   styles", which is Xander's taste.
2. **Style conditioning:** a VACE reference is "style *and subject*"
   ([comfy.org R2V template](https://comfy.org/workflows/video_wan_vace_14B_ref2v-83ff3768d42b/)). There is
   no IP-Adapter-strength knob and no per-region reference masks. Six region-styles would need masked
   multi-pass inpainting.
3. **Prompt dependence:** Wan wants a text prompt. TextureFlow has none.

**A/B in the lab:** one spike render with Wan2.2-Fun-5B-Control or VACE-1.3B + a 4-step distill LoRA +
`WanVideoLoopArgs`, using the q2 style images as reference and the q1 depth video as control, then
the same args through TextureFlow side by side. Give Xander the sheet. About 10 renders is under $3.
Needs a lab-owned volume for Wan weights.

### B3. Modern model as temporal-coherence teacher for SD1.5

Three escalating options:

1. **Training-free guidance (VideoGuide, CVPR 2025).** It blends a guide VDM's denoised estimate into the
   student's first ~10 of 50 DDIM steps. With AnimateDiff as student and VideoCrafter2 as guide:
   consistency up, but dynamic degree down 37 %, and time ×2.6
   ([arXiv HTML](https://arxiv.org/html/2410.04364v3)). VideoCrafter2 shares SD's 4-channel VAE
   family. A Wan guide would need a VAE round-trip per guided step (expensive). Verdict: likely
   anti-morph. Only worth a spike if Xander complains about *flicker*, not about *motion*.
2. **Synthetic-data motion finetune.** Generate abstract fluid clips (ink, smoke, liquid light,
   aurora) with Wan at 8 fps, then finetune the AnimateLCM motion module or a motion LoRA on them,
   with the SD1.5 UNet frozen so the per-frame look stays. Risk: imports Wan's physical motion. Mix
   with top-rated TextureFlow renders.
3. **Adversarial / reward distillation**, as in AnimateDiff-Lightning (ByteDance, cross-model
   progressive adversarial distillation of a single motion module across several SD1.5 bases,
   OpenRAIL-M; [arXiv 2403.12706](https://arxiv.org/abs/2403.12706),
   [HF](https://huggingface.co/ByteDance/AnimateDiff-Lightning)). TextureFlow's own 8-step render is
   the teacher, and a discriminator or reward (a flow-warp error, or a preference model trained on
   Xander's 0–9 ratings in `library.db`) adds coherence or taste. This is the joint-finetune roadmap
   path (`docs/TODO/research-roadmap.md`). The modern DiT's best role there is as a *frozen feature
   extractor for the reward*, not as the generator teacher.

### B4. Projection-mapping-specific AI

- **UV-space texturing** (SyncMVD: SD1.5 + depth/normal ControlNet, MIT; TEXGen; GOATex; VideoTex
  [arXiv 2506.20946](https://arxiv.org/abs/2506.20946); Tex4D [arXiv 2410.10821](https://arxiv.org/abs/2410.10821),
  code "will release soon"). All assume a **3D mesh** of the surface, and only Tex4D/VideoTex animate.
  WZRD maps in projector/camera 2D space with photo/mask control inputs, which TextureFlow already
  covers. Park this unless WZRD adds scanned meshes. Then SyncMVD's synchronised multi-view denoising
  is the SD1.5-native starting point (keeps the look), and AnimateDiff in UV space is unexplored.
- **Projector radiometric compensation with diffusion:** DiffPC ([arXiv 2606.17521](https://arxiv.org/pdf/2606.17521))
  and ConPhyG pre-distort content so it looks right on a textured, coloured surface. That is a
  post-process for WZRD, orthogonal to TextureFlow, and worth a pointer in the WZRD repo if
  surface-colour artefacts are a complaint. Not verified beyond abstracts.

## 3. Checked and rejected

| Item | Reason |
|---|---|
| HunyuanVideo / HunyuanVideo 1.5 | Tencent licence **does not apply in the EU, UK, South Korea**, and Xander is in Ghent ([CGWorld](https://cgworld.jp/flashnews/01-202512-HunyuanVideo15.html)) |
| Wan 2.5 / 2.6 / **3.0** | Closed, API-only (Wan 3.0 beta 2026-08). Sites claiming "Wan 3.0 Apache open weights" are lookalike/affiliate pages ([imagera](https://imagera.ai/blog/is-wan-3-0-real-what-alibaba-shipped-2026)) |
| Wan-Streamer (2026-06/07) | Full-duplex talking-avatar model, not textures; licence unverified |
| LongLive weights | CC-BY-NC-SA (non-commercial) on the HF card ([HF](https://huggingface.co/Efficient-Large-Model/LongLive-1.3B/blob/main/README.md)) |
| Daydream Scope as a shipped dependency | GitHub says CC BY-NC-SA 4.0 for the alpha (HF README says Apache: conflict). Fine for a look-test |
| Live2Diff (SD1.5 + AnimateDiff-style uni-directional attention, 16 fps 4090 TRT) | Apache-2.0 and conceptually the closest "realtime AnimateDiff", but 2024, 10 commits, abandoned ([repo](https://github.com/open-mmlab/Live2Diff)) |
| TouchDiffusion (olegchomp) | Open StreamDiffusion TD tox, last push ~1 y ago; superseded by StreamDiffusionTD / Daydream fork |
| Resolume AI plugins | None found doing diffusion; Resolume's 2026 AI item is an MCP control server, not generation |
| ComfyStream (Livepeer) | Realtime ComfyUI wrapper around StreamDiffusion; per-frame nodes only, so AnimateDiff state doesn't fit. Use the StreamDiffusion fork directly |
| LTX-2.x as main path | No image-style adapter (style = LoRA only), clean look, revenue-capped licence. Kept as row 7 for reference only |
| MAGI-1 / MAGI-1.1 (Apache-2.0) | Large AR chunked model (4.5B–24B), text/image-to-video, no style-ref or mask story, heavy |
| CogVideoX, Mochi | Superseded by Wan 2.x on quality and tooling (CogVideoX survives only as Mobius's backbone) |
| LongCat-Video (MIT, 13.6B) | Long-form story video; no style reference / regional control |
| Kandinsky 5 Video Lite (2B) | Text-driven, licence reported inconsistently (Apache vs MIT), no image-style conditioning |
| FreeViS, RTR-DiT, TeleStyle, EchoStyle, StyleGallery/StyleComposer | Video *stylization of an existing content video* (or image style transfer), not abstract generation from style images. RTR-DiT has no code/weights ([arXiv 2604.13509](https://arxiv.org/abs/2604.13509)) |
| StyleCrafter / StyleMaster | Older (2023–24) style-reference T2V on VideoCrafter-class models, superseded, no 2025–26 activity found |
| Tex4D | No code released |
| Original ipiv Morph v1/v2 | TextureFlow already is (a superset of) this; v3 is the only delta (pick A3) |
| Wan-Move, Wan-Animate, Phantom/MAGREF/Stand-In/Lynx | Trajectory/character/identity tools: faces and subjects, the opposite of abstract textures |

## 4. Where the rest of the community is (context, no action)

- **Banodoco** (Steerable Motion, 973★) moved its main effort to Wan/VACE travel workflows. The
  AnimateDiff + IP-Adapter + SparseCtrl branch is kept but not developed.
- **Kijai** (WanVideoWrapper, 6.7k★) is where new Wan features land first (VACE, loop args, context
  windows, every Wan add-on model).
- **Purz** ships comfy.org templates such as "AnimateDiff – IPAdapters Looping Animation" (SD1.5 +
  ADE + IPAdapter Plus, weighted IP-Adapters blended over a batch)
  ([comfy.org](https://comfy.org/workflows/templates_purz_animatediff_simple_weighted_ipadapters_looping_animation-ba62b8d37772/)).
  Its loop is the same "fade masks + weights" pattern TextureFlow already does, more simply.
- **Realtime is where the VJ energy is in 2026:** StreamDiffusionTD (TouchDesigner), Daydream Scope
  (StreamDiffusionV2/LongLive/Krea, Spout/Syphon/NDI out), Krea Realtime 14B. Offline AI clips for
  Resolume are still made in ComfyUI.
- **"No model loops reliably"** is still the 2026 consensus for hosted models
  ([8frame, 2026-09](https://www.8frame.co/blog/best-ai-video-generator-for-loops-2026)). TextureFlow's
  closed-loop context windows + frame-0 append remains a real differentiator. Mobius / Loopy are the
  only generation-time loop methods for DiTs (Loopy's paper: "only LatentMix and Mobius available for
  comparison").

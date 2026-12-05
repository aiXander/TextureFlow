# 04 — Structure / shape control and preprocessors (SD1.5, projection-mapping lens)

Research date 2026-10-21. Scope: everything in **pipeline step 8 (ControlNet)** and its preprocessors, plus
step 4 (style-region masks via k-means) and the un-controlled step 12 (latent-upscale pass), judged for the
projection-mapping use case: the shape input is a photo / 3D render / mask of a wall, sculpture, facade, logo
or QR, and the texture must hug that surface.

**What the pipeline does today** (read from `tflab/pipeline.py`, 2026-10-21):
- `AIO_Preprocessor` (comfyui_controlnet_aux) at `min(gen_w, gen_h)` px → one ControlNet v1.1 SD1.5 model
  picked by `preprocessor1` (scribble/XDoG, canny, depth via **Depth-Anything-V2-Large**, lineart via
  AnyLine/MTEED, openpose; `none` → **QRPattern v2**), applied with `ACN_AdvancedControlNetApply_v2`,
  strength ≈ 0.45, `start_percent=0, end_percent=1`, to **both** positive and negative conds.
- The latent-upscale second pass (step 12) samples with the **plain** `positive/negative` — no ControlNet at
  all at 1280 px, so structure lock there comes only from denoise 0.38.
- `map_shape_input_to_ip_masks` = k-means (`MaskFromRGB_KMeans`) on the shape input's colours.
- ComfyUI skips the ControlNet forward entirely outside its timestep range
  (`vendor/ComfyUI/comfy/controlnet.py:223`, ACN's `adv_control/utils.py:677`), so `end_percent < 1` is a
  real compute saving, not just a weaker effect.

---

## 1. Ranked shortlist

| # | Name | What it is | Why it might help TextureFlow | SD1.5? | Speed / quality claim (source) | Maturity | License | Risk to the look | Effort | Links |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Depth preprocessor swap: DA3-Mono-Large (stills) + Video-Depth-Anything-Small (video inputs)** | Newer monocular depth (ByteDance Seed, Nov 2025) + a temporally consistent video depth model (CVPR 2025) | Removes the NC license from the depth path; VDA kills per-frame depth flicker on GIF/video shape inputs; DA3 claims better geometry than DA2 | Preprocessor only (feeds the existing v1.1 depth CN) | DA3 "significantly outperforms DA2" on mono depth (no numbers on card) [DA3](https://github.com/ByteDance-Seed/Depth-Anything-3); VDA-S 7.5 ms/frame fp16 on A100, 6.8 GB [VDA](https://github.com/DepthAnything/Video-Depth-Anything) | DA3 6.5k★, native ComfyUI nodes; VDA 2.3k★, ComfyUI node updated 2026-01-08 | DA3-Mono-L / Metric-L / Base / Small: **Apache-2.0**; DA3-Large/Giant/Nested: NC. VDA-Small: **Apache-2.0**; VDA-B/L: NC | Low (control map only; polarity/contrast may shift strength feel) | S | [DA3 card](https://huggingface.co/depth-anything/DA3MONO-LARGE), [VDA node](https://github.com/yuvraj108c/ComfyUI-Video-Depth-Anything), [ComfyUI DA3 docs](https://docs.comfy.org/tutorials/utility/depth-anything-3) |
| 2 | **QR Code Monster v2** (monster-labs) as a second luminance / "illusion" mode | SD1.5 ControlNet trained for QR/illusion art; #808080 grey = "don't care" | The de-facto AnimateDiff illusion model (the 2023–24 VJ-loop look); grey-means-free is ideal for projection masks: black/white where the surface's dark/bright structure must read, grey elsewhere | Yes | "v2 is a huge upgrade over v1, for scannability AND creativity" [card](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster) | ~6.3k downloads/mo, 1.48k likes (vs QRPattern v2: 510/mo) | openrail++ (commercial OK with use restrictions) | Medium — a different, well-loved look; it is an *added* choice, not a replacement | S | [v2 files](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster/tree/main/v2) |
| 3 | **ControlNet++ SD1.5** (depth, lineart, HED, canny, seg) | Reward-finetuned (cycle-consistency) versions of the SD1.5 ControlNets | Drop-in weight swap; tighter adherence = texture sticks to the surface's edges/depth at lower strength | Yes (paper Table 1 "SD1.5") | vs ControlNet SD1.5: depth RMSE 35.90→28.32, lineart SSIM 0.705→0.840, HED SSIM 0.762→0.810, seg mIoU 32.6→43.6, canny F1 34.7→37.0; FID better except canny (14.7→18.2) [arXiv 2404.07987](https://arxiv.org/abs/2404.07987) | ECCV 2024; weights in diffusers format; loads in ComfyUI `ControlNetLoader` | Apache-2.0 (repo) | Low–medium: stronger lock can read "cleaner"; compensate with lower strength | S | [code](https://github.com/liming-ai/ControlNet_Plus_Plus), [weights](https://huggingface.co/limingcv/reward_controlnet/tree/main/checkpoints) |
| 4 | **Advanced-ControlNet scheduling we already vendor**: `end_percent<1`, `mask_optional` (per-region strength), periodic latent-keyframe strength, soft weights | Features of the node pack already in `vendor/` | Faster first pass (CN skipped on late steps), looser painterly finish, structure only *on the surface* (mask), "shape breathes in and out" loops | Yes | No published numbers; CN ≈ 360M params next to an 860M UNet, so each skipped step saves a large share of that step's cost (to be measured) | 1.0k★, pushed 2026-07-28 | GPL-3.0 (already in stack) | Low (end <1 tends to *add* dreaminess) | S | [ACN README](https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet) |
| 5 | **Projector-space render passes from a 3D model** (depth / normal / object-ID) + **normalbae CN** | A recipe, not a model: render depth, normals and a flat-colour ID pass from the projector's camera | Exact geometry instead of estimated; the ID pass feeds `map_shape_input_to_ip_masks` directly (one style per architectural element); normals catch relief that depth flattens | Yes (`control_v11p_sd15_normalbae`) | ControlNet README: depth CN "can work on real depth map from rendering engines"; normal CN accepts rendered normals if "blue is front, red is left, green is top" [nightly README](https://github.com/lllyasviel/ControlNet-v1-1-nightly) | Old, stable (2023) | OpenRAIL-M | Low | S–M | [normalbae](https://huggingface.co/lllyasviel/control_v11p_sd15_normalbae) |
| 6 | **SAM 3.1** (or SAM 2.1) for style-region masks | Promptable / text-concept segmentation + video tracking (Meta, SAM 3 Nov 2025, 3.1 Mar 2026) | Replace k-means on photos: "window, column, door, wall" → one IP-Adapter style per element, tracked on video inputs | Preprocessor only | 848M params; 3.1 Multiplex "significantly faster" (no numbers) [repo](https://github.com/facebookresearch/sam3) | 12.1k★; native in ComfyUI ([PR #13408](https://docs.comfy.org/tutorials/utility/video-segment-sam3)) | SAM License (commercial OK; ITAR/military excluded; gated HF download). SAM 2.1: Apache-2.0 | Low (masks only) | M | [SAM 3](https://github.com/facebookresearch/sam3), [SAM 2](https://github.com/facebookresearch/sam2) |
| 7 | **ControlNet in the upscale pass** (tile `control_v11f1e_sd15_tile`, or the same structure CN re-applied) | Re-attach control during step 12 | Today the 1280 px pass is uncontrolled → edges can drift off the surface; tile CN "ignores the details and generates new details" while holding layout | Yes | — | 2023, stable | OpenRAIL-M | Medium: tile can sharpen/"clean" the dreamy mush; the structure CN at low strength is safer | S | [tile card](https://huggingface.co/lllyasviel/control_v11f1e_sd15_tile) |
| 8 | **CtrLoRA** | One SD1.5 base ControlNet + small per-condition LoRAs; new condition from ~1k pairs in <1 h on one GPU | Train our *own* projection conditions (UV / projector-ID / "surface luminance+edges" mix) cheaply; ties into the joint-finetuning roadmap | Yes (SD1.5) | 37M LoRA params per new condition vs 361M per ControlNet [arXiv 2410.09400](https://arxiv.org/abs/2410.09400) | ICLR 2025; 271★, pushed 2026-03; ACN supports CtrLoRA | Apache-2.0 | Unknown until trained | L | [repo](https://github.com/xyfJASON/ctrlora) |
| 9 | Brightness ControlNet (latentcat/ioclab) | SD1.5 CN trained to colourise greyscale (3M images) | Third luminance flavour: follows the *full* grey ramp of a surface photo (not just extremes like QRPattern) | Yes | — | 2023, ~940 dl/mo | OpenRAIL-M | Medium–high at high strength (becomes "recolour the photo") | S | [card](https://huggingface.co/latentcat/control_v1p_sd15_brightness) |
| 10 | Better normal estimators: Metric3D v2, Marigold-Normals v1.1, StableNormal | Modern monocular normals for photos of a surface | Feed normalbae CN from a *photo* when no 3D model exists | Preprocessor only | Marigold v1.1 4 steps; StableNormal-turbo "10× faster" | Metric3D BSD-2; Marigold 3.2k★ (diffusers core); StableNormal SIGGRAPH Asia 2024 | Metric3D **BSD-2**; Marigold weights **RAIL++-M**; StableNormal **Apache-2.0** (badge) | Low | M | [Metric3D](https://github.com/YvanYin/Metric3D), [Marigold](https://github.com/prs-eth/Marigold), [StableNormal](https://github.com/Stable-X/StableNormal) |
| 11 | T2I-Adapter SD1.5 (depth/sketch/canny v2) | ~77M-param adapter, features computed once per sampling run | Speed: no per-step ControlNet forward | Yes | "about 3× faster than ControlNet", "may perform slightly worse" [ComfyUI docs](https://docs.comfy.org/tutorials/controlnet/depth-t2i-adapter) | 2023, unmaintained but ACN supports it with sliding context | unverified (TencentARC; check) | Medium (weaker, mushier control — might even suit the look) | S | (link from search, not fetched) |
| 12 | SparseCtrl (AnimateDiff v3 RGB / scribble) | Keyframe-sparse condition encoder | Could pin "the surface photo" to a few frames only | Yes, but trained with the v3 motion module | needs the v3 Domain Adapter; "small flickering is noticeable" [AnimateDiff](https://github.com/guoyww/AnimateDiff) | 2023–24; ACN supports | Apache-2.0 | High (different motion module assumptions); untested with AnimateLCM | M | (deferred) |

---

## 2. Top picks in detail

### Pick 1 — Depth: DA3-Mono-Large for stills, Video-Depth-Anything-Small for video inputs

**What.** Depth Anything 3 ([repo](https://github.com/ByteDance-Seed/Depth-Anything-3), released 2025-11-14,
streaming added 2025-12-11) is the successor of DA2. The **Mono-Large** variant (0.35B, Apache-2.0,
[card](https://huggingface.co/depth-anything/DA3MONO-LARGE), verified) predicts relative depth directly
(not disparity) with sky segmentation. Video Depth Anything ([repo](https://github.com/DepthAnything/Video-Depth-Anything),
CVPR 2025 highlight, verified) adds temporal attention to DA2 for flicker-free depth over minutes-long clips;
Small is 28.4M. ComfyUI: DA3 is native in ComfyUI core
(`LoadDA3Model`, [docs](https://docs.comfy.org/tutorials/utility/depth-anything-3), verified); VDA via
[yuvraj108c/ComfyUI-Video-Depth-Anything](https://github.com/yuvraj108c/ComfyUI-Video-Depth-Anything)
(58★, 2026-01-08, verified). Both are plain PyTorch, so the native port can call them directly.

**Evidence.** DA3 card claims it "significantly outperforms" DA2 but publishes no mono numbers on the card
(paper only). VDA: A100 fp16 latency 7.5 ms (S) / 14 ms (L) per frame at 518², streaming mode drops ScanNet
δ1 0.926→0.836 (use offline mode; our clips are short).

**Where it slots.** Step 8, the `DepthAnythingV2Preprocessor` branch of `AIO_Preprocessor`. Still images
(n_control ≤ 1) → DA3-Mono-L; multi-frame control inputs → VDA-Small over the whole clip at once (it is
looped by `loop_to` afterwards, so the clip's own first/last depth frames must match — VDA does not enforce
that; a short cross-fade of the hint at the seam may be needed). Weights go into a lab-owned
`textureflow-lab-*` volume first (blast-radius rule), then `models.json`.

**Traps.** The v1.1 depth CN was trained on MiDaS/LeReS/Zoe *inverse-depth* maps (near = bright). DA3-Mono
outputs depth, so invert + normalise (percentile 2–98) before the CN, or the shape reads inside-out. Match
contrast to today's DA2 output or strength 0.45 will feel different.

**A/B.** `lab.py::ab --only q1 --label da3-depth` (q1 = temple photo → depth CN + img2img). For VDA, add a case
with a video shape input (none in QUICK) and compare the `control_signal_preview` video for flicker plus the
first pass. ≈ $0.05–0.20.

**Caveats.** The comfyui_controlnet_aux `DepthAnythingV2Preprocessor` can also simply be pointed at
`depth_anything_v2_vits.pth` (Small: faster, some quality cost).

### Pick 2 — QR Code Monster v2 as a luminance / illusion choice

**What.** monster-labs' SD1.5 ControlNet for QR art ([card](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster),
verified; v2 at `v2/control_v1p_sd15_qrcode_monster_v2.safetensors`, 723 MB fp16, verified). In v2, a
**#808080 grey** background means "blend freely". QRPattern v2 (today's `none` mode,
[card](https://huggingface.co/Nacholmo/controlnet-qr-pattern-v2), verified) instead conditions only the darkest
25 % and brightest 25 % of pixels.

**Why for projection.** Monster v2 is the model behind most AnimateDiff "illusion" VJ loops
([RunComfy AnimateDiff + QR CN VFX workflow](https://www.runcomfy.com/comfyui-workflows/ai-vfx-using-comfyui-animatediff-workflow-for-visual-effects),
IllusionDiffusion Spaces). An agent (or WZRD) can prepare a projection mask as black = must read dark,
white = must read bright, grey = free — a direct language for "light the column, keep the wall dim".
~12× the downloads of QRPattern v2, i.e. the community has mapped its strength sweet spots.

**Where it slots.** Step 8: a new `preprocessor1` choice (e.g. `luminance_monster`, preprocessor = none) →
`CONTROLNETS[...] = control_v1p_sd15_qrcode_monster_v2.safetensors`. Adding a choice is a minor `spec.yaml`
bump (rule 8); `api.yaml` mapping stays for the reference path.

**A/B.** New case: a logo/QR or a black/white/grey surface mask, Monster v2 vs QRPattern v2 at strengths
0.35/0.45/0.6, same seed; judge the sheet with Xander. Treat as an experiment (look change), not parity.

### Pick 3 — ControlNet++ SD1.5 weights as drop-in replacements

**What.** ECCV 2024 ([arXiv](https://arxiv.org/abs/2404.07987), verified; [code](https://github.com/liming-ai/ControlNet_Plus_Plus),
Apache-2.0, verified). The authors fine-tune each SD1.5 ControlNet with a pixel-level cycle-consistency reward
(a frozen depth/edge/seg model re-extracts the condition from the output). Weights:
[limingcv/reward_controlnet/checkpoints](https://huggingface.co/limingcv/reward_controlnet/tree/main/checkpoints)
(`canny`, `depth`, `hed`, `lineart`, `seg`; diffusers layout `controlnet/diffusion_pytorch_model.safetensors`,
depth = 1.45 GB). ComfyUI's `ControlNetLoader` reads diffusers-format ControlNets.

**Evidence (SD1.5, paper Table 1/2).** Depth RMSE 35.90 → 28.32; LineArt SSIM 0.705 → 0.840; HED SSIM
0.762 → 0.810; Seg mIoU 32.6 → 43.6; Canny F1 34.7 → 37.0. FID improves for depth/lineart/seg/HED, gets worse
for canny (14.73 → 18.23). No community A/B with AnimateDiff found (searched Reddit/ComfyUI wikis) — unverified
in video.

**Where it slots.** Step 8, `CONTROLNETS` map: `DepthAnythingV2Preprocessor` → ControlNet++ depth,
`AnyLineArtPreprocessor_aux` → ControlNet++ lineart. HED is a natural new choice for "soft edge" surfaces
(HED preprocessor is in controlnet_aux upstream; re-vendor/trace needed since the pack is pruned). Keep canny on
v1.1 (FID regression).

**A/B.** `lab.py::ab --only q1 --label cnpp-depth`, then the same at strength 0.30/0.45 to find the strength
that matches today's adherence (the point: same lock at lower strength = more freedom for the IP-Adapter look).

**Caveats.** "ControlNet++" is also xinsir's name for his SDXL union model — ACN's README "ControlNet++" support
refers to that, not this. The HED/lineart files in the HF Space are 2.89 GB (fp32); convert to fp16.

### Pick 4 — Use the Advanced-ControlNet features already vendored

All in [ComfyUI-Advanced-ControlNet](https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet) (verified;
"fully support sliding context sampling" with AnimateDiff-Evolved), zero new weights:

- **`end_percent` 0.5–0.7** in step 8: ComfyUI returns no control outside the range
  (`comfy/controlnet.py:223`), so with 8 LCM steps the last 2–4 steps skip the CN forward on both cond and
  uncond. Expected: a measurable cut of first-pass sampling (today 39 s at HD) and a looser, more painterly
  finish while the coarse layout (set in early steps) still hugs the surface. Measure with `info["stage_s"]`.
- **`mask_optional`** on the apply node: ControlNet strength only on the surface (from the diffusion mask or
  an ID pass), zero on sky/background → texture hugs the facade, free elsewhere.
- **Latent keyframes with a periodic schedule** (strength per frame index, e.g. 0.2 → 0.6 → 0.2 over the loop):
  "the shape breathes in and out". Must be periodic so frame N−1 → frame 0 stays seamless.
- **Soft weights** (`base_multiplier` < 1, "my prompt is more important"): stronger in deep blocks, weaker in
  shallow → structure without edge-hardening. `uncond_multiplier` 0 = CN only on the cond side.

**A/B.** One `ab --only q1` per knob (≈ 18 s each). Spec additions (`controlnet_end`, `controlnet_pulse`) are
minor bumps. Watch: ACN timestep keyframes do not take effect after `end_percent`.

### Pick 5 — Projector-space render passes + normal ControlNet

**What.** When a 3D model of the space exists (WZRD's use case), render from the **projector's** camera
(intrinsics + pose from calibration): (a) a depth pass, (b) a normal pass, (c) a flat-colour object-ID pass.
No estimator → no hallucinated geometry, pixel-exact registration with the real surface.

- Depth pass → existing depth CN with `preprocessor1 = none`-style pass-through (needs a "hint is already a
  depth map" option: skip `AIO_Preprocessor`, invert to near = bright). ControlNet README: "can work on real
  depth map from rendering engines" ([nightly README](https://github.com/lllyasviel/ControlNet-v1-1-nightly), verified).
- Normal pass → `control_v11p_sd15_normalbae` (new choice). **Trap:** the model wants ScanNet colours —
  "blue is front, red is left, green is top" (same README). Blender/OpenGL view-space normals have red = right,
  so flip X before feeding. Normals capture relief (mouldings, carved stone) that depth maps flatten.
- ID pass → `map_shape_input_to_ip_masks` already maps flat colour clusters to styles; a render with ≤ 6 flat
  colours is exactly its intended input.
- The surface photo itself (shot from the projector position) stays the img2img start (`denoise` 0.7–0.9).

**Effort.** S for the spec/pipeline bits (pass-through hint, normalbae choice); the render step lives on the
WZRD side. **A/B.** Needs a new case with a rendered depth/normal/ID triplet in `test_inputs/`.

**Lighting note.** "Relief-aware lighting" (light sweeps, fake shadows on mouldings) is better done as a
shader in WZRD from the same normal pass than inside diffusion; IC-Light (SD1.5, Apache,
[repo](https://github.com/lllyasviel/IC-Light)) relights *the content*, which for an additive projector is
the wrong layer.

### Pick 6 — SAM 3.1 / SAM 2.1 for semantic style regions

**What.** SAM 3 ([repo](https://github.com/facebookresearch/sam3), verified; 12.1k★; 848M params; SAM 3.1
Object Multiplex 2026-03-27) segments *every instance of a text concept* and tracks it through video; native in
ComfyUI ([docs](https://docs.comfy.org/tutorials/utility/video-segment-sam3), verified; prompts like
`window panels:4, column, door`). License: the SAM License (royalty-free incl. commercial; excludes ITAR/military;
gated download) — read before shipping. SAM 2.1 ([repo](https://github.com/facebookresearch/sam2), Apache-2.0)
offers point/box prompts and an automatic mask generator but no text concepts.

**Where it slots.** Step 4: an alternative to `MaskFromRGB_KMeans` when `map_shape_input_to_ip_masks` is on and
the shape input is a *photo* (k-means only works on flat-colour inputs, per the spec). Output N masks → the
same 6 IP-Adapter attention-mask slots. A new arg like `region_prompts: "window, column, wall"` (minor bump).

**A/B.** Facade photo case; compare region sheets k-means vs SAM 3. Cost: one extra ~1 s model call; VRAM is
not a concern on 96 GB.

---

## 3. Checked and rejected (or deferred)

- **ControlNet-XS** — no SD1.5 checkpoint found (SD2.1/SDXL only); the diffusers pipeline is marked deprecated
  ([diffusers docs](https://huggingface.co/docs/diffusers/main/en/api/pipelines/controlnetxs), from search).
- **ControlNet Union / "ControlNet++ all-in-one" (xinsir)** — SDXL only; no SD1.5 union model exists.
- **UniControl (Salesforce) / Uni-ControlNet** — SD1.5 but 2023, no maintained ComfyUI path, beaten by ControlNet++ in ControlNeXt's table.
- **ControlNeXt** — official zoo is SDXL/SVD; only a third-party SD1.5 depth checkpoint ([Eugeoter](https://huggingface.co/Eugeoter/controlnext-sd1.5-vidit-depth)); not worth a custom loader.
- **Stability Control-LoRA** — SDXL only. **ControlLoRA v1–v3 (HighCWu / lavinal712)** — small community projects; CtrLoRA supersedes the idea for SD1.5.
- **MistoLine** — SDXL only (its MTEED *preprocessor* is what we already use via AnyLine; MIT repo).
- **Ctrl-X** (training-free structure+appearance, NeurIPS 2024) — SDXL-first, extra inversion passes cost time; no SD1.5/AnimateDiff path.
- **DepthCrafter** — inference code+weights "academic, research and education purposes" only (LICENSE, verified). **NormalCrafter / GeometryCrafter** — SVD-based (MIT code, but SVD community license + slow diffusion depth).
- **Video-Depth-Anything Base/Large, DA3 Large/Giant/Nested, Depth-Anything-V2-Large** — CC-BY-NC-4.0. **Online VDA (oVDA)** — NC-SA weights, code release unconfirmed.
- **DSINE normals** — Imperial College licence: "solely for non-commercial … research purposes" (LICENSE, verified) — even though comfyui_controlnet_aux ships a node.
- **Depth Pro (Apple)** — custom Apple sample-code licence, metric depth we don't need, no gain over DA3 for control maps.
- **Lotus / Marigold depth** — diffusion-based depth: slower than DA3/VDA, no controllability advantage for a CN hint (keep Marigold only for normals, pick 10).
- **PTC-Depth (CVPR 2026)** — needs odometry/GPS.
- **IC-Light** — relights the generated content; the projector is the light source, so relief lighting belongs in a WZRD shader.
- **Inpaint ControlNet (`control_v11p_sd15_inpaint`)** — DifferentialDiffusion + noise mask already handles islands; revisit only if mask seams show.
- **SparseCtrl** — trained for the v3 motion module + Domain Adapter; AnimateLCM compatibility unverified; TextureFlow has no keyframe input. Deferred.
- **T2I-Adapter** — kept on the list (#11) as a speed probe only; 2023 weights, weaker control.
- **No new SD1.5 ControlNet families appeared in 2025–2026** (searched HF/Civitai); the active work is in preprocessors, not SD1.5 control weights.

## 4. Suggested lab order (cheapest first, ≈ $1 total)

1. `end_percent` 0.6 on q1 (speed + look), 2. DA2-Small / DA3-Mono depth on q1,
3. ControlNet++ depth on q1 at 0.30/0.45, 4. Monster v2 vs QRPattern v2 on a new luminance case,
5. structure CN in the upscale pass on q3, 6. render-pass + SAM 3 cases once a facade test set exists.

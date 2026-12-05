# 03 — Style conditioning: what could improve on IP-Adapter Plus SD1.5 × 6 masked slots

Research agent report, 2026-10-21. Scope: today's pipeline step 7 (`tflab/pipeline.py`, "IP-Adapter: style
image i conditions the region of mask i"). It runs `ip-adapter-plus_sd15` with the ViT-H CLIP image encoder at
weight 1.25, `weight_type="linear"` and `embeds_scaling="V only"`, as **six chained `IPAdapterAdvanced` patches**, each
under one animated attention mask. Missing styles repeat the last image under an empty mask. The vendored pack
is cubiq `ComfyUI_IPAdapter_plus` at `a0f451a5113c`, which is upstream HEAD (see §0).

**Bottom line.** Nobody has shipped a better SD1.5 image adapter since 2024. The whole field moved to
SDXL, Flux and SD3.5, and I found no SigLIP- or DINOv2-based SD1.5 IP-Adapter. Among the h94 models,
`ip-adapter-plus_sd15` (16 patch tokens) already carries the most texture and colour detail, so keep it. The wins
are (a) cheaper execution of the same math (skip empty slots, fuse the slots into one op), (b) knobs the vendored
pack already has but the graph never uses (layer-targeted weight types à la InstantStyle, the ClipVision Enhancer,
the noise negative image, embeds scaling), and (c) one complementary texture-fidelity mechanism, the Reference
ControlNet in the vendored Advanced-ControlNet pack. Content disentanglement is the selling point of most newer
style papers (InstantStyle, DEADiff, StyleShot, B-LoRA, CSGO). It matters little here: TextureFlow has no prompt, and
for abstract textures "content leakage" from the style image is mostly the point.

---

## 1. Ranked shortlist

| # | Name | What it is (1 line) | Why it might help TextureFlow | SD1.5? | Speed/quality claim (source) | Maturity | License | Risk to the look | Effort | Links |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Skip empty IP slots** | Run only `n_styles` `IPAdapterAdvanced` patches instead of always 6 | An empty-mask slot adds exactly 0 but still does its full attention + mask work, every layer, every step, every window | yes | My estimate: the 6 slots cost ≈ 3–8 % of each diffusion pass (analysis in §2.1, **unmeasured**), so a 1-style render saves ~5/6 of that | trivial; already a roadmap item | n/a | **none**: bit-exact (adding an exact 0 tensor) | S | [CrossAttentionPatch.py (vendored)](../../vendor/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus/CrossAttentionPatch.py) |
| 2 | **Fused multi-style masked IP attention** (native port) | One attention processor: K/V of all S styles, per-style softmax, masks folded into the probabilities, one matmul; K/V projections cached per render | Removes S−1 passes of activation-sized memory traffic per layer and about 20×S kernel launches per layer call; needed for the native port anyway (comfyui-exit phase 2f) | yes | Mathematically identical to today's sum of masked slots; speed gain ≈ the same 3–8 % (**estimate**, profile first) | design only; diffusers has nothing like it (§2.2) | own code | none (not bit-exact: fp rounding → SSIM ≈ 1, judge with `ab`) | M | [diffusers IPAdapterAttnProcessor2_0](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py) |
| 3 | **Layer-targeted weights (InstantStyle-style) + embeds scaling** | Inject IP only into "style" UNet blocks (`weight_type="style transfer"`, `"strong style transfer"`, `"style transfer precise"`, or `layer_weights`) and/or `embeds_scaling="K+mean(V) w/ C penalty"` | Zero new weights. It changes how style images shape layout vs texture. `K+mean(V) w/ C penalty` "grants good quality at high weights (>1.0) without burning", and TextureFlow runs at 1.25 | yes (cubiq has an SD1.5 mapping; InstantStyle SD1.5 is "experimental") | InstantStyle: style-block-only injection stops content leak with no per-image weight tuning ([arXiv 2404.02733](https://arxiv.org/abs/2404.02733)); cubiq: precise variant "works better in SDXL than SD1.5" | in the vendored pack since 2024-04/06 | GPL-3.0 (pack) | **medium**: it changes the look by design; Xander rates it | S | [cubiq NODES.md](https://github.com/cubiq/ComfyUI_IPAdapter_plus/blob/main/NODES.md), [InstantStyle `infer_style_sd15.py`](https://github.com/instantX-research/InstantStyle/blob/main/infer_style_sd15.py) |
| 4 | **ClipVision Enhancer + noise negative image** | (a) `enhance_tiles`: also CLIP-encode sub-tiles of the style image and add them as extra tokens; (b) `image_negative` = `IPAdapterNoise` output instead of the black image | Today the style image is resized and **center-cropped to 224²**, so fine texture (and anything outside the center square) is lost. Tiles add higher-res detail. Cubiq and asomoza both say a noisy negative "significantly" improves quality | yes | Enhancer: "slightly higher-res embedding at no performance cost" (cubiq changelog 2024-07-17); noise negative: "significantly improve the generation quality" ([diffusers community README](https://github.com/huggingface/diffusers/blob/main/examples/community/README_community_scripts.md)), no numbers | both in the vendored pack (`IPAdapterClipVisionEnhancer`, `IPAdapterNoise`), marked "dev/experimental" | GPL-3.0 | low–medium | S | [cubiq README](https://github.com/cubiq/ComfyUI_IPAdapter_plus), [diffusers discussion #7167](https://github.com/huggingface/diffusers/discussions/7167) |
| 5 | **Reference ControlNet (`reference_adain+attn`)**, vendored Advanced-ControlNet | Training-free: appends the noised style latent's self-attention K/V (attn) and/or matches GroupNorm stats (AdaIN) | IP-Adapter goes through 16 CLIP tokens, which is a bottleneck for exact colour and micro-texture. Reference attn copies texture straight from the style latent. ACN supports masks, sliding context windows and timestep keyframes | yes (A1111 port) | No benchmark; widely used A1111 technique; ACN "fully supports sliding context sampling" ([ACN README](https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet)) | ACN 1.0k★, pushed 2026-07-28, already vendored (`adv_control/control_reference.py`) | GPL-3.0 | **medium–high**: more literal textures, can fight the morph | M | [ACN](https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet) |
| 6 | **Per-frame style embeds (IPAdapter Batch / IPAdapterWeights)** | `unfold_batch` slots take one embedding per frame plus a per-frame weight curve (ipiv-morph-style temporal crossfades) | A new creative axis (a region cycling through styles over time) and a cheap form: N styles morph in time through 2 slots instead of N | yes | cubiq: "Added scheduled weights. Useful for animations" (2024-04-12), refactor "mostly useful for AnimateDiff" (2024-04-27) | in the vendored pack | GPL-3.0 | low (opt-in mode) | S–M | [cubiq README mirror w/ changelog](https://huggingface.co/spaces/Freak-ppa/ioatol/blob/18253e44ca84e0ce5a9c77bf15b2733b39f89232/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus/README.md) |
| 7 | **ControlNet v1.1 Shuffle** as a colour/texture carrier | SD1.5 ControlNet trained on shuffled-patch images; feed a per-frame "region collage" (style i shuffled inside mask i) | Pins each region's palette and local texture spatially in one ControlNet call for any number of styles | yes | Shuffle borrows "palette, local texture, and visual character" without the edges ([Runware docs](https://runware.ai/docs/models/controlnet-preprocess-shuffle.md)) | 2023, stable | CreativeML OpenRAIL-M | medium–high | M | [HF control_v11e_sd15_shuffle](https://huggingface.co/lllyasviel/control_v11e_sd15_shuffle) |
| 8 | **IP-Adapter-Instruct (SD1.5)** | IP-Adapter variant whose query transformer also takes an instruction ("style", "colour", "composition", "everything") | The "colour" and "style" instructions could separate palette from structure without layer hacks | yes (`ip-adapter-instruct-sd15.bin`, 352 MB) | "minimal loss in quality compared to dedicated per-task models" ([arXiv 2408.03209](https://arxiv.org/abs/2408.03209)), no numbers vs IP-Adapter | 212★, last push 2024-08, **no ComfyUI node**, no diffusers integration | Apache-2.0 | medium | L | [GitHub](https://github.com/unity-research/IP-Adapter-Instruct), [HF](https://huggingface.co/CiaraRowles/IP-Adapter-Instruct) |

Verified by WebFetch on 2026-10-21: the h94 model tree, the cubiq repo + README, InstantStyle repo + its SD1.5
script, the diffusers IP-Adapter docs and attention-processor source, ACN repo, IP-Adapter-Instruct GitHub + HF tree,
the ControlNet shuffle card, the diffusers community README, arXiv 2404.02733 / 2408.03209. Repo stars and push dates
come from `gh api` the same day. **Not verified:** the Civitai page of ipiv's original Morph workflow (Civitai
returned 403), and the Runware shuffle doc (search snippet only).

---

## 2. Top candidates in detail

### 0. Maintenance status of ComfyUI_IPAdapter_plus (context for everything below)

- Cubiq put the repo in **"maintenance only" mode on 2025-04-14** ("I do not use ComfyUI as my main way to interact
  with Gen AI anymore"). Last push 2025-04-14. Not archived. 6.1k★, 481 forks, GPL-3.0
  ([repo](https://github.com/cubiq/ComfyUI_IPAdapter_plus)). The HEAD sha is `a0f451a5113c…`, **exactly our vendored pin**,
  so no upstream bump exists to chase.
- No fork took over. The only named one, `chflame163/ComfyUI_IPAdapter_plus_V2` (56★), was last pushed 2024-09
  and only adds weight-scheduling nodes. `huchenlei/comfyui_ipadapter_plus` was last pushed 2024-03.
- Consequence: not a risk for us. The lab vendors the code, and the native port reimplements this step anyway
  (`docs/TODO/comfyui-exit.md` phase 2f). Any fix we need, we own.

### 2.1 Skip empty slots (#1)

**What.** `pipeline.py` step 7 loops `for i in range(MAX_STYLE_SLOTS)` (6). Slots `i ≥ n_styles` get
`styles[n_styles-1]` and `style_masks[i]`, which should be all-zero (verify first; the masks come from
`MaskFromRGB_KMeans(n_color_clusters=n_styles)`). Loop `range(n_styles)` instead.

**Why it is bit-exact.** In `ipadapter_attention` the slot returns `out_ip * mask`. With an all-zero mask that is
exactly 0 (barring inf/NaN in fp16), and `Attn2Replace` does `out = out + callback(...)`, so adding 0 leaves `out`
unchanged bit for bit. The CLIP encode of each slot's image is independent, so no other state changes either.
This is a refactor gate, not an experiment: `lab.py::parity` must stay pixel-identical. Note that the quick suite
mostly runs with several styles, so pick or add a case with 1–2 styles to see the time saved.

**Cost of one slot (why the win is real but modest).** Per cross-attention layer, per call, each slot does:
`to_k_ip`/`to_v_ip` on the constant 16-token embeds (recomputed every call, tiny FLOPs); SDPA of N queries
against 16 keys (tiny FLOPs, but it reads q and writes an N×C output); `× weight`; a bilinear mask resize;
`mask.view(...).repeat(1, 1, C)`, which **materialises an N×C tensor**; `out_ip * mask`; then `out + …`. So
each slot makes about 5 activation-sized memory passes per layer. Example: q1 is 768×448, which gives 5376 tokens at
C = 320 at the top level. A 16-frame window × 2 (CFG) is 32 images, so one such tensor is about 110 MB in fp16.
Summed over 16 layers, that is roughly 10 GB of traffic per slot per UNet call, about 60 GB for six slots, or ≈ 30 ms at
~1.8 TB/s, plus about 2,000 small kernel launches. The UNet + motion-module call for that batch is roughly 1 s, so
**≈ 3–8 % of sampling, unmeasured**. Measure before claiming anything: run `torch.profiler` around one sampling
step with 6 slots vs 1, or just compare `stage_s["sample"]` between a 1-style render with 6 slots and the same render
with 1 slot.

### 2.2 Fused multi-style masked attention (#2), the native-port design

**Today (ComfyUI).** `Attn2Replace.__call__` runs the text cross-attention once, then loops over the six
callbacks. Each one is a separate `optimized_attention(q, ip_k_s, ip_v_s)` followed by its own mask multiply.
`IPAdapterRegionalConditioning` / `IPAdapterCombineParams` / `IPAdapterFromParams` are **only graph sugar**: they
build a params list that `IPAdapterAdvanced.apply_ipadapter` still turns into one `ipadapter_execute` per image
(vendored `IPAdapterPlus.py` ≈ line 820). Nothing in the pack fuses slots.

**diffusers.** `IPAdapterAttnProcessor2_0` also loops `for i in range(current_num_images)` with one SDPA per
image ([source](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py)).
Its masks come from `IPAdapterMaskProcessor` and are **static**: shape `[1, num_images, H, W]`, the same for every
frame. It downsamples them **bicubic** (`IPAdapterMaskProcessor.downsample`), while ComfyUI uses **bilinear**,
which is a parity trap. It also has no AnimateDiff context-window slicing of per-frame masks
([docs](https://huggingface.co/docs/diffusers/main/en/using-diffusers/ip_adapter#masking)). So the native port needs a
custom processor whatever we decide, and it might as well be the fused one.

**The fused op.** Each slot contributes `w · m_s ⊙ softmax(q K_sᵀ/√d) V_s`, where m_s is a per-token mask and
`V only` means a scalar × output. A per-token scale of one slot's output can be folded into that slot's attention
probabilities:

```python
# q: [B,h,N,d]; K,V: [B,h,S*16,d] (all styles' tokens, projected ONCE per render, cond/uncond stacked)
# m: [B,N,S] per-frame masks already resized + context-window-sliced
p = (q @ K.transpose(-1, -2) * d**-0.5).view(B, h, N, S, 16).softmax(-1)   # per-style softmax
p = p * (w * m)[:, None, :, :, None]                                       # fold masks + weight in
out_ip = p.view(B, h, N, S * 16) @ V                                       # ONE matmul for all styles
```

This produces one output tensor instead of S, uses no N×C mask materialisation, and computes the K/V projections
once per render. The score tensor is small (`B·h·N·S·16`, ≈ 260 MB at q1, so tile over N at 1280 px).
`torch.compile` can fuse softmax × mask. It is exactly the same math in exact arithmetic, but not bit-identical,
so judge it with `ab` on the quick suite (first-pass SSIM should be ≈ 1.0 with no visible change), not with parity.
Slots with an all-zero mask in the current window can be dropped from K/V on the fly, which subsumes #1. Per-frame
masks and per-frame embeds (#6) both fit: m and K/V just gain a frame index.

### 2.3 Layer-targeted weight types / InstantStyle on SD1.5 (#3)

**Block mapping (SD1.5, 16 cross-attention layers; ComfyUI `t_idx` = execution order).**

| `t_idx` | ComfyUI block | diffusers name | resolution (of 1/8 latent) |
|---|---|---|---|
| 0–1 | input 1, 2 | `down_blocks.0.attentions.0/1` | 1× |
| 2–3 | input 4, 5 | `down_blocks.1.attentions.0/1` | ½ |
| 4–5 | input 7, 8 | `down_blocks.2.attentions.0/1` | ¼ |
| 6 | middle 1 | `mid_block` | ⅛ |
| 7–9 | output 3, 4, 5 | `up_blocks.1.attentions.0/1/2` | ¼ |
| 10–12 | output 6, 7, 8 | `up_blocks.2.attentions.0/1/2` | ½ |
| 13–15 | output 9, 10, 11 | `up_blocks.3.attentions.0/1/2` | 1× |

(The patch order comes from `ipadapter_execute`. The diffusers names come from InstantStyle's
[`attn_blocks_sd15.py`](https://github.com/instantX-research/InstantStyle/blob/main/attn_blocks_sd15.py).)

The two "style block" definitions for SD1.5 disagree, which is exactly why this needs an A/B:
- **InstantStyle SD1.5** ([`infer_style_sd15.py`](https://github.com/instantX-research/InstantStyle/blob/main/infer_style_sd15.py)):
  style = `["up_blocks.1"]` (t_idx 7–9); style + layout = `["down_blocks.2", "mid_block", "up_blocks.1"]` (t_idx 4–9).
  The authors' own comments say "experimental, not obvious as SDXL", and their README says "SD1.5 has weaker
  perception and understanding of style information". The SDXL originals are `up_blocks.0.attentions.1` (style) and
  `down_blocks.2.attentions.1` (layout).
- **cubiq SD1.5** (vendored `IPAdapterPlus.py` ≈ line 307): `"style transfer"` = t_idx {0–3, 9–15}, i.e. everything
  **except** the low-res layout blocks 4–8; `"composition"` = {4: 0.25w, 5: w}; `"strong style transfer"` =
  everything except 4–5; `"style transfer precise"` = style transfer, but layers 4–5 get the image as *uncond* to
  cancel layout bleed. Cubiq: precise "works better in SDXL than SD1.5"; "for SD1.5 try to increase the weight a little over 1.0".

**What to try (all via existing args of `IPAdapterAdvanced`, no new weights):**
1. `weight_type="strong style transfer"` at 1.25 (closest to today: drops only the layout pair 4–5).
2. `weight_type="style transfer"` at ≈ 1.25–1.5.
3. InstantStyle-SD1.5: `layer_weights="7:1,8:1,9:1"` (the kwarg exists in `apply_ipadapter`; `IPAdapterMS`
   exposes it in the UI), with the weight raised (fewer layers → weaker effect).
4. Separately: `embeds_scaling="K+mean(V) w/ C penalty"` at today's weight. NODES.md says it "grants good quality at
   high weights (>1.0) without burning", which bears on the 1.25 setting and its saturation.

**Where it slots in.** Pipeline step 7, one kwarg. To expose it to WZRD, add a `style_injection` arg with choices
to `tflab/spec.yaml` (a free minor version bump; rule 8). **A/B:** `lab.py::ab --label ipa-strong-style` on
the quick suite (it touches conditioning, so it needs all 3 renders). Compare sheets, then let Xander rate a few
in Studio. Skipping layers also trims a little of #1's cost. **Caveat:** for abstract textures the
"layout" carried by the style image (blobs, big shapes) is part of the morphing look; removing it may make
regions read flatter or more "wallpaper". That is a taste call, not a bug.

### 2.4 ClipVision Enhancer + noise negative (#4)

- **Enhancer** (`IPAdapterClipVisionEnhancer`, `enhance_tiles` 1–16, `enhance_ratio`; `utils.encode_image_masked`):
  it encodes the full image plus `tiles²` sub-crops and concatenates the hidden states. For a single image with
  `concat` you get more image tokens, at a small attention cost. Cubiq added it 2024-07-17 ("loosely inspired by
  Scaling on Scales") and added batch/animation support on 2024-07-26. It targets exactly what we lack: CLIP sees
  the style image at **224² center-crop** (`clip_preprocess`; the pack even prints a warning for non-square
  images), so micro-texture and off-center content never reach the UNet. Try `enhance_tiles=2, ratio 0.5`.
- **Noise negative** (`IPAdapterNoise`, types fade/dissolve/gaussian/shuffle). Today's uncond for plus models is the
  CLIP encoding of a **black 224² image** (`image_negative` default). With CFG 1.5 the uncond branch matters. Feeding a
  noised copy of the style image as `image_negative` is the trick asomoza ported to diffusers as a community
  script ("can significantly improve the generation quality while preserving the composition"). It costs nothing
  at sampling time.
- **A/B:** two separate `ab` labels on the quick suite. Both are pure step-7 kwargs. Note: `IPAdapterClipVisionEnhancer`
  sits under `ipadapter/dev` and is lightly tested, so check its batch path with masks under AnimateDiff context windows.

### 2.5 Reference ControlNet in the vendored ACN (#5)

- **What.** A1111's `reference_only` / `reference_adain` / `reference_adain+attn`, reimplemented by Kosinkadink in
  ACN (`ACN_ReferencePreprocessor` + `ACN_ReferenceControlNet` / `…Finetune`; vendored files `adv_control/control_reference.py`,
  `nodes_reference.py`). Attn mode runs the noised reference latent through the UNet and appends its self-attention
  K/V to the generation's self-attention. AdaIN mode matches GroupNorm mean/std to the reference. Both carry
  **colour statistics and micro-texture** far more literally than 16 CLIP tokens can. The vendored code has
  effective-mask handling (`get_effective_attn_mask_or_float`) and `sub_idxs` handling for context windows, plus ADE
  `ContextRef` integration.
- **Fit.** Use it as a complement, not a replacement: keep IP-Adapter for the morph, and add a reference unit
  for 1–2 dominant styles at low strength, masked to their region (ACN `mask_optional`). Six reference units would
  be too expensive.
- **Cost (estimate).** Each step adds a reference forward pass (one image, cheap next to a 16-frame window) and
  self-attention with roughly 2× keys at every layer. Expect roughly +15–40 % sampling time per reference unit.
  Measure it.
- **Risk.** It can pull regions toward a literal pastiche of the style photo and fight AnimateDiff's motion. The
  sources found don't establish how it behaves across AnimateDiff's temporal layers. This is a real experiment
  (M effort: new nodes in the graph, a VAE encode of each reference, mask wiring).

### 2.6 Per-frame embeds / weight scheduling (#6)

`IPAdapterBatch` (`unfold_batch=True`) gives each frame its own image embedding. `IPAdapterWeights` builds per-frame weight
curves (linear / ease, `full batch` / `shift batches` / `alternate batches`, plus `weights_invert` and `image_1` / `image_2`
outputs for crossfades). `ipadapter_attention` already slices both by AnimateDiff `sub_idxs`, so it works with
context windows. The ipiv "Morph" lineage that TextureFlow descends from instead drives the morph through attention
masks, one per image (per the [RunComfy description of the Titto13/ipiv workflow](https://www.runcomfy.com/comfyui-workflows/comfyui-img2vid-workflow-for-morphing-animation)),
which is what we do today. So this is less a fix than a **new mode**: "style travel" inside a region, or a
full-frame temporal morph through N styles that costs 2 slots instead of N. Fits the fused op (#2) naturally (K/V
gains a frame index).

---

## 3. Which h94 SD1.5 IP-Adapter suits abstract textures

| Model | Tokens / encoder | Verdict for TextureFlow |
|---|---|---|
| `ip-adapter-plus_sd15` (current; preset "PLUS (high strength)") | 16 tokens from ViT-H **penultimate patch features** (Resampler) | **Keep.** The only variant carrying patch-level (texture/colour-layout) detail; h94: "more similar to the reference image" |
| `ip-adapter_sd15` (base) | 4 tokens from ViT-H pooled `image_embeds` | Less detail, more "semantic gist"; a weaker look. Not an upgrade |
| `ip-adapter_sd15_light` / `light_v11` | same as base, trained "more compatible with text prompt" | Pointless without a prompt |
| `ip-adapter_sd15_vit-G` | 4 tokens from **OpenCLIP bigG** pooled embeds | Base-type (global) adapter; bigG encoder is ≈ 3× the size of ViT-H. At most one curiosity A/B; no plus-vit-G exists for SD1.5 |
| `ip-adapter-plus-face_sd15`, `ip-adapter-full-face_sd15`, all FaceID | face crops / InsightFace | Irrelevant (no faces; the negative removes people) |
| community `ip_plus_composition_sd15` ([ostris](https://huggingface.co/ostris/ip-composition-adapter)) | plus-type, trained for "composition ignoring style and content" | Opposite of what we need; at best a soft shape control (ControlNet already does that) |

All h94 weights date from 2023 (HF commits "about 3 years ago"), Apache-2.0 ([h94/IP-Adapter](https://huggingface.co/h94/IP-Adapter)).
The tencent-ailab repo's last release note is 2024-01-19 (FaceID-Portrait).

---

## 4. Checked and rejected

- **StyleCrafter** ([GitHub](https://github.com/GongyeLiu/StyleCrafter), [arXiv 2312.00330](https://arxiv.org/abs/2312.00330)):
  video style adapter, but built on **VideoCrafter** (320×512), not SD1.5/AnimateDiff. The README says
  "personal/research/non-commercial" despite the Apache tag. The SDXL sibling is image-only.
- **StyleMaster** (CVPR 2025, [GitHub](https://github.com/KwaiVGI/StyleMaster)): video stylization on a Kuaishou DiT
  stack, not SD1.5. No license file.
- **StyleShot** ([GitHub](https://github.com/open-mmlab/StyleShot)): SD1.5, MIT code, community ComfyUI node; trains its
  own style-aware encoder + IP-Adapter. The HF weight card adds a research/non-commercial disclaimer, there is no video
  support, and it shows no head-to-head numbers vs IP-Adapter-plus. Its selling point (abstract/fine styles in text-driven
  generation) doesn't apply without a prompt. Revisit only if #3/#4 disappoint.
- **DEADiff** (CVPR 2024, [GitHub](https://github.com/Tianhao-Qi/DEADiff_code)): SD1.5, Q-Former style/semantic
  disentanglement. The README restricts use to personal/research/non-commercial (the GitHub tag says Apache; it conflicts), and
  disentangling content is not what we need.
- **InstantStyle's feature subtraction** (image embed minus a CLIP *text* embed of the content): needs a content
  description; TextureFlow has no prompt. Only its block-targeting half is useful (#3).
- **InstantStyle-Plus / CSGO / StyleStudio**: SDXL only.
- **B-LoRA** ([GitHub](https://github.com/yardenfren1996/B-LoRA)) and **ZipLoRA** ([arXiv 2311.13600](https://arxiv.org/abs/2311.13600)):
  SDXL-centric and need **per-style LoRA training** (per render = impossible). ZipLoRA's own supplement says SD1.5 stylization is weaker.
- **RB-Modulation** ([GitHub](https://github.com/google/RB-Modulation), archived): Stable Cascade only; optimal-control
  guidance (slow).
- **StyleAligned** ([google/style-aligned](https://github.com/google/style-aligned), archived 2023): SDXL;
  shared attention across a batch plus DDIM inversion of the reference. Sharing attention across the batch would
  fight AnimateDiff's frame batch. Comfy port ([brianfitzgerald](https://github.com/brianfitzgerald/style_aligned_comfy)) replaces the sampler.
- **Visual Style Prompting / StyleKeeper** ([naver-ai](https://github.com/naver-ai/Visual-Style-Prompting), Apache-2.0;
  [ComfyUI node](https://github.com/ExponentialML/ComfyUI_VisualStylePrompting) SD1.5-tested, last push 2024-05):
  *replaces* late self-attention K/V with a reference's, so one reference per frame. Per-region styles would need
  per-region K/V swaps, and it adds a reference UNet branch per step. The Reference ControlNet (#5) covers the same idea
  with mask + context-window support already vendored.
- **Attention Distillation** (CVPR 2025, [GitHub](https://github.com/xugao97/AttentionDistillation), MIT; has SD1.5
  texture synthesis + seamless tiling): **optimises the latent by backprop** of an attention loss during sampling,
  orders of magnitude too slow for 16-frame windows × steps. Interesting only for still seamless textures.
- **StyleTokenizer** (ECCV 2024, [arXiv 2409.02543](https://arxiv.org/abs/2409.02543)): no released weights found
  (only a Style30K dataset mirror).
- **IP-Adapter Tiled** (`IPAdapterTiled`): for non-square references. It runs one `ipadapter_execute` per tile with
  tile masks, which multiplies slot cost and collides with our region masks. Use the Enhancer (#4) instead.
- **IPAdapter Regional Conditioning / CombineParams / FromParams**: graph sugar over the same per-image loop. No
  speed gain (see §2.2).
- **unCLIP / Revision**: SD2.1-unclip and SDXL-only; on SD1.5 the IP-Adapter is the unCLIP equivalent.
- **T2I-Adapter style** (`t2iadapter_style_sd14v1`): SD1.4-era CLIP-token style adapter, superseded by IP-Adapter.
- **Kolors IP-Adapter, Flux IP-Adapters (XLabs, InstantX), SD3.5 SigLIP IP-Adapter, USO/DreamO/OmniStyle**: not
  SD1.5 (and the XLabs Flux weights are non-commercial).
- **SigLIP / DINOv2 image encoders for SD1.5**: none found (HF + web searches 2026-10-21). Training one is a
  research project (would belong to the joint-finetuning track, `docs/TODO/research-roadmap.md`).
- **cubiq `diffusers_ipadapter`** ([GitHub](https://github.com/cubiq/diffusers_ipadapter)): 2023 experiment, abandoned.

---

## 5. Suggested order of work

1. **#1 skip empty slots.** Parity gate on a ≤ 2-style case, then measure the sampling delta. This also yields
   the first real number for "what do IP slots cost".
2. **#3 + #4 knob sweep.** About 6 `ab` labels on the quick suite (strong style transfer, style transfer, InstantStyle
   SD1.5 layers, K+mean(V) scaling, enhancer, noise negative): ≈ 18 renders, ≈ $1. Xander rates the sheets. Winners
   become `spec.yaml` choices, never silent default changes.
3. **#2 fused op** while writing the native IP-Adapter processor (comfyui-exit phase 2f). Validate with `ab`
   (SSIM ≈ 1) and profile it.
4. **#5 Reference ControlNet**, only if Xander wants more literal colour/texture fidelity after step 2.

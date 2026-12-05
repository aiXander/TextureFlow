# 05 — SD1.5 base checkpoints, LoRAs, embeddings and VAEs for abstract AnimateDiff texture loops

Research pass of 2026-10-21 (agent-facing, self-contained). Scope: drop-in SD1.5 weights that change the
*rendering prior* of TextureFlow (checkpoint, add-on LoRAs, the negative embedding, the VAE). Few-step
distillation, samplers, motion modules and IP-Adapter variants belong to other research files and are only
touched where they constrain this topic.

## TL;DR

- **The SD1.5 checkpoint ecosystem is frozen.** Civitai's 2025–2026 SD1.5 uploads are almost all photoreal
  portrait merges with a few hundred downloads. The checkpoints that matter are still the 2023–24 classics,
  and two of them (Juggernaut Reborn, DreamShaper 8) are exactly what ipiv's morph lineage and most
  AnimateDiff+IP-Adapter workflows use. Swapping the default checkpoint is a lateral move, not an upgrade.
- **The highest-value, lowest-risk lever for WZRD is *darkness*.** SD1.5 (eps-prediction, non-zero terminal
  SNR) is pulled toward mid-grey ([Lin et al. 2023](https://arxiv.org/abs/2305.08891),
  [Crosslabs offset-noise post](https://www.crosslabs.org/blog/diffusion-with-offset-noise)), which in additive
  projection means a grey veil of light everywhere. Noise-offset-trained LoRAs and the "Darker" Dark Sushi
  variant fix this as drop-ins with zero speed cost (LoRAs can be fused into the UNet at load).
- **Sliders as spec knobs:** exposure / contrast / detail LoRAs are prompt-free weight deltas with a signed
  strength. They map naturally onto new WZRD-facing args (e.g. `exposure`, `detail`) under the
  breaking-change rule (adding an arg = minor bump).
- **VAE is a cheap, measurable A/B.** Fingerprinting the baked VAEs (decoder `conv_out.bias` read via HTTP
  range requests, see below) shows Juggernaut Reborn bakes **vae-ft-mse-840000**, Protogen v2.2 bakes
  ≈ the **original SD1.5 VAE** (softer, less saturated), Dark Sushi 2.25D bakes a non-standard VAE.
  An explicit VAE per checkpoint (ft-MSE, or Blessed2 for contrast) is a one-node change.

## 1. Ranked shortlist

"Rent" below = Civitai's *"use on other generation services"* permission (the one a paid Modal endpoint
needs); "Image" = sell generated images; "Sell" = sell the model itself. Civitai web pages return HTTP 403 to
fetchers; every Civitai entry here was verified through the public API `https://civitai.com/api/v1/models/<id>`
on 2026-10-21 (downloads/thumbs-up as of that date).

| # | Name | What it is | Why it might help TextureFlow | SD1.5? | Speed / quality claim (source) | Maturity | License | Risk to the look | Effort | Links |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Noise-offset / exposure LoRA pack** — Light Control–Exposure (slider), Theovercomer8 Contrast Fix, epi_noiseoffset v2, hotaru Contrast control | LoRAs trained with (multi-res) offset noise → model can make true blacks / low-key images | Blacks = no light in additive projection; removes the grey veil without touching motion or styles | yes | Exposure slider: "about at −5, all it left is pure black" (Civitai 144416); to8contrast: "high-contrast, low-key images that SD just wasn't capable of creating" (Civitai 8765) | 2023, stable. epi_noiseoffset 230k dl / 13k 👍; to8contrast 74k dl; Exposure 7.4k dl; ComfyUI `LoraLoader` (already used); diffusers `load_lora_weights` + `fuse_lora` | Exposure: Image+RentCivit ⚠; epi_noiseoffset: Image+RentCivit ⚠; **to8contrast: all incl. Sell ✅**; **hotaru contrast: Image+Rent ✅** | low at moderate weight; strong weights crush colour and shift composition | S | [Exposure](https://civitai.com/models/144416) · [to8contrast](https://civitai.com/models/8765) · [epi_noiseoffset](https://civitai.com/models/13941) · [hotaru contrast](https://civitai.com/models/211462) |
| 2 | **Dark Sushi Mix "Darker" variant** | The same Dark Sushi model page's earlier variant with a noise-offset LoRA merged in | Same look family as the existing `darkSushiMixMix_225D` choice but darker by construction; author notes 2.25D "isn't dark at all any more — add noiseoffset yourself" | yes | author: darker version "generates darker images than the brighter version, stronger light and shadow" (Civitai 24779, translated) | 2023-03; model 215k dl / 20k 👍 | Image+RentCivit+Rent ✅ | low (same family) | S | [Dark Sushi Mix](https://civitai.com/models/24779) (versions "Darker" / "Darker Pruned") |
| 3 | **Explicit VAE per checkpoint** — vae-ft-mse-840000, Blessed2, kl-f8-anime2 | Decoder swaps in the same latent space | Protogen/Dark Sushi decode with softer/odd baked VAEs; ft-MSE is crisper, Blessed2 is a "contrast version" of the NAI/anime VAE | yes | ft-MSE: decoder-only finetune, drop-in ([HF](https://huggingface.co/stabilityai/sd-vae-ft-mse-original)); Blessed: "contrast version of the regular nai/any vae" ([HF](https://huggingface.co/NoCrypt/blessed_vae)) | 2022–23, universal; ComfyUI `VAELoader`; diffusers `AutoencoderKL` | ft-MSE MIT ✅; kl-f8-anime2 all ✅ (Civitai 23906); Blessed: no license stated ⚠ | low–medium (colour/contrast shift, no motion change) | S | [ft-MSE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original) · [Blessed](https://huggingface.co/NoCrypt/blessed_vae) · [kl-f8-anime2](https://civitai.com/models/23906) |
| 4 | **Detail sliders** — Detail Slider v4, Detail Tweaker (add_detail) | Signed LoRA: + more micro-detail, − smoother/painterly | A `detail` knob: negative = dreamier, more "old SD1.5" painterly; positive = more texture for 1920 px walls | yes | Detail Tweaker: "enhancing/diminishing detail while keeping the overall style", ±2 (Civitai 58390); Detail Slider ±5 (Civitai 153562) | 2023; add_detail 583k dl / 34k 👍 (most-used SD1.5 LoRA); Detail Slider 44k dl | **Detail Slider: Image+Rent ✅**; Detail Tweaker: no Civitai permissions and no HF license ⚠ | low (it *is* a dial; at 0 = today) | S | [Detail Slider](https://civitai.com/models/153562) · [Detail Tweaker](https://civitai.com/models/58390) / [HF](https://huggingface.co/OedoSoldier/detail-tweaker-lora) |
| 5 | **Psychedelic Fluids LoRA** | Style LoRA trained *only* on fluid-art images | A prompt-free abstract "flavour" that pushes every style toward liquid/marbled flow — on-brand for VJ textures | yes | author: "very good at creating an infinite variety of such images and doesn't really need any special prompting" (Civitai 107895) | 2023-07; 2.2k dl / 252 👍 (small) | Image+RentCivit+Rent ✅ | medium–high: homogenises output toward fluid art, competes with IP-Adapter styles | S | [Psychedelic Fluids](https://civitai.com/models/107895) |
| 6 | **Alternative base checkpoints** — DreamShaper 8, CyberRealistic Final, epiCRealism (pure Evolution V5 / Natural Sin) | Mainstream SD1.5 merges | DreamShaper 8 = the default checkpoint of countless AnimateDiff+IP-Adapter workflows, painterly-fantasy; CyberRealistic = the only big SD1.5 checkpoint still updated (Final, 2026-02) and the most permissive licence; epiCRealism = AnimateLCM's own diffusers demo base, one version has "build-in undestructible noise offset" | yes | no formal evals; community default status ([AnimateLCM card](https://huggingface.co/wangfuyun/AnimateLCM) uses `emilianJR/epiCRealism`) | DreamShaper 1.69M dl / 58k 👍 (2023-07); CyberRealistic 647k dl, v6→Final 2024-09…2026-02; epiCRealism 901k dl (2023-08) | DreamShaper Image+Rent ✅ (HF OpenRAIL-M); **CyberRealistic all incl. Sell ✅**; epiCRealism Image+Rent ✅ | medium: changes the rendering vocabulary under every style; CyberRealistic/epiCRealism ≈ Juggernaut's lineage (Juggernaut Reborn literally merges epiCRealism) | S | [DreamShaper](https://civitai.com/models/4384) · [CyberRealistic](https://civitai.com/models/15003) · [epiCRealism](https://civitai.com/models/25694) |
| 7 | **A (fixed or optional) positive prompt** | No new weights: put text in the empty positive slot | At CFG 1.5 the text branch is live; "dark background, glowing, luminous, high contrast, abstract" is the cheapest darkness/glow nudge, and it unlocks trigger-word LoRAs (#5, fractal/glitch LoRAs) | yes | none (hypothesis) | n/a | n/a | low at short prompts (IP-Adapter at 1.25 dominates) | S | — |
| 8 | **Negative-embedding swap** — FastNegativeV2 / EasyNegative / none | Replace `NEG_EMBED_STABLE_YOGI_V3` | At CFG 1.5 the negative only carries −0.5× weight, so the visual cost is likely tiny — must be checked | yes | none published at low CFG | 2023; EasyNegative 760k dl, FastNegativeV2 243k dl | **EasyNegative all incl. Sell ✅; FastNegativeV2 Image+Rent ✅**; Yogi V3 Image+RentCivit, no derivatives ⚠ | low (but *not* pixel-neutral) | S | [FastNegativeV2](https://civitai.com/models/71961) · [EasyNegative](https://civitai.com/models/7808) · [Yogi (current)](https://civitai.com/models/177792) |
| 9 | **Preference LoRAs** — SPO-SD1.5 LoRA, DPO-SD1.5 LoRA | Human-preference (Pick-a-Pic) finetunes of base SD1.5 extracted as LoRA | Possible global aesthetic/contrast lift on any merge | yes | SPO: "significant improvements in aesthetics" over DPO ([arXiv 2406.04314](https://arxiv.org/abs/2406.04314)); DPO ([arXiv 2311.12908](https://arxiv.org/abs/2311.12908)) | SPO LoRA 2024-06/12; DPO LoRA 18k dl | SPO Apache-2.0 ✅; DPO LoRA OpenRAIL++ / Civitai all ✅ | **high**: optimised for "pretty, prompt-faithful" — the opposite of weird morphing | S | [SPO LoRA](https://huggingface.co/SPO-Diffusion-Models/SPO-SD-v1-5_4k-p_10ep_LoRA) · [DPO LoRA](https://civitai.com/models/242825) |
| 10 | **Seamless spatial tiling (circular padding)** | Patch UNet + VAE convs to circular padding | Textures that wrap around cylinders/columns or tile across walls without a seam | yes | replicates A1111 "Tiling", X/Y independently ([repo](https://github.com/spinagon/ComfyUI-seamless-tiling)) | ComfyUI node pack (GPL-3.0); in plain PyTorch it's `conv.padding_mode = "circular"` | GPL-3.0 node (reimplementing is trivial) | low; **untested with AnimateDiff, ControlNet and IP-Adapter masks** | M | [ComfyUI-seamless-tiling](https://github.com/spinagon/ComfyUI-seamless-tiling) |
| 11 | **TAESDV** (tiny temporal decoder for SD1 latents) | Tiny AE decoding latent *sequences*, "much smoother results" than per-frame TAESD | Near-free preview decode for WZRD (instant drafts), maybe less frame flicker | yes (SD1/SD2/SVD) | author claims, GIFs only; TAESD "tends to fudge fine details" ([taesd](https://github.com/madebyollin/taesd)) | small repo, AnimateLCM demo notebook; no ComfyUI node mentioned | MIT ✅ | high for finals (detail loss), none for previews | M | [taesdv](https://github.com/madebyollin/taesdv) |

## 2. Top candidates in detail

### 2.1 Darkness: noise-offset / exposure LoRAs (rank 1) and Dark Sushi "Darker" (rank 2)

**What / why.** SD1.5's schedule never reaches zero SNR, so the image's mean brightness is mostly inherited
from the starting noise and stays near 0.5 ([Lin et al., arXiv 2305.08891](https://arxiv.org/abs/2305.08891);
[Guttenberg, offset noise, 2023-01](https://www.crosslabs.org/blog/diffusion-with-offset-noise): the global
component "changes about a factor of 100 slower" than high frequencies). For WZRD's additive projection a
mid-grey floor is projected light everywhere. Offset-noise fine-tunes teach the UNet to move the global mean;
they ship as small LoRAs:

| LoRA | Weight range | Prompt needed? | Licence (Rent?) | Notes |
|---|---|---|---|---|
| [Light Control – Exposure v2.0_noiseoffset](https://civitai.com/models/144416) (`exposure_control_v10.safetensors`, 36 KB) | −5…+5; "about at −5, all it left is pure black" | no (slider) | Image+RentCivit ⚠ | best *knob*: signed, continuous; trained with multi-res noise offset |
| [Theovercomer8's Contrast Fix SD1.5](https://civitai.com/models/8765) (`to8contrast-1-5.safetensors`) | ~0.3–1 | trained with trigger `to8contrast style`; works partially without | all incl. Sell ✅ | trained on 44 low-key photos with offset noise |
| [epi_noiseoffset v2](https://civitai.com/models/13941) | low–mid; author: "works better with dark studio, low key…" keywords | no | Image+RentCivit ⚠ | the most-used one (230k dl) |
| [LowRA](https://civitai.com/models/221845) (XpucT, re-upload) | 0.5–0.6 | no | RentCivit only ⚠ | re-upload by a third party — provenance unclear |
| [hotaru Contrast control](https://civitai.com/models/211462) | ± (≈1–2) | "No extra prompts are necessary" | Image+Rent ✅ | plain contrast, not mean-brightness; pairs with to8contrast |
| [NextMeal Contrast Control SD15](https://civitai.com/models/155496) | −5…+5 | no | Image+RentCivit ⚠ | sibling of the Exposure slider |

**Dark Sushi "Darker".** The Dark Sushi Mix page (model 24779) holds `darkSushiMixMix_darker(Pruned)`,
which per the author "added the noiseoffset LoRA" and renders darker with stronger light/shadow; the
2.25D version TextureFlow ships is, in the author's words, "not dark at all any more". Same licence as today
(Image+Rent ✅). It is a new `base_model` choice, i.e. a spec addition (minor bump), not a replacement.

**Where it slots in.** Step 6 of `tflab/pipeline.py` ("Base model + LCM LoRA + prompts"): one more
`LoraLoader` after the AnimateLCM LoRA (`node("LoraLoader", model=model, clip=clip, lora_name=…,
strength_model=w, strength_clip=w)`). Natively: `pipe.load_lora_weights(...)` then `fuse_lora(lora_scale=w)` —
zero per-step cost. A constant-weight LoRA can also be pre-merged into the checkpoint file
("TextureFlow house checkpoint") once the weight is settled. A WZRD-facing `exposure` arg (float, 0 = off)
mapping to the slider weight is the natural product surface (spec rule 8: adding an arg is a minor bump).

**How to A/B.** New weights go into a lab-owned volume (`textureflow-lab-loras`; never write
`textureflow-models`). Use `lab.py::ab --only q2 --label exposure-m2`: q2 (`q2_regions_scribble`) is a
full-denoise render, whereas q1 is img2img at denoise 0.8 and inherits the photo's brightness, hiding the
effect. Report, besides SSIM vs baseline (it *should* move): mean luma and % of pixels with luma < 16 on
`first_pass_video`, per weight (e.g. Exposure −1, −2, −3; to8contrast 0.5, 1.0). Then one q1 render to see
the img2img path. Cost ≈ $0.05/render.

**Caveats.** All are 2023 LoRAs trained on SD1.5-family merges at CFG ≈ 7 and 20–30 steps; with AnimateLCM
at CFG 1.5 and 8 LCM steps the effective strength will differ — sweep the weight. Strong offset LoRAs also
desaturate or "brown" images and can shift composition. They do not change motion. Licence: for the paid
endpoint prefer to8contrast + hotaru contrast (both permit Rent) unless Xander is fine with the
RentCivit-only ones for personal VJ work.

### 2.2 Explicit VAE per checkpoint (rank 3)

**Evidence (measured here).** Reading only the safetensors header plus the 3-float tensor
`first_stage_model.decoder.conv_out.bias` via HTTP range requests:

| Weights | decoder.conv_out.bias | Matches |
|---|---|---|
| vae-ft-mse-840000 (Stability) | 0.01575, −0.02031, −0.04636 | — |
| SD1.5 original VAE | 0.00515, −0.02764, −0.04382 | — |
| **juggernaut_reborn** | 0.016, −0.020, −0.046 | **= ft-MSE** |
| **Protogen_V2.2** | 0.00607, −0.02700, −0.04403 | **≈ original SD1.5 VAE** (slightly perturbed) |
| **darkSushiMixMix_225D** | 0.0183, −0.0185, −0.0412 | neither (some anime/merged VAE; the author recommends ft-MSE) |

So Juggernaut is already on the best general VAE. Protogen decodes with the original VAE, which is known for
softer, less saturated decodes. Dark Sushi's baked VAE is unknown and its author recommends ft-MSE.

**Where it slots in.** Step 6: `vae = node("VAELoader", vae_name=…)[0]` replacing the checkpoint's `vae`
(used by the img2img VAEEncode, VAEDecode and the upscale pass). Natively: `AutoencoderKL.from_single_file`.
Encoder and decoder share the SD latent space, so it is a true drop-in (no UNet change).

**How to A/B.** It only matters on the non-default checkpoints, which the quick suite doesn't render, so add
two one-off cases (Protogen + ft-MSE, Dark Sushi + ft-MSE and + Blessed2) and use `lab.py::run`.
Compare sheets and mean signed per-channel difference, not SSIM (the debugging priors on re-encode noise
apply). Candidate VAEs: [ft-MSE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original) (MIT),
[kl-f8-anime2](https://civitai.com/models/23906) (more saturated), [Blessed2](https://huggingface.co/NoCrypt/blessed_vae)
(more contrast; no licence stated ⚠), [ClearVAE](https://civitai.com/models/22354) (sharp merge; a
RealCartoon author reports it "would mess up from time to time"). The
[Tone Range Compressor VAE](https://civitai.com/models/87271) that older Juggernaut versions baked is the
*opposite* of what projection needs (soft contrast) — avoid.

### 2.3 Detail sliders (rank 4)

[Detail Tweaker](https://civitai.com/models/58390) is the most-downloaded SD1.5 LoRA (583k) and is
style-preserving: positive weight adds micro-detail, negative weight smooths (Realistic Vision's author even
recommends it at negative weight to *remove* contrast). Negative weight is interesting for keeping the
"dreamy, painterly" look at 1920 px; positive for brick/foliage-like surface textures. Its licence is
undefined (no Civitai permissions, empty HF card) — use [Detail Slider v4](https://civitai.com/models/153562)
(13 KB, ±5, Image+Rent ✅) if this becomes a product knob. Slots in exactly like 2.1; A/B on q1 (detail shows
on img2img too) with weights −1, +1, +2; judge on the sheet and on the latent-upscale case (q3) where detail
gets amplified.

### 2.4 Psychedelic Fluids (rank 5)

A style LoRA "trained solely on images of fluid art" that "doesn't really need any special prompting"
([Civitai 107895](https://civitai.com/models/107895), 2023-07, 2.2k dl, Rent ✅). Of the ~60 abstract,
psychedelic, fractal, glitch, ink and smoke LoRAs checked, it is the only one that is prompt-free *and*
on-theme; the rest need trigger words (see rejects) and are therefore inert with TextureFlow's empty
prompt unless #7 lands. Treat it as an optional "flavour" (`fluid_flavour` weight, default 0) rather than a
default, since it pulls every IP-Adapter style toward marbled fluid art. A/B on q2 at 0.3 / 0.6.

### 2.5 Alternative base checkpoints (rank 6)

Context: Civitai's SD1.5 checkpoint listings (sorted by downloads and rating, period = year, plus
`abstract` / `psychedelic` / `surreal` / `fractal` queries) show no 2025–2026 release worth testing for abstract
textures. The useful set is unchanged since 2024:

- **DreamShaper 8** ([Civitai 4384](https://civitai.com/models/4384), [HF](https://huggingface.co/Lykon/dreamshaper-8),
  1.69M dl, CreativeML OpenRAIL-M, Image+Rent ✅): painterly-fantasy generalist, the default in many
  AnimateDiff+IP-Adapter graphs. Most likely to stay "SD1.5-weird" while differing from Juggernaut.
- **CyberRealistic Final** ([Civitai 15003](https://civitai.com/models/15003), 2026-02-11, 647k dl, all
  permissions incl. Sell ✅): the only large SD1.5 checkpoint still being iterated (v6 2024-09 → v9 2025-06 →
  Final 2026-02). Photoreal; a modern alternative to Juggernaut with a cleaner licence (Juggernaut requires
  credit, no Sell).
- **epiCRealism** ([Civitai 25694](https://civitai.com/models/25694), 901k dl, Image+Rent ✅): what the
  AnimateLCM model card itself pairs the motion module with (`emilianJR/epiCRealism`,
  [card](https://huggingface.co/wangfuyun/AnimateLCM)); one version advertises "build-in undestructible noise
  offset". Juggernaut Reborn already merges it, so expect a close look.
- Honourable mentions (licence ✅ but less relevant): AbsoluteReality 1.8.1 (Lykon), Photon v1,
  RealCartoon3D V18 (2025-02, still updated), Lyriel v1.6 (all permissions).

**Where it slots in.** `base_model` choices in `tflab/spec.yaml` (minor bump) + `models.json` entry. **How
to A/B:** a lab case per checkpoint with q2's args, `lab.py::run`; sheet side by side. Expect a *different*,
not a better, render; Xander's 0–9 ratings in `library.db` are the only real judge.

### 2.6 A positive prompt (rank 7) and the negative embedding (rank 8)

At CFG 1.5 the sampler output is `uncond + 1.5·(cond − uncond)`: the positive (today the empty string +
IP-Adapter image tokens) and the negative (text negative + Yogi embedding + IP-Adapter's uncond image
tokens) are both live, but the negative only carries an effective −0.5× push. Two cheap experiments:

1. **Positive prompt**: a fixed suffix such as `"abstract, dark background, glowing, luminous, high contrast"`
   (q2, `--label posprompt-dark`), and later an optional `prompt` arg. This also unlocks trigger-word
   LoRAs. [ELLA](https://github.com/TencentQQGYLab/ELLA) (LLM text encoder for SD1.5, Apache-2.0, 2024-04,
   ComfyUI node) only becomes relevant *after* a prompt exists, and its README warns that community
   checkpoints relying on CLIP lose style under ELLA — keep it parked.
2. **Negative embedding**: render q1+q2 with (a) Yogi V3 (baseline), (b) none, (c)
   [FastNegativeV2](https://civitai.com/models/71961), (d) [EasyNegative](https://civitai.com/models/7808).
   If (b)/(c) are indistinguishable on the sheet, switch (one embedding less to ship).

### 2.7 Seamless spatial tiling (rank 10) and TAESDV (rank 11)

- **Circular padding** makes each frame tile in X and/or Y (A1111's "Tiling";
  [spinagon/ComfyUI-seamless-tiling](https://github.com/spinagon/ComfyUI-seamless-tiling), GPL-3.0 — in the
  native port it is ~10 lines setting `padding_mode="circular"` on UNet, ControlNet and VAE convs). Useful
  for textures wrapped around columns or repeated across a wall. The motion module is temporal attention and
  unaffected; ControlNet must also be patched or the seam reappears in the control residuals; IP-Adapter masks
  must themselves tile. Not verified with AnimateDiff anywhere — a lab case is required.
- **[TAESDV](https://github.com/madebyollin/taesdv)** (MIT): tiny temporal decoder for SD1 latents. Not for
  finals (TAESD "tends to fudge fine details", [taesd README](https://github.com/madebyollin/taesd)), but a
  near-free decode for a WZRD "draft" mode. Decode-speed work belongs to the speed research.

## 3. Checked and rejected

- **v-prediction / zero-terminal-SNR SD1.5 merges** (e.g. [ColorSplash v0.2.0, 2026-08](https://civitai.com/models/971926), 895 dl):
  they solve darkness at the root, but AnimateLCM's motion module and t2v LoRA are eps-prediction; they need
  CFG 4–12 and 20+ steps, are anime-focused and the author calls them "highly unstable and experimental".
- **SDXS-1B** ([AiArtLab](https://huggingface.co/AiArtLab/sdxs-1b), 2026-04 alpha): an "SD1.5-like" 1.6B UNet with
  a 32-channel VAE and a Qwen text encoder — none of the SD1.5 LoRA/ControlNet/AnimateDiff/IP-Adapter stack transfers.
- **Ostris' SD1.5 + Flux 16-channel VAE / T5 experiments** ([16ch-VAE-Adapters](https://huggingface.co/ostris/16ch-VAE-Adapters), empty
  card; [X, 2025-06](https://x.com/ostrisai/status/1935312720980754695)): the author reports SD1 "stuck at this quality", no usable release.
  ComfyUI never added 16-ch SD1.5 support ([issue #7256](https://github.com/Comfy-Org/ComfyUI/issues/7256)).
- **EQ-VAE / REPA-E end-to-end VAEs** ([arXiv 2504.10483](https://arxiv.org/abs/2504.10483)): they change the latent space, so the UNet would
  need retraining; they target DiTs.
- **OpenAI Consistency Decoder** ([HF](https://huggingface.co/openai/consistency-decoder), MIT, 0.7B): a diffusion decoder
  run per frame, far slower than the VAE; its gains are on text, faces and straight lines, not abstract textures.
- **LCM/Hyper/TCD-baked checkpoints** (DreamShaper 8 LCM, AbsoluteReality LCM, Realistic Vision 5.1 Hyper): they would double-distil
  on top of the AnimateLCM t2v LoRA. This is a few-step question for the speed research, not a checkpoint swap.
- **Official Concept Sliders** ([rohitgandikota/sliders](https://github.com/rohitgandikota/sliders)): no SD1.5 slider weights released
  (SDXL only); the Civitai sliders above are the practical SD1.5 form.
- **Niche "abstract/psychedelic" checkpoints** (Nouvis psychedelic 2022, djz Abstract Chaos, Abstract Swirl
  Diffusion, Altira, Jovian Abstract Geometry, Dreamcore×Psychedelia 2025 with 65 dl): small DreamBooths
  on base SD1.5 from 2022–23 with < 4k downloads, below Juggernaut's quality, and mostly no Rent permission.
- **Trigger-word style LoRAs** (Fractal Geometry `ral-frctlgmtry`, Abstract Pattern Style, Abstract Disco Diffusion Look,
  Glitching, Kaleidoscope, Ink splash, Smoke, Neon): inert without a positive prompt. Revisit only if #7 lands; also
  mostly no Rent permission.
- **AWPainting** (licence forbids integrating into services), **AniVerse** (commercial use needs contacting the author,
  RentCivit only), **ToonYou**, **ReV Animated**, **Counterfeit**, **epiCPhotoGasm** (no Rent permission;
  character/portrait focus).
- **Deliberate**: removed from Civitai; the HF repo ([XpucT/Deliberate](https://huggingface.co/XpucT/Deliberate)) states no licence.
- **2025–2026 Civitai SD1.5 releases** (NexBlendMix, BRAVO series, RealFeel, Another Realistic Mix, qchan…): photoreal portrait
  merges with < 2k downloads, irrelevant to abstract textures.
- **Long-CLIP / CLIP-GmP text encoders**: the text side only; with an empty prompt, there is nothing to gain.
- **FLUX Image Upgrader SD1.5 LoRA** ([Civitai 562866](https://civitai.com/models/562866)): marketed as a "contrast fix for low CFG", but its tests
  are photoreal portraits, the SD1.5 version needs a trigger, and it has no Rent permission. A possible
  substitute for to8contrast only if the licence doesn't matter.

## 4. Suggested order of experiments (all ≈ $0.05–0.10 per render)

1. Darkness sweep on q2: Exposure slider −1/−2/−3, to8contrast 0.5/1.0, plus Dark Sushi "Darker" as a case.
   Report mean luma and the near-black fraction.
2. Negative-embedding swap on q1 + q2 (Yogi vs none vs FastNegativeV2) → decide.
3. VAE: Protogen + ft-MSE, Dark Sushi + ft-MSE / Blessed2.
4. Positive-prompt suffix on q2.
5. Detail slider ±1 on q1/q3; Psychedelic Fluids 0.3/0.6 on q2.
6. Only then: DreamShaper 8 / CyberRealistic Final as new `base_model` choices, judged by Xander.

# Shared research brief (for the research agents; written 2026-10-21)

## What TextureFlow is
An SD1.5 video-texture generator used for VJ loops and projection-mapping textures (WZRD: an additive
projection-mapping system that projects animated textures onto physical surfaces/spaces). Input: 1–6 style
images (IP-Adapter, each style conditions its own region via animated masks) + optional shape/control input
(image/GIF/video: logo, photo of the surface, QR, motion clip) via ControlNet, or img2img via `denoise` +
optional diffusion mask (white = animate, black = keep). Output: abstract morphing, SEAMLESSLY LOOPING video.
No text prompt at all (positive prompt is empty; fixed negative). Originally an Eden.art ComfyUI graph
(lineage: ipiv's "morph" AnimateDiff+IPAdapter workflow, 2024). Being ported to native PyTorch/diffusers.

## The exact current stack (all SD1.5)
| Step | Component (exact weights) |
|---|---|
| base model | juggernaut_reborn (default), darkSushiMixMix_225D, protogenV22Anime — SD1.5 checkpoints |
| few-step | AnimateLCM_sd15_t2v_lora (LCM LoRA) + sampler `lcm`, scheduler `sgm_uniform`, cfg 1.5, 8 steps default (4–14), beta schedule "lcm avg(sqrt_linear,linear)" |
| motion | AnimateLCM_sd15_t2v.ckpt motion module via ComfyUI-AnimateDiff-Evolved, motion_scale ≈1.1, looped uniform context windows (16 frames, overlap 5, closed loop), DifferentialDiffusion for the mask, 8 fps diffusion |
| style | IP-Adapter `ip-adapter-plus_sd15` (ViT-H CLIP image encoder), weight 1.25, weight_type linear, 6 chained IPAdapterAdvanced nodes, each under an attention mask; masks = animated RGB bands (concentric circles, stripes, rotating segments…) or k-means of the shape input |
| structure | ControlNet v1.1 SD15: scribble (XDoG), canny, depth (Depth-Anything-V2-Large preprocessor), lineart (AnyLine/MTEED), openpose; plus QRPattern v2 (luminance/QR mode). Strength ≈0.45 |
| negative | text negative + NEG_EMBED_STABLE_YOGI_V3 textual-inversion embedding |
| upscale | optional latent upscale 2nd pass to 1280 px long side (4 steps, denoise 0.38), then RealESRGAN_x2plus → 1920 px |
| loop/interp | append frame 0, RIFE 4.7 ×3 to 24 fps (ComfyUI-Frame-Interpolation), drop duplicate |
| encode | 4 mp4s (h264 / hevc10) via VideoHelperSuite |

Runs on Modal, RTX PRO 6000 (Blackwell, 96 GB). Typical full HD render (15 s, 1920 px) per stage on that GPU:
first-pass sampling 39 s, latent-upscale pass 63 s, ESRGAN 36 s, RIFE ≈7 s (after a recent bump), encode 8 s.
So the two diffusion passes + ESRGAN dominate. CFG 1.5 doubles UNet calls.

## Hard constraints / taste
- **Keep the "old, weird SD1.5 aesthetic"** Xander likes (dreamy, morphing, painterly-abstract AnimateDiff
  look). A cleaner/faster render that loses it is a regression. So: drop-in upgrades for SD1.5 pieces are the
  priority; whole-model replacements are a "bigger swing" category and must be judged against the look.
- Abstract textures, not stories/characters/faces (the negative prompt removes people).
- Must loop seamlessly; must support per-region styles via masks; must accept shape/surface control inputs.
- Projection mapping use: content hugs physical surfaces (shape inputs = photos/renders/masks of the surface).
- Not commercial (Xander's own VJ/art work): licences are no constraint.
- Pipeline is moving from vendored ComfyUI to native PyTorch/diffusers; note both ComfyUI-node and
  diffusers/plain-PyTorch availability. A long-term goal is jointly finetuning the whole stack (distillation
  with today's pipeline as teacher, LoRAs on UNet+motion module, preference data from Xander's 0–9 ratings).

## Output format for each agent
Write ONE markdown file `docs/research/<NN>-<topic>.md` (agents-facing, but self-contained) with:
1. A ranked shortlist table: Name | What it is (1 line) | Why it might help TextureFlow | SD1.5? | Speed/quality
   claim (with source) | Maturity (date, stars/downloads, ComfyUI node? diffusers?) | License | Risk to the look |
   Effort (S/M/L) | Links.
2. Per-candidate short sections for the top ones: what it is, evidence (paper numbers, community reports),
   exactly where it slots into the pipeline (which step, what gets replaced), how to A/B it in the lab, caveats.
3. "Checked and rejected" list with one-line reasons (so nobody re-researches them).
4. Every claim gets a clickable link (paper arXiv, GitHub, HuggingFace, Civitai, Reddit/blog). Verify links
   resolve (WebFetch) for your top picks; mark any you couldn't verify. Note dates: prefer 2024–2026 work and
   say when something is old/superseded/abandoned.
Do NOT edit any code or any file outside your own markdown file.

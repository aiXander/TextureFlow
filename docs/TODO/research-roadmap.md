# Research roadmap

**Status: deferred (Xander, 2026-10-21: "later, not now").** Nothing here is started. The native
port it needs is planned in [comfyui-exit.md](comfyui-exit.md) (N2: phases 1–4; phase 4 = the trainable graph).
**Component-upgrade scan (2026-10-21):** newer/faster alternatives for every pipeline part, ranked, with
links and costs: [../research/00-overview.md](../research/00-overview.md) (Xander's walkthrough + feedback export:
`docs/research/index.html`). Its speed and look candidates feed tracks 1–3 below.

Goals (Xander, 2026-10-21), in order: **speed per render**, **visual quality**, and above all the
**joint-finetuning idea** below; then modernise the pipeline with recent diffusion techniques **while
keeping the "old, weird SD1.5 aesthetic"**. The aesthetic is the constraint every experiment answers to:
a faster or "cleaner" render that loses it is a regression.

Open work first; each track lists its next concrete step.

## 0. Prerequisites (blocking everything below)

- **E0 — eval harness.** Not built. Needs: a fixed eval set (≈ 10–20 cases × 2 seeds spanning styles,
  control inputs, masks, mapping modes; small renders so one sweep is < $1), and per render:
  - speed: `render_s` + `info.stage_s` (already emitted by `texture_flow`);
  - drift from baseline: first-pass SSIM/LPIPS vs the stored baseline render (says *how different*, not better);
  - style fidelity: CLIP/DINO image similarity of each masked region to its style image;
  - temporal stability: flicker (frame-difference energy after optical-flow warping) — the pipeline's
    looped context windows and RIFE both act on this;
  - **Xander's preference**: start from what exists — WZRD's Studio already stores every TextureFlow
    render's exact args + his 0–9 score in `~/WZRD/media/.wzrd/library.db` (read-only; the lab's
    `CLAUDE.md` has the pointers). Re-render high- and low-scored args through the lab for a labelled
    set; add pairwise A/B votes on a small page (an Artifact with a shared db) where scores are thin. Accumulated votes → a small personal reward model (e.g. a linear head on CLIP/DINO
    video features) that agents can optimise against between his spot checks. Generic aesthetic predictors
    (LAION) are likely to *penalise* the weird SD1.5 look, so they are at most a sanity signal.
  - Store baselines (lab at HEAD on the eval set) in a lab-owned Modal volume, not git.
- **E1 — profile.** Run the eval set once and tabulate `stage_s`: which steps dominate at 384², 512², and
  with the 1920² upscale path. Every speed track below should be ranked by this table, not by intuition.

## 1. Speed (no training)

Ranked guesses until E1 replaces them:

- **CFG:** done — production runs cfg 1.0 since batch 1 (2026-10-21), which skips the uncond pass
  ([../research/00-overview.md](../research/00-overview.md) status table).
- **Context-window overlap:** 16-frame windows with overlap 5 evaluate ≈ 1.45× the frames. Views-only context
  (S2) was rejected for window-seam jitter on long clips; smaller overlap untested (same seam risk: judge on
  a 15 s clip's first-pass jerk, `tools/batch_review.py`).
- **IP-Adapter slots:** one per style since `2847c01` (S5); fusing them into one masked attention op is open.
- Kernel-level: `torch.compile` on the UNet, fp16 VAE, channels_last. Already measured, no win: sage
  attention (can't do SD1.5 head dims), SDPA vs xformers, `--fast fp16_accumulation` / `autotune`
  ([benchmarks.md](../reference/benchmarks.md), attention backend).
- VAE decode of every frame: tiled/batched decode, or a tiny decoder (TAESD) for the first pass when the
  upscale pass follows anyway.
- RIFE ×3 to 24 fps: already cut 51 → 6.9 s on the HD case by the pack bump; fp16 / batching / compile
  gave nothing ([benchmarks.md](../reference/benchmarks.md), RIFE pack bump).

## 2. Quality and modernisation (drop-ins first)

Swap one component at a time, keep the SD1.5 UNet (the aesthetic lives there):

- **Few-step motion:** AnimateDiff-Lightning (ByteDance; SD1.5 motion module distilled to 1/2/4/8 steps),
  PCM / Hyper-SD / TCD LoRAs and schedulers vs the current AnimateLCM at 4 steps.
- **Style conditioning:** IP-Adapter applied only to style blocks (InstantStyle-style), different
  weight types, newer SD1.5 IP-Adapter variants; masks per region stay.
- **Structure conditioning:** ControlNet++ / ControlNet-XS / T2I-Adapters (lighter, faster) vs v1.1 ControlNets.
- **Decoding / interpolation / upscale:** better SD1.5 VAE decoders (consistency decoder), newer frame
  interpolators than RIFE 4.7, a video upscaler vs latent-upscale + ESRGAN.
- Bigger swings, later: newer video models only as *teachers* (e.g. distil temporal coherence into the
  motion module) rather than replacing the SD1.5 renderer.

## 3. Joint finetuning of the whole stack (the core idea)

**Idea.** The pipeline chains blocks trained independently against the SD1.5 base (checkpoint, AnimateLCM
LoRA + motion module, IP-Adapter, ControlNets) and never trained *together* under the exact conditions
TextureFlow uses them (masked multi-style IP-Adapter, ControlNet, looped context windows, few-step LCM).
Treat the whole thing as one computation graph and finetune it end to end on a small curated set, so the
pieces fit distributionally → better quality at fewer steps.

**Recommended framing: conditioning-aware distillation, with the current pipeline as teacher.**
- Teacher = today's stack at a higher step count (e.g. LCM 8 steps, or the base checkpoint at 20–30 steps
  with CFG and the same IP-Adapter/ControlNet/motion conditioning). Its outputs *define* the aesthetic,
  so the SD1.5 look is preserved by construction.
- Student = the same stack with trainable LoRAs (UNet, motion module; optionally IP-Adapter projection
  and ControlNet), trained to reach teacher quality in 1–2 steps without CFG. Candidate objectives:
  DMD2 (distribution matching; strong SD1.5 results at 1–4 steps), consistency distillation (what
  AnimateLCM did, but now *with* the conditioning active), adversarial / latent-adversarial distillation.
- The "small curated dataset" then = curated **conditioning inputs** (style-image sets, control clips,
  masks, mapping modes), cheap to make in volume; no target videos needed. A second stage can add
  Xander-rated outputs as a preference signal (Diffusion-DPO or reward-weighted finetuning against E0's
  personal reward model).
- Risks: small data → overfitting (LoRA, low LR, frozen encoders/VAE); teacher errors are learned too;
  context windows make the effective graph long (train on single 16-frame windows first).

**Prerequisite engineering: a trainable graph.** The ComfyUI path can't train as-is: it runs under
`torch.inference_mode`, LoRAs are merged/patched by ModelPatcher, IP-Adapter and AnimateDiff-Evolved inject
through attention/model wrappers, and the sampler loop isn't differentiable by design. Two routes:
1. **Native torch/diffusers port** of `texture_flow` (diffusers has UNet + MotionAdapter/AnimateLCM,
   ControlNet, IP-Adapter with attention masks, LCM schedulers; peft/accelerate for training). Validate it
   against the lab pipeline on the eval set (perceptual parity; pixel parity is not expected — different
   kernels). This is also the long-term home for speed work.
2. Train inside ComfyUI's model objects (they are plain `nn.Module`s; core has LoRA-training nodes) —
   faster to start, but fights the patching/wrapper layers at every step.
Recommendation: route 1, starting with a single-window, single-style, no-ControlNet slice, then add
conditioning back one piece at a time, checking each against the lab pipeline.

**Next step:** E0 + E1, then the native-port slice (route 1, step 1). Training compute needs Xander's
go-ahead (blast-radius rule in `CLAUDE.md`).

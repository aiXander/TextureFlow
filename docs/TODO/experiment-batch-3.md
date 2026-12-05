# Experiment batch 3 — draft proposal (not approved, nothing built)

**Status: deferred by Xander (2026-10-21), nothing built.** The black floor (group D's motivation) is fixed since by
pipeline step 11b auto levels (arg `auto_levels`), which restores the original graph's floor and most of its highlights
([benchmarks.md](../reference/benchmarks.md) "Side effect of cfg 1.0"); group D now only matters if the lost highlight
punch matters. Written by the next-steps scout after batch 1
was adopted and while batch 2 rendered (S4 latent pass size, Q3 ControlNet++ / seg, Q8 ft-mse VAE; all settled or dropped since). Candidate status and
evidence: [../research/00-overview.md](../research/00-overview.md); Xander's review page for this proposal:
[../research/index.html](../research/index.html) (Try / Maybe / Skip per track + markdown export).

## Why these three groups, now

- **Speed is no longer the bottleneck.** HD 15 s case: 156.7 → 99.0 s measured with batch 1's adoptions; S4
  at 1024 px × 3 steps would take it to ≈ 70 s (batch 1's `SPEED/hd/all_speed` upscale pass 17.7 s). At
  RTX PRO 6000 $3.03/h that is ≈ $0.06–0.08 per HD render. The next marginal wins are look and capability.
- **cfg 1.0 lifted the black floor** (measured 2026-10-21 on batch 1 first passes, `docs/reference/benchmarks.md`
  "experiment batch 1"): pixels with luma < 16 went 25.3 → 12.8 % on the HD case and 12.5 → 7.0 % on q2;
  mean luma unchanged. At cfg 1.0 the negative prompt no longer acts at all, so darkness can only come back from
  weights (LoRAs / checkpoint) or from guidance on the early steps. In additive projection that floor is a grey
  veil of light on the wall. This promotes Q1/Q2 (deferred in batch 2) to the top.
- **Everything below is ≤ $2 in total and reuses batch 2's harness** (`lab.py::batch --plan`, the 16:9 7 s cases
  `hd_regions` / `hd_scribble` from `experiments/plan2.py`, the stills viewer). Build as `experiments/plan3.py`
  once batch 2's agent is done with the shared harness files.

## Groups (≈ 27 renders at HD 16:9, 7 s ≈ $1.5–2; ≈ ½–1 day agent time incl. weights)

New weights go into a lab-owned volume `textureflow-lab-loras` (never write `textureflow-models`). Every
group's control = production after batch 1 (+ batch 2's adoptions if they land first; re-baseline).

### D — darkness for additive projection (Q1 + Q2) — ≈ 14 renders

Metric beside Xander's eye: % pixels luma < 16 and < 32, 5th-percentile luma, mean luma on `first_pass_video`
(the scout's `luma.py` recipe: ffmpeg → gray rawvideo → numpy). Target to beat: the pre-batch-1 floor (HD 25 %
< 16) without crushing colour.

| Variant | Case | Note |
|---|---|---|
| control | hd_scribble, hd_regions | |
| cfg 1.5 on the first 2 steps, then 1.0 | both | batch 1's `S1 cfg_hi2` already shows q2 < 16 at 10.6 % (vs 7.0 / 12.5); ≈ +2 s |
| to8contrast LoRA 0.5 / 1.0 | hd_scribble (+ 1.0 on hd_regions) | Civitai 8765 |
| hotaru Contrast +1 / +2 | hd_scribble (+ best on hd_regions) | Civitai 211462 |
| Exposure slider −1 / −2 | hd_scribble | Civitai 144416 |
| Dark Sushi "Darker" vs 2.25D | hd_scribble with `base_model` = Dark Sushi | Civitai 24779; would be a new `base_model` choice |
| post levels curve (black point 16) on the control | — (local, free) | the baseline any LoRA must beat: a curve crushes dark detail, a LoRA composes low-key |

Slots in step 6 (`LoraLoader` after the AnimateLCM LoRA) as an `exp` knob (`tflab/exp.py`). Product surface if
adopted: an additive `exposure` / `darkness` arg (spec rule 8: minor bump), or a fixed house default.

### C — QR Code Monster v2 (Q4) — ≈ 4 renders

- **Q4:** QR Code Monster v2 (openrail++) vs QRPattern v2 (today's `none` mode) at 0.35 / 0.45 / 0.6 on a
  black / white / grey luminance input (`regions.png` or a logo): 4 renders. A new `preprocessor1` choice, not a
  replacement.

### M — per-region motion + a breathing shape (N2 + periodic N1) — ≈ 6 renders

- **Per-region motion scale:** step 9 already builds `ADE_MultivalDynamic(float_val=motion_scale)`
  (`tflab/pipeline.py:427`); the node also takes a mask. Feed the style-region masks with per-region values
  (e.g. 0.7 / 1.3) on hd_regions. First a scalar-equivalent mask (must be pixel-identical to control), then 2
  varied renders. Keep 0.7–1.3 (low `effect` regions flicker).
- **Periodic ControlNet strength** (Advanced-ControlNet latent keyframes, 0.2 → 0.6 → 0.2 once or twice per
  loop, exactly periodic so the seam holds): 2 renders on hd_scribble; check the first-pass jerk chip.
- Why periodic and not audio: a baked loop plays against whatever music is on, so audio-reactive baking only fits
  if it's beat-synced (N pulses per loop at a known BPM). Live audio reactivity belongs in the WZRD engine.
  Product decision for Xander after he sees it.

## Not in this batch (and why) — status of each in [../research/00-overview.md](../research/00-overview.md)

B7 ipiv Morph v3 / B2 Lightning with its own recipe (motion-character taste calls; next batch if wanted),
B6 Wan VACE (research: loses the morph look, no per-region styles), B5 StreamDiffusion live (needs a local
GPU; desktop off), B8 FlashVSR+ (blocked on a Blackwell attention kernel), S7 torch.compile and B1 distillation
(after the native port, [comfyui-exit.md](comfyui-exit.md)), B4 own upscaler (Nomos already cut ESRGAN to 11 s;
S4 decides the latent pass), N3 projector render passes / N4 SAM 3 regions (need a 3D-model or facade-photo
test set from WZRD first), Q8b Detail Slider.

## Open

- Deferred. When picked up: Xander's yes/no per group (D / C / M) → build `experiments/plan3.py`,
  render, review page, adopt.
- ComfyUI exit port: Xander 2026-10-21 "later, keep as planned". Rating page for B3's taste dataset: not decided.

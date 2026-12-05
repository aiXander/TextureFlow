# Experiment batch 2 (+ 2b, 2c) — HD 16:9: the two diffusion passes, ControlNet++, ft-mse

Harness: `lab.py::batch`, `experiments/plan2*.py`, `tools/batch_review.py` + `tools/review_server.py`
([lab.md](../reference/lab.md), "Experiment batches"). Two 16:9 HD cases (q1 / q2's inputs, 7 s, final 1920×1080).

## Open

- **Unrated renders in `results/batch/20261021-batch2c`** (review page `…:8931/20261021-batch2c/review.html`):
  DENOISE (latent-pass denoise 0.3 / 0.45 / 0.55 vs 0.38, same seconds; exp `upscale_denoise`) and Q3a / Q3b
  (ControlNet++ canny 0.45 / 0.3, v1.1 seg 0.45 / 0.7 at 768 · 10 → 1024 · 6). Xander found look-only ratings hard
  when renders follow the control shape less (they tend to look better): rate look and shape-faithfulness apart?
- **768×432 as the HD first pass:** rated ≥ 1024×576 at 10 steps and 15 s cheaper, but off the spec's 32-px
  width/height step (432 = 13.5 × 32). Relaxing the step to 16 adds values (minor bump); where WZRD picks HD sizes
  is its skill's call (WZRD `wzrd_mcp/skills/textureflow/SKILL.md`).

## Done (2026-10-21)

Batch 2 (27 renders): ft-mse VAE dropped; latent pass 1024 · 6 beat today's 1280 · 4. Batches 2b (30 of 54 ran) +
2c (26): first-pass steps are the lever (~10 effective), latent pass at 1024 → adopted as defaults (Xander's pick: `n_steps`
10, `upscale_resolution` 1024, `pipeline.UPSCALE_STEPS` 6, spec 1.2.0). Done — see
[benchmarks.md](../reference/benchmarks.md) ("experiment batches 2b + 2c", "experiment batch 2").

## Deferred (Xander, 2026-10-21) — live status of each: [../research/00-overview.md](../research/00-overview.md)

Q1 darkness LoRAs, Q2 Dark Sushi "Darker", Q4 QR Code Monster v2, Q8's Detail Slider, L1 depth licence
(unless trivial), S7 torch.compile (compiled graphs specialise per resolution/frame count; production args
vary), and everything not reviewed: N1–N5, B1, B3, B5, B6, B7. Evidence: `docs/research/`.

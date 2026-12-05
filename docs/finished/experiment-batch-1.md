# Experiment batch 1 — the agreed upgrades from the component scan

## Open (2026-10-21): waiting on Xander's review

The batch ran: all 110 renders + 5 controls are in `results/batch/20261021-batch1/` (gitignored);
`review.html` there (serve with `uv run tools/review_server.py` → http://127.0.0.1:8931/20261021-batch1/review.html).
Xander rates each group on the page; his notes autosave to `results/batch/20261021-batch1/feedback.md` (+ `.json`).

Next, per group, once his verdicts are in:
- **adopt** → port the knob from `tflab/exp.py` into the production path (a default, or a new `spec.yaml` arg
  under the breaking-change rule), parity/`ab` per CLAUDE.md, commit, ask before the push.
- **more testing** → a batch 2 (`experiments/plan.py` + `lab.py::batch` with a new stamp).
- **drop** → note it in `docs/reference/benchmarks.md` (batch 1 section) and remove its knob only if nothing else uses it.

Numbers-only candidates (looks still his call): S3 ESRGAN fp16 batched (−5 to −10 s, final ≈ RIFE floor),
B4 Nomos compact upscaler (−10 s), S4 1280 · cfg 1 · 4 steps (−10 to −17 s, final 0.96 / 0.92), the SPEED
combo (HD 157 → 73 s, but S1 + S2 move the look). Q8 ft-mse stays an experiment (Xander); shipping it would
also need the VAE on `textureflow-models` (owned by `comfyui_app/app.py::download_models`).

## Shipped

- S5 (one IP-Adapter slot per style) is the default since `2847c01`, first pass pixel-identical; the batch re-confirmed it.
- The batch harness (`tflab/exp.py`, `experiments/`, `lab.py::batch`, `tools/batch_review.py`), the RIFE 4.26
  loading workarounds and an Advanced-ControlNet fix for masked reference attention (`vendor/VENDOR.md`).
- Results and per-experiment numbers: [benchmarks.md](../reference/benchmarks.md) ("experiment batch 1");
  harness: [lab.md](../reference/lab.md) ("Experiment batches").
- B8 FlashVSR+ dropped (Xander): blocked on RTX PRO 6000 without Block-Sparse-Attention; `experiments/flashvsr.py` kept.

## Deferred (Xander, 2026-10-21) — keep the research, revisit later

Q1 darkness LoRAs, Q2 Dark Sushi "Darker", Q4 QR Code Monster v2, Q8's Detail Slider, L1 depth licence
(unless trivial), S7 torch.compile (compiled graphs specialise per resolution/frame count; production args
vary), and everything not reviewed: N1–N5 (reactive schedules, per-region motion, projector render passes,
SAM 3 regions, motion LoRAs), B1 (distilled student), B3 (reward model), B5 (StreamDiffusion), B6 (Wan
VACE), B7 (ipiv Morph v3). Evidence: `docs/research/`.

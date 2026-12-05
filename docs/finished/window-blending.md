# Experiment: smoother window blending (fuse weights)

**Status:** done 2026-10-22, gauss-sigma is the default (`pipeline.FUSE`, on main). Durable numbers: `docs/reference/benchmarks.md` "window blending".

**Goal:** fewer visible window seams (temporal jitter) by weighting each window's prediction by how central a frame
is in it, instead of a flat average.

**Done when** an exp knob `fuse` exists (unset = today, pixel-identical), a batch with jerk numbers is on the review
page, Xander has rated it, and the result is in `docs/research/00-overview.md`. A default change goes into
`pipeline.REFERENCE_EXP` as `fuse: "flat"`, so parity keeps the graph's behaviour. Budget ≈ $1.

## Today

`tflab/native/sampling.py::Denoiser.__call__` sums each window's denoised prediction into the frames it covers with
weight 1 (`w = [1.0] * len(idxs)`), then divides by the per-frame count: ADE's fuse method `flat`. A frame at a
window's edge, where the motion module sees context on one side only, counts as much as one in the middle. Seams
(the frames where one window hands over to the next) move every step, because the window offset rotates.

## Variants (all exist in the vendored ADE, port them)

`vendor/ComfyUI/custom_nodes/ComfyUI-AnimateDiff-Evolved/animatediff/context.py`, lines ≈ 365–475:

| fuse | weight over a 16-frame window | note |
|---|---|---|
| `flat` | 1 everywhere | today |
| `pyramid` | 1, 2, …, 8, 8, …, 2, 1 | ADE's own default; FreeNoise's weighted fusion |
| `overlap-linear` | 1 in the middle, linear ramps across the `overlap` frames at each end | ADE's version skips the ramp on the first/last window of an open clip; our loop is closed, so ramp both ends of every window |
| `gauss-sigma` | Gaussian whose width depends on the current sigma | wide at high noise, narrow at low noise; worth one variant |

The knob: `fuse = "flat" | "pyramid" | "overlap-linear" | "gauss-sigma"`. Add it to `tflab/exp.py::KNOBS` and
`pipeline.NATIVE_KNOBS`. It applies to both passes.

## Test plan

1. Gate: knob unset → `lab.py::ab --label fuse-off` first pass identical.
2. Batch `experiments/plan_fuse.py`: `bench_hd_15s` (long, so seams show), hd_regions and hd_scribble (7 s) × the
   four fuse methods: 12 renders, ≈ $1. If [window-tiling.md](window-tiling.md)'s cheaper variant A2 is being
   tested at the same time, add A2 × `pyramid`: smoother weights are what could make a smaller overlap acceptable.
3. Judge with `tools/batch_review.py`: its `jerk` column (mean change of the frame-to-frame change; views-only
   windows were rejected at 0.15 → 0.49) and Xander's ratings. Weighted fusion can also soften motion slightly, so
   look at the motion, not only at the seams.

## Results (2026-10-22, branch `exp/window-blending`, RTX PRO 6000)

**Knob shipped on the branch:** exp `fuse` (`tflab/native/sampling.py::fuse_weights`, `Denoiser.fuse`, threaded through
`native/render.py` `first_pass` / `latent_pass`; native path only, both passes). Gate: `ab --baseline exp-window-blending
--label fuse-off` → first pass pixel-identical on q1 and q2. Probe (`batch --validate`, 4 × 320², 4 s, latent pass on):
every method runs and differs from flat. A2 × pyramid from window-tiling.md was skipped (that knob lives on another branch).

**Batch** `results/batch/20261022-window-blending/` (12 renders, $1.00), review page
`http://127.0.0.1:8935/20261022-window-blending/review.html` (`tools/review_server.py --port 8935`; ratings →
`feedback.json` / `feedback.md` there). Jerk = first-pass mean |Δ frame-to-frame change| / mean change (lower =
smoother hand-overs); motion = mean frame-to-frame change (gray, 256 px), to catch softened motion.

| case | fuse | render s | sample s | latent pass s | jerk | motion | fp SSIM vs flat |
|---|---|---|---|---|---|---|---|
| bench_hd_15s | flat | 124.3 | 32.7 | 52.7 | 0.159 | 13.65 | – |
| | pyramid | 120.4 | 31.8 | 51.8 | 0.079 | 13.31 | 0.824 |
| | overlap-linear | 121.0 | 31.8 | 51.9 | **0.067** | 13.62 | 0.759 |
| | gauss-sigma | 120.7 | 31.7 | 51.8 | 0.079 | 13.28 | 0.925 |
| hd_regions (7 s) | flat | 90.9 | 32.1 | 31.0 | 0.095 | 30.72 | – |
| | pyramid | 88.2 | 31.6 | 30.6 | 0.089 | 30.67 | 0.929 |
| | overlap-linear | 90.6 | 31.9 | 30.8 | **0.087** | 30.92 | 0.900 |
| | gauss-sigma | 90.6 | 32.0 | 30.9 | 0.091 | 30.71 | 0.959 |
| hd_scribble (7 s) | flat | 89.2 | 29.8 | 32.5 | 0.082 | 26.08 | – |
| | pyramid | 85.1 | 28.7 | 32.0 | 0.067 | 26.03 | 0.849 |
| | overlap-linear | 85.0 | 28.8 | 32.0 | **0.065** | 26.50 | 0.803 |
| | gauss-sigma | 85.5 | 28.7 | 32.0 | 0.073 | 25.97 | 0.936 |

Reading: the weights are free (no speed change; flat's few seconds more = it rendered first on each container).
Jerk halves on the long case and drops 5–20 % on the 7 s ones, with the same amount of motion, so it is smoother
hand-overs, not damped motion. The fp SSIM vs flat (0.76–0.96) says the look moves too (a different denoising
trajectory, same seed), so the ratings decide. GPU spent in this task ≈ $1.3 (batch $1.00, probe $0.10, two quick-suite
`ab` runs).

**Xander's ratings (2026-10-22, 1–5):** "very very tiny differences, honestly close to random — don't overweight these".

| case | flat | pyramid | overlap-linear | gauss-sigma |
|---|---|---|---|---|
| bench_hd_15s | 2 | 3 | 3 | 3 |
| hd_regions | 2 | 2 | 3 | 3 |
| hd_scribble | 2 | 3 | 2 | 3 |
| sum | 6 | 8 | 8 | **9** |

Flat is last on every case; every weighted fusion beats it. gauss-sigma is the only one never rated below 3 and the
smallest look change (fp SSIM vs flat 0.93–0.96), with jerk about half-way (15 s: 0.079 vs flat 0.159,
overlap-linear 0.067), so it is the candidate default; overlap-linear smooths most but took a 2 on hd_scribble.

**Adopted (Xander, "yes plz", 2026-10-22):** `pipeline.FUSE = "gauss-sigma"`, both passes; the lab's ComfyUI path
(`exp native: False`) passes ADE's own `🔬gauss-sigma` (`pipeline.ADE_FUSE`; overlap-linear raises there: ADE's version
skips the ramps on looped windows touching frame 0). Quick suite vs the branch baseline (`ab --label fuse-gauss-default`,
`results/ab/20261022-145434-fuse-gauss-default/overview.png`): q1 21.7 → 21.5 s, q2 21.2 → 20.7 s (no stage moved > 1 s);
first-pass SSIM 0.941 / 0.924 (the intended look move); jerk q1 0.101 → 0.095, q2 0.141 → 0.132. Parity not re-run:
`REFERENCE_EXP` puts flat back, the exact path the fuse-off gate proved identical.

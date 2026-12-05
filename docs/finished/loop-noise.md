# Experiment: loop-native noise (optional arg `loop_noise`)

**Status:** done 2026-10-22 on branch `exp/loop-noise`: arg `loop_noise` (spec 1.6.0), start noise only, after
Xander rated the batch ("another aesthetic dial"). The Results below predate his ratings. Xander, 2026-10-22: "great idea … the
agent that builds this should turn this into an optional argument so we can toggle it at will since it will prob
result in a different aesthetic". Origin: idea Q1 in `docs/research/pipeline-ideas.html`.

**Goal:** an optional arg that makes the diffusion noise correlated in time and periodic over the loop. At 0 it
renders exactly today's pixels; higher values give calmer, more coherent motion.

**Done when**
1. An exp knob, then a spec arg `loop_noise` (float 0–1, default 0, additive minor bump). At 0, renders are
   pixel-identical: `ab` quick suite first pass identical, because the default draws no extra random numbers.
2. A batch (below) is on the review page with jerk numbers, Xander has rated it, and the result is in
   `docs/research/00-overview.md`.
3. The arg's description says, in agent-facing words, what it does visually (see "Arg" below).

Budget: about $1.5.

## Today's noise

`tflab/native/sampling.py`:
- **start noise:** `comfy_noise(latent, seed)`, one CPU `torch.randn` over the whole (frames, 4, h, w) latent from
  `torch.manual_seed(seed)`. Every frame is independent.
- **per-step noise:** LCM re-noises after every step (`sample`, `torch.randn(..., generator=generator)` on the GPU,
  seeded with `seed`), again independent per frame. LCM throws away most of the previous step's noise each time, so
  the per-step draw probably matters as much as the start noise.

All temporal coherence comes from the AnimateDiff motion module and the overlapping context windows.

## Design

For frame f of N (`n_frames`, the first pass's frame count), let the loop phase be θ_f = 2π·f / N.

- Draw 2K extra Gaussian tensors A_k, B_k of shape (4, h, w), k = 1..K, from a **separate generator**. Seed it from
  `seed` plus a fixed offset, so the existing streams stay untouched and `loop_noise=0` stays bit-identical.
- The periodic part: P_f = Σ_k c_k·(cos(kθ_f)·A_k + sin(kθ_f)·B_k), with Σ c_k² = 1. Each P_f is exactly N(0, I),
  because cos² + sin² = 1. It's smooth in f and closes the loop: P_N = P_0.
- The mix: n_f = √(1 − ρ)·I_f + √ρ·P_f, where I_f is today's independent noise and ρ = `loop_noise`. It stays
  N(0, I) per frame, so the sampler sees correctly scaled noise.
- The spectrum c_k sets how fast content changes. Low k means slow drifts over the whole loop. Start with K = 3,
  c ∝ (1, 0.5, 0.25), normalised. Keep the noise white in space: SD expects spatially white noise, so correlate it
  only in time.
- Apply it to the start noise, and as a variant to each step's re-noise too (fresh A_k, B_k per step from the
  separate generator).
- The latent pass (step 12) has its own start and per-step noise. Try both on and off there.

## Arg (after the batch)

`loop_noise`: float, default 0, range 0–1. Draft description: "How strongly the diffusion noise is tied together
around the loop. 0 = independent noise per frame: the classic lively, slightly boiling look. Higher = calmer,
smoother, slower-morphing motion that flows around the loop. Too high can freeze the motion or smear it." Don't put
the default or range in the description (spec rule 8). If the harmonics turn out to matter, add them as a second
arg only after Xander has seen the batch.

## Test plan

1. Gate: `ab` (quick suite) with the knob at 0 → first pass identical.
2. Probe: `lab.py::ab --only q1 --exp '{"loop_noise": {"rho": 0.5}}'` (start noise only) and with
   `"per_step": true`. Under $0.2.
3. Batch `experiments/plan_loopnoise.py`: q1, q2 and `bench_hd_15s` (15 s, where window seams show) × ρ ∈ {0, 0.25,
   0.5, 0.75} × {start only, start + per step}. That's 21 renders, ≈ $1.5. Review with `tools/batch_review.py`.
   Its `jerk` column (mean change of the frame-to-frame change, computed per video) is the motion-smoothness number;
   views-only windows were rejected at jerk 0.15 → 0.49.

## Risks

- AnimateDiff was trained on independent noise per frame. Strong correlation is out of distribution and can freeze
  or smear the motion. PYoCo needed finetuning for strongly correlated noise, which is why this is a dial with 0 as
  the default.
- With `denoise` < 1 (img2img from the control input), the start latent already carries structure, and the
  effect will be weaker.

## References

PYoCo, correlated video noise: arXiv [2305.10474](https://arxiv.org/abs/2305.10474). FreeNoise, noise rescheduling
for long videos: [2310.15169](https://arxiv.org/abs/2310.15169). FreeInit, low-frequency noise re-initialisation:
[2312.07537](https://arxiv.org/abs/2312.07537). Mobius, training-free looping video:
[2502.20307](https://arxiv.org/abs/2502.20307).

## Results (2026-10-22, branch `exp/loop-noise`, commit `4c6880f`)

**Knob:** exp `loop_noise = {rho, per_step, harmonics, latent_pass}` (`tflab/native/sampling.py::periodic_noise`,
`sample`). Unset = pixel-identical: `ab` quick suite vs baseline `exp-loop-noise`, q1 + q2 first pass identical
(`results/ab/20261022-131052-gate-knob-unset`).

**Design change forced by a finding:** the start noise is a no-op whenever there is no diffusion mask (every batch
case): step 0's result is thrown away (trap in [native.md](../reference/native.md) "Traps"; a ρ 0.5 start-noise
change rendered q1 pixel-identical). So "start" = `per_step: 1` (the first LCM re-noise, the noise the render really
starts from); `per_step: true` = every re-noise.

**Probes (q1, `results/ab/20261022-1315*`):** every-step ρ 0.5 and 0.25 destroy the image (noisy oversaturated
texture, first-pass SSIM 0.12 / 0.20 vs today); ρ 0.1 holds; start-only ρ 0.25 / 0.5 stay clean.

**Batch** `20261022-loop-noise` (`experiments/plan_loopnoise.py`, 19 renders, $0.90, RTX PRO 6000), review page
`http://127.0.0.1:8933/20261022-loop-noise/review.html` (`tools/review_server.py --port 8933`). First-pass jerk
(lower = smoother motion):

| case | today | start ρ .25 | start ρ .5 | start ρ .75 | every ρ .05 | every ρ .1 |
|---|---|---|---|---|---|---|
| q1 (img2img, denoise 0.8) | 0.101 | 0.137 | 0.143 | 0.227 | 0.139 | 0.148 |
| q2 (txt2img, 5 styles) | 0.141 | 0.231 | 0.266 | 0.292 | 0.236 | 0.300 |
| hd15 (`bench_hd_15s`, 15 s) | 0.159 | 0.291 | 0.318 | 0.340 | 0.406 | 0.479 |

- **Jerk goes up in every variant, monotonically with ρ** — the opposite of the hypothesis ("calmer motion"). The
  look gets busier and denser (more leaves / crowd detail, harder contrast), not calmer. Likely mechanism: within a
  16-frame context window the periodic part is almost constant, so AnimateDiff's temporal attention can't average
  it away; it survives as extra structure, and each window locks onto a different slice of it, so window
  transitions jump.
- **No speed cost:** `sample` 10.9 vs 11.3 s (q1 / q2), 31.9 vs 31.9 s (hd15); render-second differences are
  container warmth (controls render first).
- `latent_pass: true` (hd15, start ρ 0.5) changes only the final video (the first pass and its jerk are the same).

GPU spent: ≈ $1.2 (batch $0.90 + baseline, gate and 6 probe `ab` runs ≈ $0.3).

**Open:** Xander's ratings. Unless he likes the denser look, don't promote it to a spec arg: as built it doesn't
deliver calmer motion. If a "calmer" dial is still wanted, the next try is FreeNoise-style rescheduling: later
windows reuse shuffled copies of the first window's i.i.d. noise frames, so the noise inside any one window stays
independent per frame (what AnimateDiff was trained on) while far-apart frames share noise.

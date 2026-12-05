# Experiment: even window tiling + one ControlNet pass per frame (closed 2026-10-22)

Idea S2 of `docs/research/pipeline-ideas.html`, branch `exp/window-tiling`, batch stamp `20261022-window-tiling`
(`experiments/plan_windows.py`).

- **Part B, ControlNet once per frame per step:** adopted as the default (Xander: "a keeper"). `Denoiser._control_all`
  runs the ControlNet in 16-frame chunks once per step and slices the residuals per window. Pixel-identical (quick
  suite `ab` and 3 HD cases), ≈ 1 s faster per HD render. `exp cn_once=False` = the old per-window path. No
  `REFERENCE_EXP` entry: same pixels as the graph's path.
- **Part A, even tiling** (exp `windows = {"mode": "even", "min_overlap": k, "length": L}`): same count spaced
  evenly (A1, k 5) rated 3/5 = today, then adopted as the default on Xander's word (`pipeline.WINDOWS`; ADE's in
  `REFERENCE_EXP`). One window fewer (k 4) cut the render 7–12 % but rated 2/5, rejected; the sibling window-blending
  plan tests whether pyramid fuse weights rescue it. Overlap 8 / 10 rendered (+25–70 % diffusion time, no smoother): kept at 5. Windows longer than 16 frames
  looked terrible (AnimateLCM is trained on 16), the knob was removed.

Done — see [reference/benchmarks.md](../reference/benchmarks.md) "window tiling" and
[reference/native.md](../reference/native.md) (`sampling.py`).

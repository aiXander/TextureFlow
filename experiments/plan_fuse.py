"""Window blending (docs/TODO/window-blending.md, Xander 2026-10-22): weight each context window's prediction by how
central a frame is in it, instead of today's flat average, to hide the seams where one window hands over to the next.

The sampler denoises the clip in overlapping 16-frame windows (5 frames shared); every step each frame's prediction
is the average over the windows that cover it. exp `fuse` (tflab/native/sampling.py `fuse_weights`, both passes)
picks the per-frame weights: flat (today) | pyramid | overlap-linear | gauss-sigma. Three cases at today's defaults:
bench_hd_15s (15 s, so ≈ 11 windows a step) and plan2's two 7 s HD cases. `lab.py::batch --plan plan_fuse`
(stamp 20261022-window-blending).
"""

from __future__ import annotations

from experiments.plan import control_key, job_key, warmup_renders  # noqa: F401
from experiments.plan2 import base_cases
from tflab import cases

TITLE = "window blending · fuse weights of the context windows"

METHODS = {
    "flat": "flat · today (every window counts 1)",
    "pyramid": "pyramid · 1, 2, …, 8, 8, …, 2, 1",
    "overlap-linear": "overlap-linear · cross-fade over the 5 shared frames",
    "gauss-sigma": "gauss-sigma · Gaussian, wide at high noise, narrow at low",
}
ABOUT = {"FUSE": "Today's flat average (reference column) vs three centre-weighted fusions of the context windows, "
                 "on a 15 s and two 7 s HD cases."}
FOCUS = {"FUSE": "output_video"}


def _cases() -> dict[str, tuple[dict, dict]]:
    return {"bench_hd_15s": cases.bench_hd_15s(), **base_cases()}


def jobs() -> list[dict]:
    """Every render of the batch; the flat renders are the references (rendered first)."""
    return [{"group": "FUSE", "case": case, "variant": m, "label": label, "args": a, "files": f,
             "exp": {} if m == "flat" else {"fuse": m}, "control": "" if m == "flat" else f"FUSE/{case}/flat"}
            for case, (a, f) in _cases().items() for m, label in METHODS.items()]


def validation_jobs() -> list[dict]:
    """The probe: one small render per fuse method (320², 4 s = 32 frames, so 3+ windows; latent pass on, so both
    passes run the knob) — proves each method runs before the batch."""
    a, f = cases.quick_cases()["q2_scribble_5styles"]
    tiny = {**a, "n_seconds": 4, "n_steps": 4, "use_upscale": True,
            "upscale_resolution": 1024, "upscale_esrgan": False,
            **cases.UP_320, "output_width": 1024, "output_height": 1024}
    return [{"group": "validate", "case": "t2", "variant": m, "label": label, "args": tiny, "files": f,
             "exp": {} if m == "flat" else {"fuse": m}, "control": "" if m == "flat" else "validate/t2/flat"}
            for m, label in METHODS.items()]


def describe(exp: dict, args: dict | None = None, control_args: dict | None = None) -> str:
    """What a variant changes vs the flat reference, in words."""
    m = (exp or {}).get("fuse", "flat")
    return "no change (reference render: flat fusion, today)" if m == "flat" else f"window fusion: {METHODS[m]}"


# ---------------------------------------------------------------------------
# Plain-language explainers for the review page (tools/batch_review.py reads these directly)
# ---------------------------------------------------------------------------

CASES = {
    "bench_hd_15s": "bench_hd_15s · 3 styles + Scribble 0.5 on the ring shape · 768×448, 8 steps, latent pass 1280 + "
                    "ESRGAN → 1920 · 15 s (long: the most window hand-overs)",
    "hd_regions": "hd_regions · q1's inputs: 3 colour-region styles + Canny 0.45 + img2img from the GIF (denoise 0.8) "
                  "· 1024×576 → 1920 · 7 s",
    "hd_scribble": "hd_scribble · q2's inputs: Scribble 0.7 · 5 styles in moving stripes · 1024×576 → 1920 · 7 s",
}

GUIDE = {
    "FUSE": ("The sampler can only look at 16 frames at a time, so it denoises the clip in overlapping 16-frame "
             "windows (5 frames shared) and averages the windows' predictions where they overlap. Today every frame "
             "counts the same in that average, even at a window's edge, where the motion model saw context on one "
             "side only: the hand-over frames can jitter (a twitch or a brief change of motion). The three variants "
             "trust a window less near its edges: pyramid (linear falloff from the centre), overlap-linear "
             "(cross-fade only over the 5 shared frames) and gauss-sigma (a bell curve that tightens as the image "
             "settles).",
             "Rate 1–5: watch the motion for twitches or stutters (window hand-overs), and check the "
             "motion didn't go softer or mushier overall. Flip against flat (← / →) on the same moment; the jerk "
             "chip (first pass, lower = smoother) is the numeric hint."),
}

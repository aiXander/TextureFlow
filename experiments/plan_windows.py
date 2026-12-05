"""Window tiling (Xander 2026-10-22; results: benchmarks.md): AnimateDiff sees 16 frames at a time, and today's
ADE windows hop 11 frames round the loop, so the last window wraps onto the first (at 56 frames: seams of 5, 5, 5, 5 and
15 frames). Exp `windows` = {"mode": "even", "min_overlap": k} spaces ⌈n / (16 − k)⌉ windows evenly instead (both
passes); exp `cn_once` runs the ControlNet once per frame per step instead of once per window (pixel-identical).
Every job sets `cn_once` (False = today's path) so info.first_pass_gpu_s times ControlNet vs UNet on each render.
min_overlap 3 is left out: on these cases' 68, 70 and 120 frames it gives the same window count as 4 (identical
renders).
`lab.py::batch --plan plan_windows` (stamp 20261022-window-tiling).
"""

from __future__ import annotations

from experiments.plan import control_key, job_key, warmup_renders  # noqa: F401
from experiments.plan2 import base_cases
from tflab import cases

TITLE = "window tiling · even context windows + ControlNet once per frame"

VARIANTS = [  # variant, label, exp
    ("a1_even5", "A1 · even windows, same count (overlap ≥ 5)", {"windows": {"mode": "even", "min_overlap": 5},
                                                                 "cn_once": False}),
    ("a2_even4", "A2 · fewer windows, even (overlap ≥ 4)", {"windows": {"mode": "even", "min_overlap": 4},
                                                            "cn_once": False}),
    ("a2_even4_cn", "A2 + ControlNet once per frame", {"windows": {"mode": "even", "min_overlap": 4},
                                                       "cn_once": True}),
]
TODAY = {"cn_once": False}
# group SIZE (Xander, after the ratings): more overlap than the new default (A1 = overlap 5, even), whose renders are
# the reference column; cn_once False like that reference, so render seconds compare. Windows stay 16 frames
# (AnimateLCM's training length; 24 / 32-frame windows were rendered and looked terrible, Xander 2026-10-22)
SIZES = [  # variant, label, min_overlap
    ("l16_o8", "overlap 8 (9 windows at 7 s, +29 % UNet work)", 8),
    ("o10", "overlap 10 (12 windows at 7 s, +71 % UNet work)", 10),
]

ABOUT = {
    "control": "Today's behaviour at HEAD (ADE windows: hops of 11 frames, the last one wrapping onto the first).",
    "SIZE": "Overlap vs the new default (16-frame windows, overlap 5, spaced evenly): 8 and 10 frames shared "
            "between neighbouring windows.",
    "TILE": "Context windows spaced evenly round the loop: A1 same window count (seams of 6–7 frames instead of "
            "5 … 15), A2 one window fewer (−14 % UNet work at 7 s), A2 + ControlNet computed once per frame.",
}
FOCUS = {g: "first_pass_video" for g in ABOUT}


def all_cases() -> dict[str, tuple[dict, dict]]:
    return {**base_cases(), "hd_15s": cases.bench_hd_15s()}


def jobs() -> list[dict]:
    out: list[dict] = []
    for case, (a, f) in all_cases().items():
        out.append({"group": "control", "case": case, "variant": "control", "label": "today (ADE windows)",
                    "args": a, "files": f, "exp": TODAY, "control": ""})
        for variant, label, exp in VARIANTS:
            out.append({"group": "TILE", "case": case, "variant": variant, "label": label, "args": a, "files": f,
                        "exp": exp, "control": case})
        for variant, label, overlap in SIZES:
            out.append({"group": "SIZE", "case": case, "variant": variant, "label": label, "args": a, "files": f,
                        "exp": {"windows": {"mode": "even", "min_overlap": overlap},
                                "cn_once": False},
                        "control": f"TILE/{case}/a1_even5"})
    return out


def describe(exp: dict, args: dict | None = None, control_args: dict | None = None) -> str:
    w = (exp or {}).get("windows")
    if not w:
        return "no change (reference render)"
    s = f"⌈n/{16 - w['min_overlap']}⌉ windows spaced evenly"
    return s + (" · ControlNet once per frame (pixel-identical on its own)" if exp.get("cn_once") else "")


# ---------------------------------------------------------------------------
# Plain-language explainers for the review page (tools/batch_review.py reads these directly)
# ---------------------------------------------------------------------------

CASES = {
    "hd_regions": "hd_regions · q1's inputs at 1024×576: 3 colour-region styles + Canny 0.45 + img2img from the GIF "
                  "· 7 s → 68 frames (whole loops of the GIF): today 7 windows, A2 6",
    "hd_scribble": "hd_scribble · q2's inputs at 1024×576: Scribble 0.7 · 5 styles in moving stripes · 7 s → 70 "
                   "frames: today 7 windows, A2 6",
    "hd_15s": "hd_15s · the HD timing case: 768×448, 3 styles, Scribble on the ring shape, 8 steps · 15 s = 120 "
              "frames: today 11 windows, A2 10",
}

GUIDE = {
    "SIZE": ("Reference column = the new default (A1: 16-frame windows, overlap 5, spaced evenly). More overlap "
             "averages more frames at every seam: possibly smoother motion, but every extra window is a full UNet "
             "pass (overlap 8 = 9 windows at 7 s, overlap 10 = 12, vs 7). Overlap 4 (6 windows) was rated 2/5.",
             "Rate 1–5 on motion and look: seams, flicker, smoothness. Is the extra render time worth it?"),
    "TILE": ("AnimateDiff only sees 16 frames at a time, so the loop is covered by overlapping 16-frame windows that "
             "get averaged where they overlap. Today the windows hop 11 frames and the last one lands on top of the "
             "first. Even spacing keeps the overlaps equal; A2 uses one window fewer (faster, overlaps ≥ 4 frames).",
             "Rate 1–5. Watch the first pass for seams: a jump, flicker or a change of motion every ~10 frames, and "
             "the loop point. jerk (lower = smoother) is the number to check. A2 + ControlNet should look exactly "
             "like A2, only faster."),
}

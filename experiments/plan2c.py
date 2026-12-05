"""Experiment batch 2c (results: docs/reference/benchmarks.md): batch 2b's follow-up — confirm the pass sweet spot, find
where first-pass steps stop paying, sweep the latent pass's denoise, and Q3 at the new sweet spot.

Batch 2b's verdict on hd_regions (Xander, 2026-10-21): first-pass steps are the quality lever (avg rating 6 → 1.6,
8 → 1.9, 10 → 4.0, still climbing), 768×432 beat 1024×576 at 10 steps (4.5 vs 3.5), and 768 · 10 → latent 1024 · 6
rated 5 at 52 s (today 65 s, rated 3). Its hd_scribble row and the Q3 jobs never ran (a dropped client connection).
Every job here sets auto_levels 0 (the levels stretch landed at 0be3681, after 2b), so renders stay comparable with
2b's rated ones. `lab.py::batch --plan plan2c` (stamp 20261021-batch2c).
"""

from __future__ import annotations

from experiments.plan import CN_PP_CANNY, CN_V11_SEG, control_key, describe, job_key, warmup_renders  # noqa: F401
from experiments.plan2 import base_cases
from experiments.plan2b import CASES, SECOND, SIZES  # noqa: F401

TITLE = "experiment batch 2c · steps + latent denoise"

BEST = ("768", 10, "r1024s6")                 # 2b's sweet spot: the reference of DENOISE and Q3
BEST_KEY = "SWEEP/{case}/f768_s10_r1024s6"
CELLS = {  # SWEEP cells per case: (size, first-pass steps, latent pass)
    "hd_regions": [("768", 10, "none"), BEST, ("768", 12, "none"), ("768", 12, "r1024s6"), ("768", 14, "none"),
                   ("768", 14, "r1024s6")],
    "hd_scribble": [("768", 10, "none"), BEST, ("768", 10, "r1024s8"), ("1024", 10, "r1024s8"), ("768", 12, "none"),
                    ("768", 12, "r1024s6"), ("768", 14, "none"), ("768", 14, "r1024s6")],
}
DENOISE = (0.3, 0.45, 0.55)  # latent-pass denoise; today 0.38 (= BEST itself)
BASE = {"auto_levels": 0}

ABOUT = {
    "control": "Today's defaults at HEAD (first pass 1024×576 at the step formula, latent pass 1280 · 4), auto levels "
               "off like every job here.",
    "SWEEP": "First-pass 768×432 at 10 / 12 / 14 steps, with and without the latent pass; on hd_scribble also 2b's "
             "other 5/5 cells.",
    "DENOISE": "2b's sweet spot (768 · 10 → latent 1024 · 6) with the latent pass's denoise at 0.3 / 0.45 / 0.55 "
               "(today 0.38 = the reference column).",
    "Q3a": "ControlNet++ canny vs v1.1 canny at 2b's sweet spot.",
    "Q3b": "v1.1 segmentation ControlNet fed the colour GIF, at 2b's sweet spot.",
}
FOCUS = {g: "output_video" for g in ABOUT}


def _cell(size: str, steps: int, second: str) -> tuple[dict, dict]:
    """(exp, args) of one sweep cell."""
    w, h = SIZES[size]
    exp = {**BASE, "width": w, "height": h, "steps": steps}
    if SECOND[second] is None:
        return exp, {"use_upscale": False}
    res, up_steps = SECOND[second]
    return {**exp, "upscale_steps": up_steps}, {"upscale_resolution": res}


def _label(size: str, steps: int, second: str) -> str:
    w, h = SIZES[size]
    up = "no latent pass" if SECOND[second] is None else f"latent {SECOND[second][0]} · {SECOND[second][1]}"
    return f"{w}×{h} · {steps} steps → {up}"


def jobs() -> list[dict]:
    """Every render of the batch, controls first."""
    bc = base_cases()
    out: list[dict] = []

    def add(group, case, variant, label, exp=None, args=None, control=None):
        a, f = bc[case]
        out.append({"group": group, "case": case, "variant": variant, "label": label,
                    "args": {**a, **(args or {})}, "files": f, "exp": {**BASE, **(exp or {})},
                    "control": control if control is not None else case})

    for c in bc:
        add("control", c, "control", "today (HEAD)", control="")
    for c in bc:
        for cell in CELLS[c]:
            exp, args = _cell(*cell)
            add("SWEEP", c, f"f{cell[0]}_s{cell[1]}_{cell[2]}", _label(*cell), exp, args)
    best_exp, best_args = _cell(*BEST)
    for c in bc:
        for d in DENOISE:
            add("DENOISE", c, f"dn{d:g}", f"latent denoise {d:g}", {**best_exp, "upscale_denoise": d}, best_args,
                control=BEST_KEY.format(case=c))
    ref = BEST_KEY.format(case="hd_regions")
    add("Q3a", "hd_regions", "cnpp_045", "ControlNet++ canny @ 0.45", {**best_exp, "controlnet_model": CN_PP_CANNY},
        best_args, control=ref)
    add("Q3a", "hd_regions", "cnpp_03", "ControlNet++ canny @ 0.3", {**best_exp, "controlnet_model": CN_PP_CANNY},
        {**best_args, "controlnet_strength1": 0.3}, control=ref)
    for s in (0.45, 0.7):
        add("Q3b", "hd_regions", f"v11seg_{s:g}", f"v1.1 seg @ {s:g}", {**best_exp, "controlnet_model": CN_V11_SEG,
                                                                         "hint": "raw"},
            {**best_args, "controlnet_strength1": s}, control=ref)
    return out


# ---------------------------------------------------------------------------
# Plain-language explainers for the review page (tools/batch_review.py reads these directly)
# ---------------------------------------------------------------------------

GUIDE = {
    "control": ("Today's pipeline at HEAD (auto levels off). Every other group puts its variants next to these.",
                "Nothing to judge here; use it to get a feel for each case."),
    "SWEEP": ("Does quality keep climbing past 10 first-pass steps? 768×432 at 10 / 12 / 14 steps, each with ESRGAN "
              "only and with the latent pass at 1024 · 6. hd_scribble also gets batch 2b's other 5/5 cells, which "
              "never rendered there.",
              "Rate every video 1–5 on look alone; the seconds-vs-rating chart fills in as you rate."),
    "DENOISE": ("The latent pass re-noises the upscaled first pass and re-renders it; denoise is how much it may "
                "change: low keeps the first pass, high invents new detail (and can drift from it). Same steps, so "
                "same render time. Reference column = today's 0.38.",
                "Detail vs faithfulness to the first pass; flip on a frozen frame."),
    "Q3a": ("ControlNet++ is a retrained Canny edge ControlNet that follows edges more faithfully, at the sweet-spot "
            "setting; the reference column is today's v1.1 canny at the same setting.",
            "Shape vs texture freedom; flip on a frozen frame."),
    "Q3b": ("A segmentation ControlNet reads the GIF's flat colours as regions instead of edges, at the sweet-spot "
            "setting; reference = v1.1 canny at the same setting.",
            "Do the regions read as distinct shapes/materials? Flip on a frozen frame."),
}

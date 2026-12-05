"""Experiment batch 2b (results: docs/reference/benchmarks.md): the speed / quality sweet spot of both passes.

Batch 2's verdict (Xander, 2026-10-21): the latent pass at 1024 px · 6 steps beat today's 1280 · 4 on both cases
(more steps helped, more resolution didn't), and ControlNet++ / seg ControlNet need higher-quality renders to judge.
This sweeps first-pass size × first-pass steps × latent pass jointly, so render seconds can be set against his ratings,
then re-runs Q3 at a high-quality setting. Same cases as plan2 (q1 / q2's inputs, 7 s, final 1920×1080); knobs are
relative to the defaults at 0b25487. `lab.py::batch --plan plan2b` (ran as stamp 20261021-batch2b).
"""

from __future__ import annotations

from experiments.plan import CN_PP_CANNY, CN_V11_SEG, control_key, describe, job_key, warmup_renders  # noqa: F401
from experiments.plan2 import base_cases

TITLE = "experiment batch 2b · pass sweep"

SIZES = {"768": (768, 432), "1024": (1024, 576)}  # first pass, both exactly 16:9 (768×432 needs the exp knob)
STEPS = (6, 8, 10)  # first-pass steps actually run (today: 7 on hd_regions, 6 on hd_scribble)
# latent pass: (resolution, steps); none = skipped, ESRGAN alone takes the first pass to 1920
SECOND = {"none": None, "r1024s6": (1024, 6), "r1024s8": (1024, 8), "r1280s6": (1280, 6)}
HQ = ("1024", 10, "r1024s8")  # the Q3 re-run setting: the sweep's most expensive 1024 cell

ABOUT = {
    "control": "Today's defaults at HEAD (first pass 1024×576 at the step formula, latent pass 1280 · 4).",
    "SWEEP": "First-pass size {768×432, 1024×576} × first-pass steps {6, 8, 10} × latent pass {none, 1024·6, 1024·8, "
             "1280·6}.",
    "Q3a": "ControlNet++ canny vs v1.1 canny at the high-quality setting (first pass 1024×576 · 10 steps, latent "
           "1024·8).",
    "Q3b": "v1.1 segmentation ControlNet fed the colour GIF, at the high-quality setting.",
}
FOCUS = {g: "output_video" for g in ABOUT}


def _cell(size: str, steps: int, second: str) -> tuple[dict, dict]:
    """(exp, args) of one sweep cell."""
    w, h = SIZES[size]
    exp = {"width": w, "height": h, "steps": steps}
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
                    "args": {**a, **(args or {})}, "files": f, "exp": exp or {},
                    "control": control if control is not None else case})

    for c in bc:
        add("control", c, "control", "today (HEAD)", control="")
    for c in bc:
        for size in SIZES:
            for steps in STEPS:
                for second in SECOND:
                    exp, args = _cell(size, steps, second)
                    add("SWEEP", c, f"f{size}_s{steps}_{second}", _label(size, steps, second), exp, args)
    hq_exp, hq_args = _cell(*HQ)
    hq_key = f"SWEEP/hd_regions/f{HQ[0]}_s{HQ[1]}_{HQ[2]}"  # = v1.1 canny @ 0.45 at the HQ setting
    add("Q3a", "hd_regions", "cnpp_045", "ControlNet++ canny @ 0.45", {**hq_exp, "controlnet_model": CN_PP_CANNY},
        hq_args, control=hq_key)
    add("Q3a", "hd_regions", "cnpp_03", "ControlNet++ canny @ 0.3", {**hq_exp, "controlnet_model": CN_PP_CANNY},
        {**hq_args, "controlnet_strength1": 0.3}, control=hq_key)
    for s in (0.45, 0.7):
        add("Q3b", "hd_regions", f"v11seg_{s:g}", f"v1.1 seg @ {s:g}", {**hq_exp, "controlnet_model": CN_V11_SEG,
                                                                         "hint": "raw"},
            {**hq_args, "controlnet_strength1": s}, control=hq_key)
    return out


# ---------------------------------------------------------------------------
# Plain-language explainers for the review page (tools/batch_review.py reads these directly)
# ---------------------------------------------------------------------------

CASES = {
    "hd_regions": "hd_regions · q1's inputs: 3 colour-region styles + Canny 0.45 + img2img (denoise 0.8) · 7 s · "
                  "final 1920×1080",
    "hd_scribble": "hd_scribble · q2's inputs: Scribble 0.7 · 5 styles in moving stripes · 7 s · final 1920×1080",
}

GUIDE = {
    "control": ("Today's pipeline at HEAD. Every other group puts its variants next to these.",
                "Nothing to judge here; use it to get a feel for each case."),
    "SWEEP": ("The two diffusion passes, jointly: the first pass invents the image at 768×432 or 1024×576 with 6 / 8 / "
              "10 steps; the latent pass then re-renders it at 1024 or 1280 px (6 or 8 steps), or is skipped (ESRGAN "
              "alone takes it to 1920). The render seconds on each card are the cost side of the trade-off.",
              "Rate every video 1–5 on look alone (the viewer sorts by your rating); the seconds-vs-rating trade-off "
              "gets computed from your ratings afterwards."),
    "Q3a": ("ControlNet++ is a retrained Canny edge ControlNet that follows edges more faithfully. Rendered at the "
            "high-quality setting so detail differences show; the reference column is today's v1.1 canny at the same "
            "setting.", "Shape vs texture freedom; flip on a frozen frame."),
    "Q3b": ("A segmentation ControlNet reads the GIF's flat colours as regions instead of edges, at the high-quality "
            "setting; reference = v1.1 canny at the same setting.",
            "Do the regions read as distinct shapes/materials? Flip on a frozen frame."),
}

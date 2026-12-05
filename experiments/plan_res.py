"""Resolution buckets (Xander, 2026-10-22): does SD1.5 + AnimateDiff prefer certain first-pass sizes, and how strongly?

If some sizes are clearly better, production could render any target size in the nearest good "bucket" and stretch
to the exact target afterwards (VJ surfaces need very specific sizes). 18 first-pass sizes on the two HD cases,
everything else at today's defaults (n_steps 10, auto levels on, latent pass 6 steps at denoise 0.38, ESRGAN to
1920 long side). The latent pass is always on and scales with the first pass (long side × 4/3, rounded to 64,
capped at 1536), so every size gets the same treatment; 768×432 → 1024 = 2b's sweet spot and the reference column.
First-pass sizes go in via exp `width` / `height` (off the spec's 32-px step); the pipeline rounds them to 16.
`lab.py::batch --plan plan_res` (stamp 20261022-res).
"""

from __future__ import annotations

from experiments.plan import control_key, job_key, warmup_renders  # noqa: F401
from experiments.plan2 import base_cases

TITLE = "resolution buckets · first-pass size sweep"

REF = (768, 432)
SIZES = {  # group → first-pass (w, h); all multiples of 16
    "AREA": [(512, 288), (640, 368), REF, (896, 512), (1024, 576), (1152, 640), (1280, 720)],
    "ASPECT": [(576, 576), (672, 496), (800, 400), (880, 384), (1008, 336), (432, 768)],
    "SQUARE": [(512, 512), (640, 640), (768, 768)],
    "GRID": [(768, 448), (640, 384)],
}
ARGS = {"n_steps": 10, "use_upscale": True, "upscale_esrgan": True}  # today's defaults, pinned against the cases'
UP_SCALE, UP_MAX = 4 / 3, 1536

ABOUT = {
    "AREA": "≈16:9 first pass from 0.15 to 0.92 MP (512×288 … 1280×720).",
    "ASPECT": "≈0.33 MP (768×432's pixel count) at 1:1, 4:3, 2:1, 21:9, 3:1 and 9:16 portrait.",
    "SQUARE": "Square first pass: 512² (SD1.5's training size), 640² (the spec default), 768².",
    "GRID": "64-px-aligned neighbours of 768×432 and 640×368 (latent sides divisible by 8 = no padding in the UNet).",
}
FOCUS = {g: "output_video" for g in ABOUT}


def latent_side(w: int, h: int) -> int:
    """Long side of the latent pass for a first pass of w×h."""
    return min(UP_MAX, round(max(w, h) * UP_SCALE / 64) * 64)


def _aspect(w: int, h: int) -> str:
    named = {1: "1:1", 4 / 3: "4:3", 16 / 9: "16:9", 2: "2:1", 21 / 9: "21:9", 3: "3:1", 9 / 16: "9:16"}
    r = w / h
    best = min(named, key=lambda k: abs(k - r))
    return named[best] if abs(best - r) / best < 0.03 else f"{r:.2f}:1"


def _label(w: int, h: int) -> str:
    return f"{w}×{h} · {_aspect(w, h)} · {w * h / 1e6:.2f} MP → latent {latent_side(w, h)}"


def jobs() -> list[dict]:
    """Every render of the batch; the 768×432 renders are the references (rendered first)."""
    bc = base_cases()
    ref_variant = f"w{REF[0]}x{REF[1]}"
    out: list[dict] = []
    for group, sizes in SIZES.items():
        for case, (a, f) in bc.items():
            for w, h in sizes:
                out.append({"group": group, "case": case, "variant": f"w{w}x{h}", "label": _label(w, h),
                            "args": {**a, **ARGS}, "files": f,
                            "exp": {"width": w, "height": h, "upscale_resolution": latent_side(w, h)},
                            "control": "" if (w, h) == REF else f"AREA/{case}/{ref_variant}"})
    return out


def describe(exp: dict, args: dict | None = None, control_args: dict | None = None) -> str:
    """What a variant changes vs the 768×432 reference, in words."""
    if not exp or (exp.get("width"), exp.get("height")) == REF:
        return "no change (reference render)"
    return f"first pass {exp['width']}×{exp['height']} · latent pass {exp['upscale_resolution']} px long side"


# ---------------------------------------------------------------------------
# Plain-language explainers for the review page (tools/batch_review.py reads these directly)
# ---------------------------------------------------------------------------

CASES = {
    "hd_regions": "hd_regions · q1's inputs: 3 colour-region styles + Canny 0.45 + img2img from the GIF (denoise 0.8, "
                  "so 8 steps) · 7 s",
    "hd_scribble": "hd_scribble · q2's inputs: Scribble 0.7 (scribble stretched to the frame) · 5 styles in moving "
                   "stripes · 10 steps · 7 s",
}

_LOOK = ("Rate 1–5 on look alone: coherence, detail, repeated/duplicated content, mush, motion. Sizes differ, so "
         "there is no pixel flip; judge each on its own. The first-pass toggle shows the size under test before the "
         "latent pass and ESRGAN smooth it over.")
GUIDE = {
    "AREA": ("Same ≈16:9 shape, more or fewer pixels in the first pass (the diffusion pass that invents the image). "
             "SD1.5 learned at 512², AnimateDiff at even less: too small loses detail, too big tends to repeat "
             "content. The latent pass and ESRGAN then take every size to 1920 px wide.", _LOOK),
    "ASPECT": ("Same pixel count as 768×432, different shapes, from square to 3:1 and portrait. If wide or tall frames "
               "look worse, production could render near 16:9 and stretch to the target afterwards.", _LOOK),
    "SQUARE": ("Square first passes: 512² is SD1.5's training size, 640² the spec default, 768² ≈ 1024×576's pixel "
               "count.", _LOOK),
    "GRID": ("Same size as a neighbour, but both sides on a 64-px grid (768×448 vs 768×432, 640×384 vs 640×368): "
             "tests whether the UNet's internal padding of odd latent sizes hurts.", _LOOK),
}

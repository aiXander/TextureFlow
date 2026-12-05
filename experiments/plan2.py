"""Experiment batch 2 (results: docs/reference/benchmarks.md): what batch 1's small renders couldn't settle, at 16:9 HD.

Same job shape and helpers as `plan.py` (batch 1); `lab.py::batch --plan plan2` renders it, `tools/batch_review.py`
reads the plan named in the batch's manifest. Knobs are relative to the defaults at 880001f (batch 1's adoptions:
cfg 1.0, ControlNet end 0.6, fast Nomos upscaler, no Yogi embedding).

Cases: q1 / q2's inputs re-sized to 16:9 finals (1024×576 first pass, the WZRD skill's 16:9 size; latent pass 1280
+ ESRGAN → exactly 1920×1080), 7 s each (Xander: enough to judge; still 3+ context windows, so window-seam jitter,
batch 1's S2 lesson, can show).
"""

from __future__ import annotations

from experiments.plan import (  # noqa: F401 — the batch runner and the page call these through this module
    CN_PP_CANNY, CN_PP_SEG, CN_V11_SEG, VAE_FT_MSE, control_key, describe, job_key, warmup_renders,
)
from tflab import cases

HD = {"output_width": 1920, "output_height": 1080, "density": 1024 * 576 / 1e6, "use_upscale": True,
      "upscale_resolution": 1280, "upscale_esrgan": True}

TITLE = "experiment batch 2 · HD 16:9"

ABOUT = {
    "control": "Today's defaults at HEAD, one render per HD case: the reference column of every group.",
    "S4": "Latent upscale pass: resolution {1024, 1280, 1536} × steps {3, 4, 6}, cfg 1.0. Control = 1280 · 4.",
    "Q3a": "ControlNet++ canny vs today's v1.1 canny, on hd_regions.",
    "Q3b": "Segmentation ControlNets fed color_canny.gif's colours directly; reference column = hd_regions' canny.",
    "Q8": "VAE: the checkpoint's baked VAE (control) vs vae-ft-mse.",
}
FOCUS = {g: "output_video" for g in ABOUT}


def base_cases() -> dict[str, tuple[dict, dict]]:
    q = cases.quick_cases()
    (a1, f1), (a2, f2) = q["q1_regions_img2img"], q["q2_scribble_5styles"]
    return {"hd_regions": ({**a1, **HD, "n_seconds": 7}, f1),
            "hd_scribble": ({**a2, **HD, "n_seconds": 7}, f2)}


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
        for res in (1024, 1280, 1536):
            for steps in (3, 4, 6):
                if (res, steps) == (1280, 4):
                    continue  # = the control
                add("S4", c, f"r{res}_s{steps}", f"latent pass {res} px · {steps} steps", {"upscale_steps": steps},
                    {"upscale_resolution": res})
    add("Q3a", "hd_regions", "cnpp_045", "ControlNet++ canny @ 0.45", {"controlnet_model": CN_PP_CANNY})
    add("Q3a", "hd_regions", "cnpp_03", "ControlNet++ canny @ 0.3", {"controlnet_model": CN_PP_CANNY},
        {"controlnet_strength1": 0.3})
    add("Q3a", "hd_regions", "v11_03", "v1.1 canny @ 0.3", None, {"controlnet_strength1": 0.3})
    for name, model in (("v11seg", CN_V11_SEG), ("cnppseg", CN_PP_SEG)):
        for s in (0.45, 0.7):
            add("Q3b", "hd_regions", f"{name}_{s:g}",
                f"{'v1.1' if name == 'v11seg' else 'ControlNet++'} seg @ {s:g}",
                {"controlnet_model": model, "hint": "raw"}, {"controlnet_strength1": s})
    for c in bc:
        add("Q8", c, "ftmse", "vae-ft-mse", {"vae": VAE_FT_MSE})
    return out


# ---------------------------------------------------------------------------
# Plain-language explainers for the review page (tools/batch_review.py reads these directly)
# ---------------------------------------------------------------------------

CASES = {
    "hd_regions": "hd_regions · q1's inputs at 16:9: color_canny.gif's 3 flat colours become 3 style regions (crowd, "
                  "lava, clover) + Canny ControlNet 0.45 + img2img from the GIF (denoise 0.8) · 1024×576 → 1920×1080 "
                  "· 7 s · 8 steps",
    "hd_scribble": "hd_scribble · q2's inputs at 16:9: scribble.gif → Scribble ControlNet 0.7 · 5 styles moving in "
                   "horizontal stripes · 1024×576 → 1920×1080 · 7 s · 6 steps",
}

GUIDE = {
    "control": ("Today's pipeline at HEAD (batch 1's adoptions included). Every other group puts its variants next "
                "to these.", "Nothing to judge here; use it to get a feel for each case."),
    "S4": ("Before ESRGAN, the latent upscale pass re-renders every frame at a higher resolution (today 1280 px, "
           "4 steps) to add detail; ESRGAN then doubles it and shrinks to 1920. The grid trades that pass's "
           "resolution against its number of steps.",
           "Click a video: space freezes a frame, ← / → flips the variants on it, Z zooms into fine texture: "
           "crispness, mush, invented detail; 1–5 (or click the stars) rates and the row re-sorts by rating. "
           "Then the seconds: the 'upscale_pass' stage is most of the render."),
    "Q3a": ("ControlNet++ is a retrained version of the Canny edge ControlNet that follows edges more faithfully.",
            "Shape chip vs the control at the same strength, and whether 0.3 gives today's shape with freer texture. "
            "Then freeze a frame full screen (click, space) and flip variants."),
    "Q3b": ("A segmentation ControlNet reads flat colour areas as object classes instead of edges. Fed the GIF's "
            "colours directly, it could follow the regions themselves rather than their outlines. The GIF's colours "
            "aren't the classes the net was trained on, which is exactly what this tests.",
            "Do the regions read as distinct shapes/materials? Compare against the Canny control on a frozen frame."),
    "Q8": ("Each checkpoint ships its own VAE (the decoder that turns latents into pixels). vae-ft-mse is the "
           "standard, sharper SD1.5 decoder; juggernaut's baked one looks like the older ft-EMA.",
           "Only fine texture changes: click a video, freeze (space), zoom (Z), flip control ↔ ft-mse with ← / →."),
}

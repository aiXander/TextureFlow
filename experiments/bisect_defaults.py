"""Which of batch 1's departures from the graph costs the HD look? (Xander, 2026-10-22, on the before/after
`20261022-orig-vs-lab`: "the original looks a lot better".) Lab at today's defaults on hd_regions (same args as that
before/after) with each `pipeline.REFERENCE_EXP` departure put back one at a time, plus all of them at once
(= the graph's choices on the lab code: the code-only speedup at equal settings). The original graph's render is
copied in afterwards as a card of its own. `lab.py::batch --plan bisect_defaults --stamp 20261022-bisect`.
"""

from __future__ import annotations

from experiments.plan import control_key, describe, job_key, warmup_renders  # noqa: F401
from experiments.plan2 import base_cases
from experiments.plan2b import CASES  # noqa: F401
from tflab.pipeline import REFERENCE_EXP

TITLE = "bisect: which default costs the HD look"

REVERT = {  # variant -> (label, exp putting the graph's value back)
    "cfg15": ("cfg 1.5 (graph) instead of 1.0",
              {"cfg": REFERENCE_EXP["cfg"], "upscale_cfg": REFERENCE_EXP["upscale_cfg"]}),
    # Xander's follow-up on the ratings (cfg15 4/5, every other single revert 2/5): does cfg 1.5 on only the first
    # half of the first pass keep the look? hd_regions samples 8 effective steps (img2img), so the first 4; the latent
    # pass keeps today's cfg 1.0. Exactly 1.0 skips the uncond pass, so the second half costs what today's does.
    "cfg15_half": ("cfg 1.5 for the first 4 of 8 steps, then 1.0 (latent pass 1.0)",
                   {"cfg": REFERENCE_EXP["cfg"], "cfg_hi_steps": 4}),
    # Xander: cfg15_half is "def better"; does a stronger early cfg push further? (2/3 of 8 steps rounds to 5)
    "cfg20_half": ("cfg 2.0 for the first 4 of 8 steps, then 1.0 (latent pass 1.0)", {"cfg": 2.0, "cfg_hi_steps": 4}),
    "cfg20_two3": ("cfg 2.0 for the first 5 of 8 steps, then 1.0 (latent pass 1.0)", {"cfg": 2.0, "cfg_hi_steps": 5}),
    # Xander settled on cfg 1.5 for the first 2/3 of the steps, then 0.7 (spec 1.4.0 args cfg / cfg_fraction /
    # upscale_cfg). cfg15 / cfg20_* above rendered before those args existed: cfg throughout / cfg_hi_steps.
    "cfg15_two3": ("cfg 1.5 for the first 5 of 8 steps (cfg_fraction 0.67), then 1.0", {"cfg_fraction": 0.67}),
    "default_07": ("new default: cfg 1.5 for the first 6 of 8 steps (cfg_fraction 0.7), then 1.0", {}),
    "cn_end1": ("ControlNet to the end (graph) instead of 60 %", {"cn_end_percent": REFERENCE_EXP["cn_end_percent"]}),
    "realesrgan": ("RealESRGAN (graph) instead of Nomos", {"esrgan_model": REFERENCE_EXP["esrgan_model"]}),
    "yogi": ("Yogi negative embedding (graph)", {"negative": REFERENCE_EXP["negative"]}),
    "no_levels": ("auto levels off (graph)", {"auto_levels": 0}),
    "up4": ("latent pass 4 steps (graph) instead of 6", {"upscale_steps": REFERENCE_EXP["upscale_steps"]}),
    "all": ("all of the graph's choices (≈ the original, lab code)", dict(REFERENCE_EXP)),
}

ABOUT = {
    "control": "The lab at today's defaults (n_steps 10, latent pass 1024 · 6, cfg 1.0, ControlNet end 0.6, Nomos, "
               "auto levels).",
    "BISECT": "Today's defaults with one of batch 1's changes put back to the original graph's value; 'all' = every "
              "one of them; 'original' = the original ComfyUI graph itself (H100).",
}
FOCUS = {g: "output_video" for g in ABOUT}

GUIDE = {
    "control": ("Today's defaults at HEAD.", "Nothing to judge here."),
    "BISECT": ("Each card puts one of batch 1's changes back to the original graph's value, on today's defaults "
               "otherwise. The one that brings back the original's detail is the culprit; 'all' should look like "
               "'original' (same choices, lab code), and its seconds are the code-only speedup at equal settings.",
               "Which card gets the original's fine detail and depth back? Flip on a frozen frame vs the control."),
}


def jobs() -> list[dict]:
    a, f = base_cases()["hd_regions"]
    args = {k: v for k, v in a.items() if k not in ("n_steps", "upscale_resolution")}  # today's defaults
    out = [{"group": "control", "case": "hd_regions", "variant": "control", "label": "today's defaults (HEAD)",
            "args": args, "files": f, "exp": {}, "control": ""}]
    for v, (label, exp) in REVERT.items():
        out.append({"group": "BISECT", "case": "hd_regions", "variant": v, "label": label, "args": args, "files": f,
                    "exp": exp, "control": "hd_regions"})
    return out

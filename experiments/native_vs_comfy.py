"""ComfyUI exit phase 3 sign-off (Xander, 2026-10-22: "just do two regular renders and prepare a sbs view"): the
two HD cases at today's defaults, rendered through the ComfyUI nodes (what production ran until now) and through
tflab/native (the new default). Expect the first pass pixel-identical (the native gate) and the final video at
RIFE's noise floor. Every container warms both paths first, so both arms see the same VRAM and no first loads.
`lab.py::batch --plan native_vs_comfy --stamp 20261022-native --workers 2`.
"""

from __future__ import annotations

from experiments.plan import control_key, describe, job_key  # noqa: F401
from experiments.plan import warmup_renders as _warmups
from experiments.plan2 import base_cases
from experiments.plan2b import CASES  # noqa: F401

TITLE = "native denoiser vs ComfyUI nodes"

ABOUT = {
    "control": "The ComfyUI nodes (production until today) at today's defaults.",
    "NATIVE": "The same render with steps 6–12 in plain PyTorch (tflab/native), the new default.",
}
FOCUS = {g: "output_video" for g in ABOUT}

GUIDE = {
    "control": ("The old path: the diffusion steps run ComfyUI's own node code.", "Nothing to judge here."),
    "NATIVE": ("The new path: the same diffusion rewritten in plain PyTorch, no ComfyUI. The first pass should be "
               "pixel-identical to the control; the final video differs only by RIFE's frame-interpolation noise.",
               "Flip against the control on a frozen frame: anything that isn't the same look is a regression."),
}


def warmup_renders() -> list[tuple]:
    """plan.py's two tiny warm-ups, once per path: both model sets loaded on every container."""
    return [(a, f, {"native": n}) for n in (False, True) for a, f in _warmups()]


def jobs() -> list[dict]:
    out = []
    for case, (a, f) in base_cases().items():
        args = {k: v for k, v in a.items() if k not in ("n_steps", "upscale_resolution")}  # today's defaults
        out.append({"group": "control", "case": case, "variant": "control", "label": "ComfyUI nodes (before)",
                    "args": args, "files": f, "exp": {"native": False}, "control": ""})
        out.append({"group": "NATIVE", "case": case, "variant": "native", "label": "native PyTorch (new default)",
                    "args": args, "files": f, "exp": {}, "control": case})
    return out

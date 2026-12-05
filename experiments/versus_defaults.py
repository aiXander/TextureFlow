"""Review-page explainers for the before/after of 2026-10-22: the original ComfyUI graph (frozen reference) vs the
lab at today's defaults, hd_regions inputs, same resolution / steps / latent-pass size via args (the graph keeps its
own cfg 1.5, Yogi negative, RealESRGAN, ControlNet end 1.0, latent-pass steps 4; it has no auto levels). Rendered
by a one-off script (not `lab.py::batch`) into the batch layout (docs/reference/lab.md, "Reusing the review UI").
"""

from __future__ import annotations

from experiments.plan import describe  # noqa: F401
from experiments.plan2b import CASES  # noqa: F401

TITLE = "original ComfyUI graph vs lab defaults"

GUIDE = {
    "VERSUS": ("Left/reference = the original ComfyUI workflow (H100: it doesn't run on Blackwell) with the same "
               "size, first-pass steps and latent-pass size as today's defaults; the other card = the lab pipeline "
               "at today's defaults on the RTX PRO 6000 (production's GPU). Render seconds exclude container start.",
               "Overall look, black floor, detail at 1920×1080; flip on a frozen frame."),
}

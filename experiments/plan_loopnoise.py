"""Loop noise (docs/reference/pipeline.md "Loop noise", Xander 2026-10-22): diffusion noise correlated in time
and periodic over the loop, mixed in as √(1−ρ)·today's + √ρ·periodic (exp `loop_noise`,
tflab/native/sampling.py::periodic_noise).

Probes on q1 reshaped the spec's grid: (1) without a diffusion mask the start noise is a no-op (step 0's result is
thrown away, see sampling.sample), so "start only" here means the first LCM re-noise (`per_step: 1`), the noise the
render actually starts from; (2) mixing every step's re-noise breaks the image from ρ ≈ 0.25 (AnimateDiff can't
denoise noise that doesn't average out across frames), so that mode only gets the low end. Cases: q1, q2 and
bench_hd_15s (15 s, latent pass + ESRGAN, where window seams show). `lab.py::batch --plan plan_loopnoise`
(stamp 20261022-loop-noise).
"""

from __future__ import annotations

from experiments.plan import control_key, job_key, warmup_renders  # noqa: F401
from tflab import cases

TITLE = "loop noise · noise tied together around the loop"

START = (0.25, 0.5, 0.75)  # ρ, first re-noise only
EVERY = (0.05, 0.1)        # ρ, every re-noise


def base_cases() -> dict[str, tuple[dict, dict]]:
    q = cases.quick_cases()
    return {"q1": q["q1_regions_img2img"], "q2": q["q2_scribble_5styles"], "hd15": cases.bench_hd_15s()}


def jobs() -> list[dict]:
    """Every render of the batch, controls first."""
    bc = base_cases()
    out: list[dict] = []

    def add(group, case, variant, label, exp=None):
        a, f = bc[case]
        out.append({"group": group, "case": case, "variant": variant, "label": label, "args": a, "files": f,
                    "exp": exp or {}, "control": "" if group == "control" else case})

    for c in bc:
        add("control", c, "control", "today (HEAD)")
    for c in bc:
        for rho in START:
            add("START", c, f"rho{rho:g}", f"ρ {rho:g} · start", {"loop_noise": {"rho": rho, "per_step": 1}})
    add("START", "hd15", "rho0.5_latent", "ρ 0.5 · start · + latent pass",
        {"loop_noise": {"rho": 0.5, "per_step": 1, "latent_pass": True}})
    for c in bc:
        for rho in EVERY:
            add("EVERY", c, f"rho{rho:g}", f"ρ {rho:g} · every step", {"loop_noise": {"rho": rho, "per_step": True}})
    return out


def describe(exp: dict, args: dict | None = None, control_args: dict | None = None) -> str:
    """What a variant changes vs today, in words."""
    ln = (exp or {}).get("loop_noise")
    if not ln:
        return "no change (reference render)"
    where = "the start noise" if ln.get("per_step") == 1 else "every step's noise"
    extra = " + the latent pass's start noise" if ln.get("latent_pass") else ""
    return f"{ln['rho']:.0%} of {where}{extra} is loop noise (smooth, periodic over the loop)"


# ---------------------------------------------------------------------------
# Plain-language explainers for the review page (tools/batch_review.py reads these directly)
# ---------------------------------------------------------------------------

ABOUT = {
    "START": "Loop noise in the start noise only (the first re-noise), ρ 0.25 / 0.5 / 0.75.",
    "EVERY": "Loop noise in every step's re-noise, low ρ only (0.05 / 0.1); from 0.25 it breaks the image.",
}
FOCUS = {"START": "first_pass_video", "EVERY": "first_pass_video"}

CASES = {
    "q1": "q1 · 3 colour-region styles + Canny + img2img from the GIF (denoise 0.8, 8 steps) · 6 s · 640×480",
    "q2": "q2 · Scribble + 5 styles in moving stripes · txt2img · 6 s",
    "hd15": "bench_hd_15s · 15 s · 3 styles · Scribble on the ring shape · latent pass to 1280 + ESRGAN → 1920",
}

_LOOK = ("Rate 1–5 on motion and look: is the motion calmer / more flowing around the loop (good), or frozen, "
         "smeared or mushy (bad)? Does the image stay as crisp as today? The jerk number under each card is the "
         "motion-smoothness measure (lower = smoother); compare it with the control's.")
GUIDE = {
    "START": ("Today every frame starts from its own independent random noise; all coherence comes from AnimateDiff. "
              "Here a share ρ of the start noise is one smooth pattern that drifts once around the loop, so "
              "neighbouring frames start from similar noise: expect calmer, slower-morphing motion, and different "
              "content (it is a different random draw). Only the start is changed; the sampler's later noise is "
              "today's. The hd15 row has one extra card that also ties the latent pass's start noise together.",
              _LOOK),
    "EVERY": ("Same idea, but every sampling step's fresh noise gets the loop-noise share, not just the start. This "
              "is the stronger lever: at ρ 0.25 the image already falls apart into noisy texture, so only small "
              "shares are shown.", _LOOK),
}

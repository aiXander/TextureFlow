"""NAG guidance (idea S1 of the pipeline-ideas review, Xander 2026-10-22; adopted, docs/reference/native.md
"Guidance: NAG"): can Normalized
Attention Guidance inside the cross-attentions keep the look cfg 1.6 gives on the early steps, at cfg 1.0's cost
(one UNet pass per step instead of two)?

Two HD cases (`plan2.base_cases`: 1024×576 first pass, latent pass 1280 + ESRGAN, 7 s), 8 variants each = 16 renders,
plus the `stronger` follow-up group (4 variants × 2 = 8) after Xander's first ratings.
The control is today's defaults (cfg 1.6 on the first 70 % of first-pass steps, then 1.0). Every NAG variant runs at
cfg 1.0 (no uncond pass) with NAG on the first 70 % of first-pass steps, τ 2.5, α 0.375 (the paper's SD1.5 values).
`lab.py::batch --plan plan_nag` (stamp 20261022-nag-guidance).
"""

from __future__ import annotations

from experiments.plan import control_key, job_key, warmup_renders  # noqa: F401
from experiments.plan2 import base_cases

TITLE = "NAG guidance · cfg's look at one UNet pass per step"

# Rendered before spec 2.0.0 made NAG the default; "guidance": "cfg" keeps every job's meaning at HEAD (today = the old
# cfg schedule, NAG variants = cfg 1.0 + their own nag dict). Re-running re-renders (new fingerprints).
TODAY = {"guidance": "cfg"}
BASE = {**TODAY, "cfg": 1.0}
NAG = {"tau": 2.5, "alpha": 0.375, "fraction": 0.7}
VARIANTS = [  # (group, variant, label, exp)
    ("baseline", "cfg1", "cfg 1.0 throughout, no guidance", BASE),
    ("strength", "all_s1.5", "NAG φ 1.5 · text + IP", {**BASE, "nag": {**NAG, "scale": 1.5, "where": "all"}}),
    ("strength", "all_s2", "NAG φ 2 · text + IP", {**BASE, "nag": {**NAG, "scale": 2, "where": "all"}}),
    ("strength", "all_s3", "NAG φ 3 · text + IP", {**BASE, "nag": {**NAG, "scale": 3, "where": "all"}}),
    ("where", "ip_s2", "NAG φ 2 · IP-Adapter only", {**BASE, "nag": {**NAG, "scale": 2, "where": "ip"}}),
    ("where", "text_s2", "NAG φ 2 · text only", {**BASE, "nag": {**NAG, "scale": 2, "where": "text"}}),
    ("where", "all_s2_lp", "NAG φ 2 · text + IP · also in the latent pass",
     {**BASE, "nag": {**NAG, "scale": 2, "where": "all", "latent_pass": True}}),
    # follow-up after Xander's ratings (hd_regions rose 1 → 2 → 3 with φ 1.5 → 2 → 3; still under today's 4)
    ("stronger", "all_s4", "NAG φ 4 · text + IP", {**BASE, "nag": {**NAG, "scale": 4, "where": "all"}}),
    ("stronger", "all_s5", "NAG φ 5 · text + IP (ComfyUI-NAG's default)",
     {**BASE, "nag": {**NAG, "scale": 5, "where": "all"}}),
    ("stronger", "all_s3_a05", "NAG φ 3 · α 0.5 · text + IP",
     {**BASE, "nag": {**NAG, "scale": 3, "alpha": 0.5, "where": "all"}}),
    ("stronger", "all_s3_f1", "NAG φ 3 · on every step · text + IP",
     {**BASE, "nag": {**NAG, "scale": 3, "fraction": 1.0, "where": "all"}}),
    # follow-up 3 (Xander: NAG should be "cfg-1.5-everywhere quality at cfg-1.0 speed"): NAG on every step of both
    # passes, against today's default
    ("everywhere", "all_s4_everywhere", "NAG φ 4 · every first-pass step + latent pass",
     {**BASE, "nag": {**NAG, "scale": 4, "fraction": 1.0, "where": "all", "latent_pass": True}}),
]

SEEDS = (1, 2)
NAG4 = {**BASE, "nag": {**NAG, "scale": 4, "where": "all"}}

ABOUT = {
    "control": "Today's defaults: cfg 1.6 on the first 70 % of first-pass steps (two UNet passes per step), then 1.0.",
    "baseline": "cfg 1.0 throughout: the speed NAG is aiming for, without any guidance (the bisect rated it 2 vs 4).",
    "strength": "NAG at cfg 1.0 on text + IP-Adapter, guidance strength φ 1.5 / 2 / 3.",
    "where": "NAG φ 2 on only the IP-Adapter part, only the text part, or text + IP also in the latent upscale pass.",
    "everywhere": "Follow-up 3: NAG φ 4 on every step of the first pass and of the latent pass vs today's default.",
    "seeds": "Follow-up 2: today vs NAG φ 4 on seeds 1 and 2 (the rest of the batch is seed 7).",
    "stronger": "Follow-up: φ 4 / 5, φ 3 with α 0.5 (more of the guided features blended in), φ 3 on every step.",
}
FOCUS = {g: "output_video" for g in ABOUT}


def jobs() -> list[dict]:
    """The two controls first, then 7 variants per case against them."""
    bc = base_cases()
    out = [{"group": "control", "case": c, "variant": "control", "label": "today (cfg 1.6 on 70 % of steps)",
            "args": a, "files": f, "exp": TODAY, "control": ""} for c, (a, f) in bc.items()]
    for group, variant, label, exp in VARIANTS:
        for c, (a, f) in bc.items():
            out.append({"group": group, "case": c, "variant": variant, "label": label, "args": a, "files": f,
                        "exp": exp, "control": c})
    # follow-up 2 ("still very hard to compare"): NAG changes the composition, so one seed confounds look with
    # layout; today vs NAG φ 4 on two more seeds (the batch's seed 7 is the third)
    for seed in SEEDS:
        for c, (a, f) in bc.items():
            sa = {**a, "seed": seed}
            out.append({"group": "seeds", "case": c, "variant": f"today_seed{seed}", "label": f"today · seed {seed}",
                        "args": sa, "files": f, "exp": TODAY, "control": ""})
            out.append({"group": "seeds", "case": c, "variant": f"all_s4_seed{seed}", "label": f"NAG φ 4 · seed {seed}",
                        "args": sa, "files": f, "exp": NAG4, "control": f"seeds/{c}/today_seed{seed}"})
    return out


def describe(exp: dict, args: dict | None = None, control_args: dict | None = None) -> str:
    """What a variant changes vs today's render, in words."""
    if not exp or exp == TODAY:
        return "no change (today's render: cfg 1.6 on the first 70 % of first-pass steps)"
    nag = exp.get("nag")
    if not nag:
        return "cfg 1.0 on every step: one UNet pass per step, no guidance"
    where = {"all": "text + IP-Adapter", "ip": "IP-Adapter only", "text": "text only"}[nag["where"]]
    lp = ", also in the latent pass" if nag.get("latent_pass") else ""
    return (f"cfg 1.0 + NAG φ {nag['scale']:g} (τ {nag['tau']:g}, α {nag['alpha']:g}) on {where}, first "
            f"{nag['fraction']:.0%} of steps{lp}")


# ---------------------------------------------------------------------------
# Plain-language explainers for the review page (tools/batch_review.py reads these directly)
# ---------------------------------------------------------------------------

CASES = {
    "hd_regions": "hd_regions · q1's inputs: 3 colour-region styles + Canny 0.45 + img2img from the GIF (denoise 0.8, "
                  "so 8 steps) · 7 s",
    "hd_scribble": "hd_scribble · q2's inputs: Scribble 0.7 (scribble stretched to the frame) · 5 styles in moving "
                   "stripes · 10 steps · 7 s",
}

_LOOK = ("Rate 1–5 on look alone, against today's render (the control column): does it keep today's contrast, "
         "saturation and detail, or go milky / soft like cfg 1.0? Watch for burnt colours or noise at high φ. Same "
         "seed, so flipping to the control on one frozen frame shows exactly what moved.")
GUIDE = {
    "control": ("Today's look: the first 70 % of the diffusion steps run cfg 1.6, i.e. the UNet runs twice per step "
                "(with the style images, and with a black image + the negative prompt) and the result is pushed away "
                "from the second. That doubles those steps' cost.", _LOOK),
    "baseline": ("cfg 1.0 on every step: one UNet pass per step, ≈ 30 % faster sampling, but no push away from the "
                 "negative. This is what NAG must beat.", _LOOK),
    "strength": ("NAG (Normalized Attention Guidance) does the same push inside each cross-attention layer instead of "
                 "running the UNet twice: it attends to both the positive (style images, empty prompt) and the "
                 "negative (black image, negative prompt), extrapolates away from the negative by φ, and caps how "
                 "far the features may move (τ). Higher φ = stronger push.", _LOOK),
    "where": ("Which part of the cross-attention gets pushed: only the style images (IP-Adapter), only the text "
              "(empty prompt vs the negative prompt), or both and also during the latent upscale pass.", _LOOK),
    "everywhere": ("NAG wherever guidance could go: every first-pass step and the latent upscale pass, at φ 4, still "
                   "one UNet pass per step. Today's default only guides the first 70 % of first-pass steps.", _LOOK),
    "seeds": ("NAG changes the composition, not only the look, so one seed compares two different pictures. Here "
              "today and NAG φ 4 on two more seeds: judge which look you prefer across seeds, not per picture. "
              "Easiest in the side-by-side videos (sbs_<case>.mp4 in the batch folder).", _LOOK),
    "stronger": ("Your first ratings rose with NAG strength on hd_regions (φ 1.5 / 2 / 3 → 1 / 2 / 3, today 4), so: "
                 "stronger pushes (φ 4, φ 5 = the NAG authors' default), a larger share of the pushed features "
                 "(α 0.5 instead of 0.375), and NAG on every step instead of the first 70 % (same cost per step).",
                 _LOOK),
}

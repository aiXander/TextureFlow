"""Style fields, phases 1–3 (docs/TODO/style-fields.md; Xander 2026-10-22: "smooth transitions in IP-adapter
conditioning space between the style image regions" + whole-frame A → B → A over the loop). Capped at 12 renders.

- `base`: q1 / q2 rendered at commit 03a32e9, before any style-fields code (2 renders); each `control` (the same case
  at the style-fields commit, every knob unset) is scored against it, so its vs_control chip is the identity gate.
- `soft` (exp `style_softness`, the k-means mask blur as a fraction of the short side; today 0.1) and `tokens`
  (exp `style_blend` "tokens": one softmax over every style's tokens, biased per pixel by log(mask)) on q2 / q1.
- `crossfade` (exp `style_paths` "crossfade": the whole frame cycles A → B → A over the loop): blended by attention
  (two slots, cosine envelopes on their masks) vs by embedding (one slot whose IP tokens are lerped / slerped per
  frame).
`lab.py::batch --plan plan_style --workers 1` (stamp 20261022-style-fields). No warm-up renders (render cap): the first
render of each run pays the cold model loads.
"""

from __future__ import annotations

from experiments.plan import control_key, job_key  # noqa: F401
from tflab import cases

TITLE = "style fields · soft borders, blending in conditioning space, A → B → A crossfades"


def warmup_renders() -> list[tuple[dict, dict]]:
    return []  # the 12-render cap: no warm-up renders (one container, workers 1)


def all_cases() -> dict[str, tuple[dict, dict]]:
    q = cases.quick_cases()
    q2a, _ = q["q2_scribble_5styles"]
    xf = cases._case(["crowd", "lava"], ["scribble.gif"], **{k: v for k, v in q2a.items()
                                                              if k not in ("images", "use_upscale", "upscale_esrgan",
                                                                           "seed")})
    return {"q1": q["q1_regions_img2img"], "q2": q["q2_scribble_5styles"],
            "xf": ({**xf[0], "n_seconds": 6}, xf[1])}


SPACE = [  # (case, group, variant, label, exp)
    ("q2", "soft", "soft0", "q2 · hard borders (softness 0)", {"style_softness": 0}),
    ("q2", "soft", "soft03", "q2 · wide borders (softness 0.3)", {"style_softness": 0.3}),
    ("q2", "tokens", "tok01", "q2 · tokens blend · softness 0.1 (today's width)", {"style_blend": "tokens"}),
    ("q2", "tokens", "tok03", "q2 · tokens blend · softness 0.3", {"style_blend": "tokens", "style_softness": 0.3}),
    ("q1", "tokens", "tok025", "q1 · tokens blend · softness 0.25", {"style_blend": "tokens", "style_softness": 0.25}),
]
CROSSFADE = [  # (variant, label, exp)
    ("lerp", "crossfade by embedding · lerp", {"style_paths": "crossfade", "style_path_blend": "lerp"}),
    ("slerp", "crossfade by embedding · slerp", {"style_paths": "crossfade", "style_path_blend": "slerp"}),
]


def jobs() -> list[dict]:
    cs = all_cases()
    out: list[dict] = []

    def add(group, case, variant, label, exp, control):
        a, f = cs[case]
        out.append({"group": group, "case": case, "variant": variant, "label": label, "args": a, "files": f,
                    "exp": exp, "control": control})

    for c in ("q1", "q2"):
        add("base", c, "base", f"{c} · before style fields (commit 03a32e9)", {}, "")
    for c in ("q1", "q2"):
        add("control", c, "control", f"{c} · today (style-fields code, every knob unset)", {}, f"base/{c}/base")
    for case, group, variant, label, exp in SPACE:
        add(group, case, variant, label, exp, case)
    add("crossfade", "xf", "attention", "crossfade by attention (two masked slots)",
        {"style_paths": "crossfade"}, "")
    for variant, label, exp in CROSSFADE:
        add("crossfade", "xf", variant, label, exp, "crossfade/xf/attention")
    # after Xander's ratings (spec 2.1.0: style_softness 0.3 + style_blend tokens by default, mapping_mode crossfade):
    # the new defaults must reproduce tok03 pixel for pixel; the crossfade arg renders what production will ship
    add("release", "q2", "defaults", "q2 · spec 2.1.0 defaults (no knobs): must equal tokens · softness 0.3", {},
        "tokens/q2/tok03")
    a, f = cs["xf"]
    out.append({"group": "release", "case": "xf", "variant": "crossfade_arg",
                "label": "crossfade as shipped: mapping_mode crossfade, tokens blend", "args": {**a,
                "mapping_mode": "crossfade"}, "files": f, "exp": {}, "control": "crossfade/xf/attention"})
    return out


def describe(exp: dict, args: dict | None = None, control_args: dict | None = None) -> str:
    exp = exp or {}
    if not exp:
        return "no change (reference render)"
    parts = []
    if "style_paths" in exp:
        how = exp.get("style_path_blend", "attention")
        parts.append(f"style path {exp['style_paths']!r}, blended by "
                     + ("attention (masked slots)" if how == "attention" else f"embedding ({how})"))
    if exp.get("style_blend") == "tokens":
        parts.append("tokens blend (one softmax over all styles' tokens)")
    if "style_softness" in exp:
        parts.append(f"border softness {exp['style_softness']} × short side (today 0.1)")
    return " · ".join(parts)


ABOUT = {
    "base": "q1 / q2 rendered at commit 03a32e9, before any style-fields code: the identity reference.",
    "control": "The same cases with the style-fields code and every knob unset: must be pixel-identical to base.",
    "soft": "Border width between style regions (k-means mask blur), as a fraction of the frame's short side.",
    "tokens": "Blending in conditioning space at the borders: one attention over all styles' tokens, weighted per "
              "pixel by the region masks, instead of a sum of one attention output per style.",
    "release": "Spec 2.1.0 defaults after Xander's ratings: soft borders 0.3 + tokens blend, crossfade as an arg.",
    "crossfade": "One region (the whole frame) going crowd → lava → crowd over the loop: blended by attention vs by "
                 "interpolating the IP-Adapter embedding (lerp / slerp).",
}
FOCUS = {g: "output_video" for g in ABOUT}

CASES = {
    "q1": "q1 · color_canny.gif's 3 flat colours become 3 style regions (crowd, lava, clover) + Canny ControlNet 0.45 "
          "+ img2img from the GIF (denoise 0.8) · 640×480 · 6 s · 8 steps",
    "q2": "q2 · scribble.gif → Scribble ControlNet 0.7 · 5 styles moving in horizontal stripes · 640² · 4.5 s · "
          "6 steps",
    "xf": "xf · q2's scribble shape and settings, 2 styles (crowd, lava) over the whole frame, crowd → lava → crowd "
          "over the 6 s loop",
}

GUIDE = {
    "release": ("Rendered after your ratings with the new production defaults (border softness 0.3, tokens blend) "
                "and the new mapping_mode crossfade, no lab knobs. The q2 render must be pixel-identical to "
                "'tokens · softness 0.3'; the crossfade uses the tokens blend, so it may differ from the attention "
                "crossfade.",
                "Is the shipped crossfade (tokens) as good as or better than the attention one?"),
    "base": ("The renders before this change, kept as the reference the controls are checked against.",
             "Nothing to judge: the control row next to it must say pixel-identical."),
    "control": ("Today's look with the new code in place and every new knob off.",
                "Nothing to judge; it's the reference column for the soft and tokens groups."),
    "soft": ("Each pixel's style weights come from blurring the hard k-means regions. Today the blur is 0.1 × the "
             "short side (43 px σ at 432 px). 0 = hard cut-outs, 0.3 = very wide gradients.",
             "Do borders read as a seam, a gradient, or mush? Do wide borders lose each style's identity?"),
    "tokens": ("Today a border pixel gets 'what style A suggests' plus 'what style B suggests', each weighted by its "
               "mask: two attention outputs summed. The tokens blend lets that pixel attend to A's and B's tokens in "
               "one softmax, weighted by the masks: a mix in conditioning space. Inside a region nothing changes.",
               "Look at the borders only: is there a real hybrid material between styles, or the same double "
               "exposure as today? Interiors should match the control."),
    "crossfade": ("All three go 100 % crowd → 50/50 → 100 % lava → back over the loop. Attention = both styles' "
                  "slots, their masks cross-faded (sum of outputs). Embedding = one slot whose style tokens are "
                  "interpolated per frame: lerp (straight line; at 50/50 a weaker style) or slerp (keeps the "
                  "tokens' length).",
                  "At the 50/50 moments: a real hybrid, mush, or a double exposure? Which one moves most smoothly?"),
}

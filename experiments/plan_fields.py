"""Style fields, the leftovers + phase 4 (docs/TODO/style-fields.md; Xander 2026-10-22: "render these now and then
give me a visual comparison html page"). Controls = production at spec 2.1.0 (soft borders 0.2 + tokens blend).

- `paths`: per-region style paths (exp `style_paths` "1>2, 3>4, 5": regions that cycle styles over the loop), never
  rendered before.
- `hold` / `clip`: the whole-frame crossfade (mapping_mode crossfade) with each style held before its fade (exp
  `style_hold`), and blended in CLIP space before the Resampler (exp `style_path_blend` "clip"). The batch
  20261022-style-fields crossfades read as the style they came from at the 50/50 frames; hold tests whether a
  sharper envelope makes the switch visible.
- `hd`: the tokens blend (production default) vs attention at HD 16:9 (hd_scribble), never compared at HD.
- `fields`: phase 4, exp `style_field`: regions generated as looping fields (flow_noise blobs, edge_grow bands along
  the frame border or a surface's outline) instead of band animation + k-means.
`lab.py::batch --plan plan_fields --workers 3` (stamp 20261022-fields).
"""

from __future__ import annotations

from experiments.plan import control_key, job_key  # noqa: F401
from tflab import cases

TITLE = "style fields · per-region paths, crossfade hold / CLIP blend, tokens at HD, procedural fields (phase 4)"

HD = {"output_width": 1920, "output_height": 1080, "density": 1024 * 576 / 1e6, "use_upscale": True,
      "upscale_esrgan": True, "n_seconds": 7}


def warmup_renders() -> list[tuple[dict, dict]]:
    return []


def all_cases() -> dict[str, tuple[dict, dict]]:
    q = cases.quick_cases()
    q2a, q2f = q["q2_scribble_5styles"]
    base = {k: v for k, v in q2a.items() if k not in ("images", "use_upscale", "upscale_esrgan", "seed")}
    xa, xf = cases._case(["crowd", "lava"], ["scribble.gif"], **base)
    ring_files = {**{k: v for k, v in q2f.items() if k.endswith(".jpg")},
                  "shape.png": (cases.TEST_INPUTS / "shape.png").read_bytes(),
                  "shape_inv.png": (cases.TEST_INPUTS / "shape_inv.png").read_bytes()}
    ring = {**q2a, "control_input": "shape.png", "diffusion_mask": "shape_inv.png", "n_seconds": 6}
    return {"q2": (q2a, q2f), "xf": ({**xa, "n_seconds": 6, "mapping_mode": "crossfade"}, xf),
            "ring": (ring, ring_files), "hd": ({**q2a, **HD}, q2f)}


def jobs() -> list[dict]:
    cs = all_cases()
    out: list[dict] = []

    def add(group, case, variant, label, exp, control=None):
        a, f = cs[case]
        out.append({"group": group, "case": case, "variant": variant, "label": label, "args": a, "files": f,
                    "exp": exp, "control": case if control is None else control})

    for c in cs:
        add("control", c, "control", f"{c} · production (spec 2.1.0 defaults)", {}, "")
    add("paths", "q2", "p12_34_5", "regions 1>2, 3>4, 5 (two regions cycle, one holds)", {"style_paths": "1>2, 3>4, 5"})
    add("paths", "q2", "p123_45", "regions 1>2>3, 4>5", {"style_paths": "1>2>3, 4>5"})
    add("hold", "xf", "hold05", "crossfade · hold 0.5 (half of each segment at 100 %)", {"style_hold": 0.5})
    add("hold", "xf", "hold08", "crossfade · hold 0.8 (short, fast fades)", {"style_hold": 0.8})
    add("clip", "xf", "clip", "crossfade blended in CLIP space (before the Resampler)",
        {"style_paths": "crossfade", "style_path_blend": "clip"})
    add("hd", "hd", "attention", "HD · attention blend (pre-2.1.0 borders, softness 0.2)", {"style_blend": "attention"})
    for kind in ("flow_noise", "edge_grow"):
        for soft in (0.1, 0.3):
            add("fields", "q2", f"{kind}_{str(soft).replace('.', '')}", f"{kind} · softness {soft}",
                {"style_field": kind, "style_softness": soft})
    add("fields", "ring", "edge_grow", "edge_grow along the Φ's outline · softness 0.1",
        {"style_field": "edge_grow", "style_softness": 0.1})
    add("fields", "ring", "flow_noise", "flow_noise around the Φ · softness 0.2", {"style_field": "flow_noise"})
    # after Xander's ratings (spec 2.3.0: mapping_mode flow_noise, args style_paths + style_hold 0.5): each arg must
    # reproduce its lab-knob render pixel for pixel, and q2 at the defaults must still equal its control
    for case, variant, label, args, control in [
            ("q2", "defaults", "q2 · spec 2.3.0 defaults: must equal the control", {}, "control/q2/control"),
            ("q2", "flow_noise_arg", "mapping_mode flow_noise + softness 0.1: must equal flow_noise · 0.1",
             {"mapping_mode": "flow_noise", "style_softness": 0.1}, "fields/q2/flow_noise_01"),
            ("q2", "paths_arg", "style_paths '1>2, 3>4, 5' + hold 0: must equal the paths render",
             {"style_paths": "1>2, 3>4, 5", "style_hold": 0.0}, "paths/q2/p12_34_5"),
            ("xf", "crossfade_hold", "crossfade at the new default hold 0.5: must equal hold 0.5", {},
             "hold/xf/hold05")]:
        a, f = cs[case]
        out.append({"group": "release", "case": case, "variant": variant, "label": label, "args": {**a, **args},
                    "files": f, "exp": {}, "control": control})
    return out


def describe(exp: dict, args: dict | None = None, control_args: dict | None = None) -> str:
    exp = exp or {}
    if not exp:
        return "production defaults (reference render)"
    parts = []
    if "style_field" in exp:
        parts.append(f"procedural field {exp['style_field']}")
    if "style_paths" in exp:
        parts.append(f"style paths {exp['style_paths']!r}, blend {exp.get('style_path_blend', 'attention')}")
    if "style_hold" in exp:
        parts.append(f"hold {exp['style_hold']}")
    if "style_blend" in exp:
        parts.append(f"style_blend {exp['style_blend']}")
    if "style_softness" in exp:
        parts.append(f"softness {exp['style_softness']}")
    return " · ".join(parts)


ABOUT = {
    "control": "Production at spec 2.1.0 (soft borders 0.2 + tokens blend), one per case: every group's reference.",
    "paths": "Per-region style paths: each k-means region cycles through its own styles over the loop and back.",
    "hold": "Whole-frame crossfade crowd → lava → crowd, each style held at 100 % before a shorter fade.",
    "clip": "Whole-frame crossfade with the mix done on CLIP's image features, before the IP-Adapter's Resampler.",
    "hd": "The tokens blend (production default) vs the old attention blend at HD 16:9 (1920×1080, 7 s).",
    "fields": "Phase 4: style regions generated as looping fields instead of grey bands + k-means.",
    "release": "Spec 2.3.0 after Xander's ratings: each new arg must reproduce its lab-knob render pixel for pixel.",
}
FOCUS = {g: "output_video" for g in ABOUT}
GROUP_ORDER = ["release", "fields", "paths", "hold", "clip", "hd", "control"]
GROUP_TITLES = {"fields": "Procedural style fields (phase 4)", "paths": "Per-region style paths",
                "hold": "Crossfade with hold", "clip": "Crossfade blended in CLIP space",
                "hd": "Tokens vs attention blend at HD", "release": "Spec 2.3.0 gate (args = knobs)"}
FOCUS["fields"] = FOCUS["paths"] = "mapping_motion_preview"

CASES = {
    "q2": "q2 · scribble.gif → Scribble ControlNet 0.7 · 5 styles (foam, vines, crowd, lava, clover) · 640² · 4.5 s",
    "xf": "xf · q2's scribble and settings, crowd ↔ lava over the whole frame (mapping_mode crossfade) · 6 s",
    "ring": "ring · shape.png (a Φ) → Scribble ControlNet, diffusion mask = everything but the Φ · q2's 5 styles · 6 s",
    "hd": "hd · q2's inputs at 16:9 HD: 1024×576 first pass → latent pass + ESRGAN → 1920×1080 · 7 s",
}

GUIDE = {
    "control": ("Today's production look for each case.", "Nothing to judge: the reference column."),
    "paths": ("Regions stay where k-means puts them, but each one cycles through its own list of styles over the "
              "loop: '1>2' = style 1 → 2 → 1. The mapping preview shades each region by its current style.",
              "Do regions visibly change material over the loop while the layout stays? Is a 3-style path too busy?"),
    "hold": ("The control crossfade is always moving (cosine all the way). Hold 0.5 keeps each style pure for half "
             "of its segment, then fades in the other half; 0.8 = mostly pure, quick switches.",
             "Does the switch become visible on time, or does the look still lag behind the weights?"),
    "clip": ("Instead of blending the two styles' finished IP tokens, the CLIP image features are mixed per frame and "
             "the Resampler turns that mix into tokens: the in-between is 'what one image between crowd and lava "
             "looks like' to the IP-Adapter.",
             "At the 50/50 moments: a real hybrid material, or the same as the control?"),
    "hd": ("Same render, two ways of mixing styles at the soft borders: tokens (production: one attention over all "
           "styles' tokens) vs attention (one attention per style, outputs summed).",
           "At HD, are the borders a hybrid material (tokens) or a double exposure (attention)? Interiors match."),
    "fields": ("The style regions no longer come from grey bands: flow_noise = drifting organic blobs; edge_grow = "
               "bands that follow the frame border (q2) or the Φ's outline (ring) and creep inward over the loop. "
               "Softness = border width as on production. Open the mapping preview to see the fields themselves.",
               "Which field gives the most usable layouts for projection? Is the motion of the regions too fast?"),
}

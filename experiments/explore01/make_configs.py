"""Explore batch 01: the config set for a ~6 h exploratory render run on the desktop RTX 3090.

Writes one JSON per render into experiments/explore01/configs/ (wiped first), rendered in filename order by
`tools/local_batch.py`. The spec an agent follows: docs/TODO/explore-batch-01.md.

    uv run experiments/explore01/make_configs.py          # regenerate configs/ + print the time estimate

Shared look (Xander, 2026-10-22): 12 first-pass steps, latent upscale ≥ 1024, no ESRGAN, output size = the
latent pass's size exactly (no final stretch), RIFE ×3 = 24 fps (less RAM / VRAM than ×4), h264 so every Mac
plays it. Tier 1 = run first, tier 3 = the first thing to drop if the calibrated estimate overshoots.

Config schema: id, group, tier, intent (why this render exists), varies (the one factor a sweep moves, else {}),
anchor (the id it is compared against, sweeps only), est_s, args (TextureFlow args, media by key), files
(key → repo-relative path).
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tflab.contract import snap_size  # noqa: E402

OUT = Path(__file__).resolve().parent / "configs"

SI = "test_inputs/style_images/"
STYLE_FILES = {  # key → file; key names say what the image is (family in brackets)
    "foam.jpg": SI + "297334a82bfaed6d39798350cf9cf2e4.jpeg",     # golden beach foam (warm)
    "ripples.jpg": SI + "462f97a1c7b798a779345a7274594fcc.jpg",   # gold rings on black (warm)
    "crowd.jpg": SI + "4e53fe9f168d029d71fab6dc70c80ea1.jpg",     # b/w crowd of heads (mono)
    "lava.jpg": SI + "8b7cf6fa04bee53eb9d6ebc12a9fdda1.jpg",      # orange fire wave + silhouette (warm)
    "vines.jpg": SI + "d5a51c365e18d46b2a65a950466ac4a5.jpeg",    # green beanstalk on grey (green)
    "clover.jpg": SI + "e009962c3ef89db31daa23b3325dc177.jpeg",   # clover on a dark stump (green)
}  # Xander, 2026-10-22: only these six as style images (the pyramid / Petra photos are shape inputs only)
CONTROL_FILES = {
    "phi.png": "test_inputs/shape.png",              # white Φ on black
    "phi_inv.png": "test_inputs/shape_inv.png",      # black Φ on white
    "regions.png": "test_inputs/regions.png",        # 3 flat colours: red / blue halves + green disc
    "wide.png": "test_inputs/wide.png",              # 2:1 b/w stripes + white disc
    "cross.png": "test_inputs/mask.png",             # white cross / X shape (used as diffusion mask)
    "person.jpg": "test_inputs/person.jpg",          # guitarist, portrait 2:3
    "pyramid.png": "test_inputs/upper/A.PNG",        # Chichen Itza at sunset (img2img / mask backdrop only)
    "petra.webp": "test_inputs/upper/B.WEBP",        # Petra's rock-cut facade (img2img / mask backdrop only)
    "color_canny.gif": "test_inputs/animations/color_canny.gif",  # pink 3D ring morphing, loops every 17 frames
    "scribble.gif": "test_inputs/animations/scribble.gif",        # b/w rotating X / bars, loops every 38 frames
    "bars.mp4": "test_inputs/mask.mp4",              # vertical white bars appearing on black, 512², 3 s
}
FILES = {**STYLE_FILES, **CONTROL_FILES}

JUG = "SD15/juggernaut_reborn.safetensors"
SUSHI = "SD15/darkSushiMixMix_225D.safetensors"
PROTO = "SD15/protogenV22Anime_protogenV22.safetensors"
MODEL_TAG = {JUG: "jug", SUSHI: "sushi", PROTO: "proto"}

PALETTES = {  # curated style sets, ordered so neighbouring regions contrast
    "goldfire": ["ripples.jpg", "lava.jpg", "foam.jpg"],
    "jungle": ["vines.jpg", "ripples.jpg", "clover.jpg"],
    "contrast": ["crowd.jpg", "lava.jpg", "clover.jpg"],
    "tide": ["foam.jpg", "clover.jpg", "crowd.jpg"],
    "elements": ["lava.jpg", "vines.jpg", "ripples.jpg", "clover.jpg"],
    "all6": ["foam.jpg", "vines.jpg", "crowd.jpg", "lava.jpg", "clover.jpg", "ripples.jpg"],
    "all6b": ["ripples.jpg", "clover.jpg", "foam.jpg", "lava.jpg", "crowd.jpg", "vines.jpg"],  # all6, reordered
}

BASE = {  # the shared high-quality look; every config overrides from here
    "n_steps": 12, "use_upscale": True, "upscale_esrgan": False, "upscale_resolution": 1280, "density": 0.4,
    "base_model": JUG, "n_seconds": 12.0, "output_codec": "h264", "rife_multiplier": 3, "auto_levels": 1.0,
    "nag_scale": 5.0, "motion_scale": 1.1, "loop_noise": 0.0, "use_controlnet1": False,
}
SWEEP_SEED = 1111  # every one-factor sweep shares it, so only the swept factor moves


def out_size(aspect: float, res: int) -> tuple[int, int]:
    """The latent pass's exact size (pipeline.latent_input): the pixel count of a 16:9 frame `res` wide."""
    return snap_size(aspect, res * res * 9 / 16)


# --- time model, fit on the 3090's bench_hd_15s (docs/reference/local-gpu.md) ---------------------------------
def estimate_s(a: dict) -> float:
    frames = round(a["n_seconds"] * 8)
    if a.get("control_input", "").endswith(".gif"):  # whole loops of the GIF, capped at 1.25× (pipeline step 1)
        n = 17 if "color_canny" in a["control_input"] else 38
        frames = min(-(-frames // n) * n, round(frames * 1.25))
    ow, oh = a["output_width"], a["output_height"]
    fw, fh = snap_size(ow / oh, a["density"] * 1e6)
    steps = max(4, round(a["n_steps"] * a.get("denoise", 1.0) ** 0.75))
    up_mp = ow * oh / 1e6
    sample = 0.215 * frames * steps * fw * fh / 1e6
    upscale = 0.276 * frames * 6 * 0.92 * (up_mp / 0.92) ** 1.2
    out_frames = frames * a["rife_multiplier"]
    rife_encode = out_frames * up_mp * (0.0465 + 0.084)
    return sample + upscale + rife_encode + 15 + (8 if a.get("use_controlnet1") else 0)


configs: list[dict] = []


def add(group: str, name: str, tier: int, intent: str, styles: list[str], *, aspect: float = 16 / 9,
        varies: dict | None = None, anchor: str | None = None, **over) -> str:
    a = {**BASE, **over}
    a["images"] = list(styles)
    a["output_width"], a["output_height"] = out_size(aspect, a["upscale_resolution"])
    for k in [k for k, v in a.items() if v is None]:
        del a[k]
    media = [a["images"], [a.get("control_input")], [a.get("diffusion_mask")]]
    keys = {k for group_ in media for k in group_ if k}
    cid = f"{len(configs) + 1:03d}_{group}_{name}"
    configs.append({"id": cid, "group": group, "tier": tier, "intent": intent, "varies": varies or {},
                    "anchor": anchor, "est_s": round(estimate_s(a)), "args": a,
                    "files": {k: FILES[k] for k in sorted(keys)}})
    return cid


# =============================================================================================================
# A. Free-running showcase: no shape input, curated palettes × the 3 checkpoints. The "what does it do on its own"
#    baseline and the richest source of plain-beauty renders.
for pal, mode in [("goldfire", "concentric_circles_outwards"), ("jungle", "flow_noise"),
                  ("contrast", "horizontal_stripes_up"), ("tide", "concentric_rectangles_inwards")]:
    for model in (JUG, SUSHI, PROTO):
        add("A-free", f"{pal}_{MODEL_TAG[model]}", 1,
            f"free run, palette {pal}, {mode}, checkpoint {MODEL_TAG[model]}", PALETTES[pal],
            base_model=model, mapping_mode=mode, seed=2000 + len(configs), varies={"base_model": model})

# B. Style mapping modes: same 4 styles, model and seed; only the motion pattern changes.
B_ANCHOR = add("B-mapping", "concentric_circles_outwards", 1, "mapping sweep anchor (production default mode)",
               PALETTES["elements"], n_seconds=10.0, seed=SWEEP_SEED,
               varies={"mapping_mode": "concentric_circles_outwards"})
for mode in ["concentric_circles_inwards", "concentric_rectangles_outwards", "pushing_segments_clockwise",
             "vertical_stripes_left", "horizontal_stripes_down", "crossfade", "flow_noise"]:
    add("B-mapping", mode, 1, f"mapping_mode {mode} vs the anchor", PALETTES["elements"], n_seconds=10.0,
        seed=SWEEP_SEED, mapping_mode=mode, varies={"mapping_mode": mode}, anchor=B_ANCHOR)

# C. Style fields: how regions meet (softness, blend) and regions that change material over the loop (paths/hold).
C_ANCHOR = add("C-fields", "soft0.2_tokens", 2, "style-fields anchor (defaults: softness 0.2, tokens)",
               PALETTES["elements"], n_seconds=10.0, seed=SWEEP_SEED, mapping_mode="vertical_stripes_left",
               varies={"style_softness": 0.2, "style_blend": "tokens"})
for soft, blend in [(0.0, "tokens"), (0.5, "tokens"), (0.2, "attention"), (0.5, "attention")]:
    add("C-fields", f"soft{soft}_{blend}", 2, f"style_softness {soft}, style_blend {blend}", PALETTES["elements"],
        n_seconds=10.0, seed=SWEEP_SEED, mapping_mode="vertical_stripes_left", style_softness=soft,
        style_blend=blend, varies={"style_softness": soft, "style_blend": blend}, anchor=C_ANCHOR)
for paths, hold, mode in [("1>2, 3>4", 0.5, "concentric_circles_outwards"),
                          ("1>3, 2>4, 5>6", 0.3, "rotating_segments_clockwise"),
                          ("1>2>3>4>5>6", 0.6, "concentric_circles_inwards")]:
    styles = PALETTES["elements"] if "5" not in paths else PALETTES["all6"]
    add("C-fields", f"paths_{paths.replace(' ', '').replace('>', '-').replace(',', '_')}", 2,
        f"style_paths '{paths}' (regions that morph material), style_hold {hold}, {mode}", styles,
        n_seconds=12.0, seed=SWEEP_SEED, mapping_mode=mode, style_paths=paths, style_hold=hold,
        varies={"style_paths": paths, "style_hold": hold})
for hold in (0.0, 0.8):
    add("C-fields", f"crossfade_hold{hold}", 2, f"crossfade through 4 styles, style_hold {hold}",
        PALETTES["elements"], n_seconds=12.0, seed=SWEEP_SEED, mapping_mode="crossfade", style_hold=hold,
        varies={"style_hold": hold})

# D. The look dials, one at a time around one anchor (8 s, upscale 1024 to keep sweeps cheap).
D = {"n_seconds": 8.0, "upscale_resolution": 1024, "seed": SWEEP_SEED, "mapping_mode": "concentric_circles_outwards"}
D_ANCHOR = add("D-dials", "anchor", 1, "dial-sweep anchor: production defaults at 12 steps", PALETTES["goldfire"],
               **D)
for k, vals in [("nag_scale", [1.0, 3.0, 8.0]), ("motion_scale", [0.85, 1.3]), ("loop_noise", [0.3, 0.5, 0.75]),
                ("ip_adapter_weight_type", ["style transfer", "strong style transfer", "composition", "ease in",
                                            "reverse in-out", "weak input"]),
                ("auto_levels", [0.0, 0.5]), ("n_steps", [8, 14]), ("density", [0.2, 0.6]),
                ("prompt", ["molten glass", "bioluminescent, dark background", "ink in water, macro",
                            "ancient carved stone"])]:
    for v in vals:
        tag = str(v).replace(" ", "-").replace(",", "")
        add("D-dials", f"{k}_{tag}", 1 if k in ("nag_scale", "loop_noise", "ip_adapter_weight_type") else 2,
            f"{k} = {v!r} vs the anchor", PALETTES["goldfire"], **{**D, k: v}, varies={k: v}, anchor=D_ANCHOR)

# E. Resolution ladder: does a bigger latent pass add beauty or just time? (same first pass, density 0.4)
E_ANCHOR = None
for res in (1024, 1280, 1536):
    cid = add("E-res", f"upscale{res}", 2, f"upscale_resolution {res} (output = that size, no stretch)",
              PALETTES["jungle"], n_seconds=8.0, seed=SWEEP_SEED, mapping_mode="flow_noise",
              upscale_resolution=res, varies={"upscale_resolution": res}, anchor=E_ANCHOR)
    E_ANCHOR = E_ANCHOR or cid

# F. Static shape input (the Φ logo): every preprocessor, plus loop_noise to pin the shape.
F = {"use_controlnet1": True, "control_input": "phi.png", "n_seconds": 10.0, "seed": SWEEP_SEED,
     "mapping_mode": "concentric_circles_inwards"}
for pp, s in [("Scribble_XDoG_Preprocessor", 0.5), ("CannyEdgePreprocessor", 0.5),
              ("DepthAnythingV2Preprocessor", 0.55), ("AnyLineArtPreprocessor_aux", 0.5), ("none", 0.5)]:
    add("F-shape", f"phi_{pp.split('_')[0].replace('Preprocessor', '')}", 1,
        f"Φ logo via {pp} at strength {s}", PALETTES["goldfire"], preprocessor1=pp, controlnet_strength1=s,
        varies={"preprocessor1": pp}, **F)
add("F-shape", "phi_scribble_loopnoise0.5", 1, "Φ scribble + loop_noise 0.5: shape pinned, lower strength",
    PALETTES["goldfire"], preprocessor1="Scribble_XDoG_Preprocessor", controlnet_strength1=0.4, loop_noise=0.5,
    varies={"loop_noise": 0.5}, **F)
add("F-shape", "phi_inv_none_sushi", 2, "inverted Φ (black on white) in luminance mode, darkSushi",
    PALETTES["jungle"], **{**F, "control_input": "phi_inv.png"}, preprocessor1="none", controlnet_strength1=0.55,
    base_model=SUSHI)
add("F-shape", "phi_strong0.7", 2, "Φ scribble at strength 0.7 (over the 'higher looks bad' line)",
    PALETTES["goldfire"], preprocessor1="Scribble_XDoG_Preprocessor", controlnet_strength1=0.7,
    varies={"controlnet_strength1": 0.7}, **F)
add("F-shape", "wide_canny_ultrawide", 2, "2:1 stripes + disc, Canny, ultra-wide 2:1 output (projection band)",
    PALETTES["contrast"], aspect=2.0, use_controlnet1=True, control_input="wide.png",
    preprocessor1="CannyEdgePreprocessor", controlnet_strength1=0.45, seed=3001, mapping_mode="vertical_stripes_right")

# G. Animated shape input (GIF motion drives the video).
add("G-anim", "scribblegif_strong_5styles", 1, "q2-like: scribble.gif, Scribble 0.7, 5 styles in stripes",
    PALETTES["all6"][:5], aspect=1.0, use_controlnet1=True, control_input="scribble.gif",
    preprocessor1="Scribble_XDoG_Preprocessor", controlnet_strength1=0.7, control_input_fit_strategy="stretch",
    mapping_mode="horizontal_stripes_down", motion_scale=1.3, seed=4001)
add("G-anim", "scribblegif_none_proto", 1, "scribble.gif as luminance (none), protogen flat colours",
    PALETTES["contrast"], aspect=1.0, use_controlnet1=True, control_input="scribble.gif", preprocessor1="none",
    controlnet_strength1=0.5, base_model=PROTO, mapping_mode="pushing_segments_counter_clockwise", seed=4002)
add("G-anim", "scribblegif_depth_loopnoise", 2, "scribble.gif via Depth + loop_noise 0.4",
    PALETTES["tide"], aspect=1.0, use_controlnet1=True, control_input="scribble.gif",
    preprocessor1="DepthAnythingV2Preprocessor", controlnet_strength1=0.5, loop_noise=0.4, seed=4003,
    mapping_mode="flow_noise")
add("G-anim", "ringgif_regions_img2img", 1, "q1-like: color_canny.gif flat colours → style regions, Canny, "
    "img2img 0.8", ["crowd.jpg", "lava.jpg", "clover.jpg"], aspect=4 / 3, use_controlnet1=True,
    control_input="color_canny.gif", preprocessor1="CannyEdgePreprocessor", controlnet_strength1=0.45,
    map_shape_input_to_ip_masks=True, denoise=0.8, motion_scale=1.15, seed=4004)
add("G-anim", "ringgif_regions_fresh_sushi", 2, "color_canny.gif regions, fresh render (denoise 1), darkSushi",
    ["ripples.jpg", "vines.jpg", "lava.jpg"], aspect=4 / 3, use_controlnet1=True,
    control_input="color_canny.gif", preprocessor1="Scribble_XDoG_Preprocessor", controlnet_strength1=0.45,
    map_shape_input_to_ip_masks=True, base_model=SUSHI, seed=4005)
add("G-anim", "ringgif_lineart_6styles", 2, "color_canny.gif LineArt, 6 styles flow_noise", PALETTES["all6"],
    aspect=4 / 3, use_controlnet1=True, control_input="color_canny.gif", preprocessor1="AnyLineArtPreprocessor_aux",
    controlnet_strength1=0.45, mapping_mode="flow_noise", seed=4006)
add("G-anim", "bars_none_crossfade", 3, "bars.mp4 (bars appearing) as luminance, crossfade styles",
    PALETTES["goldfire"], aspect=1.0, use_controlnet1=True, control_input="bars.mp4", preprocessor1="none",
    controlnet_strength1=0.5, mapping_mode="crossfade", seed=4007)

# H. img2img "AI skin": a photo's layout and colours carried over, restyled.
DEPTH, CANNY, SCRIB = "DepthAnythingV2Preprocessor", "CannyEdgePreprocessor", "Scribble_XDoG_Preprocessor"
for img, styles, d, pp, tag in [("pyramid.png", ["lava.jpg", "ripples.jpg"], 0.8, DEPTH, "lava"),
                                ("pyramid.png", ["vines.jpg", "clover.jpg"], 0.9, DEPTH, "jungle"),
                                ("petra.webp", ["ripples.jpg", "foam.jpg"], 0.75, CANNY, "gold"),
                                ("petra.webp", ["crowd.jpg", "vines.jpg"], 0.85, SCRIB, "crowdvines")]:
    add("H-skin", f"{img.split('.')[0]}_{tag}_d{d}", 1, f"AI-skin {img} with {styles}, denoise {d}, {pp}",
        styles, aspect=16 / 9, use_controlnet1=True, control_input=img, preprocessor1=pp,
        controlnet_strength1=0.5, denoise=d, mapping_mode="flow_noise", motion_scale=1.0, seed=5000 + len(configs))
add("H-skin", "person_pose_lava", 2, "guitarist via OpenPose, portrait 2:3, fire + foam styles",
    ["lava.jpg", "foam.jpg"], aspect=2 / 3, use_controlnet1=True, control_input="person.jpg",
    preprocessor1="OpenposePreprocessor", controlnet_strength1=0.8, mapping_mode="horizontal_stripes_up", seed=5101)
add("H-skin", "person_img2img_vines", 2, "guitarist img2img 0.85 + Depth, vines/clover", ["vines.jpg", "clover.jpg"],
    aspect=2 / 3, use_controlnet1=True, control_input="person.jpg", preprocessor1="DepthAnythingV2Preprocessor",
    controlnet_strength1=0.45, denoise=0.85, seed=5102)

# I. Diffusion mask: only the white of the mask animates, the rest keeps the shape input.
add("I-mask", "cross_over_petra", 2, "cross mask: X animates, Petra photo shows through the black",
    PALETTES["goldfire"], aspect=1.0, control_input="petra.webp", diffusion_mask="cross.png", seed=6001,
    mapping_mode="flow_noise")
add("I-mask", "cross_over_phi_cn", 3, "cross mask over the Φ, Scribble CN on", PALETTES["jungle"], aspect=1.0,
    use_controlnet1=True, control_input="phi.png", preprocessor1="Scribble_XDoG_Preprocessor",
    controlnet_strength1=0.45, diffusion_mask="cross.png", seed=6002)

# J. Formats + long loops: projection-surface shapes, the full 6-style showcase.
add("J-format", "portrait_9x16_all6", 2, "9:16 portrait, 6 styles horizontal stripes", PALETTES["all6"],
    aspect=9 / 16, mapping_mode="horizontal_stripes_up", n_seconds=16.0, seed=7001)
add("J-format", "ultrawide_3x1_all6b", 2, "3:1 ultra-wide band, 6 styles (other order), vertical stripes",
    PALETTES["all6b"], aspect=3.0, mapping_mode="vertical_stripes_left", n_seconds=16.0, seed=7002)
add("J-format", "long16_all6_crossfade", 2, "16 s crossfade through all 6 styles", PALETTES["all6"],
    mapping_mode="crossfade", style_hold=0.4, n_seconds=16.0, seed=7003)
add("J-format", "long16_all6_flow_sushi", 2, "16 s flow_noise, 6 styles, darkSushi", PALETTES["all6"],
    mapping_mode="flow_noise", n_seconds=16.0, base_model=SUSHI, seed=7004)
add("J-format", "single_crowd_hd1536", 3, "one style (crowd), upscale 1536, 8 s", ["crowd.jpg"],
    upscale_resolution=1536, n_seconds=8.0, seed=7005)
add("J-format", "single_ripples_proto", 3, "one style (ripples), protogen", ["ripples.jpg"], seed=7006)

# K. Wildcards: random combos inside good ranges, for coverage of the space (classifier data). Seeded → stable.
rng = random.Random(20261022)
ALL_STYLES = list(STYLE_FILES)
MODES = ["concentric_circles_inwards", "concentric_circles_outwards", "concentric_rectangles_inwards",
         "concentric_rectangles_outwards", "pushing_segments_clockwise", "pushing_segments_counter_clockwise",
         "vertical_stripes_left", "vertical_stripes_right", "horizontal_stripes_up", "horizontal_stripes_down",
         "crossfade", "flow_noise", "flow_noise"]
WEIGHT_TYPES = ["linear"] * 4 + ["style transfer", "strong style transfer", "ease in", "ease out", "reverse in-out"]
CTRL = [None] * 5 + [("phi.png", SCRIB), ("phi.png", "none"), ("scribble.gif", SCRIB), ("color_canny.gif", CANNY),
                     ("pyramid.png", DEPTH), ("petra.webp", CANNY), ("regions.png", "none")]
for i in range(16):
    styles = rng.sample(ALL_STYLES, rng.choice([1, 2, 3, 3, 4, 5, 6]))
    over = {"base_model": rng.choice([JUG, JUG, SUSHI, PROTO]), "mapping_mode": rng.choice(MODES),
            "ip_adapter_weight_type": rng.choice(WEIGHT_TYPES), "seed": rng.randrange(2**31),
            "density": round(rng.uniform(0.25, 0.55), 2), "nag_scale": round(rng.uniform(3.0, 7.0), 1),
            "motion_scale": round(rng.uniform(0.9, 1.3), 2),
            "loop_noise": rng.choice([0.0, 0.0, 0.0, 0.25, 0.4, 0.5, 0.6]),
            "style_softness": rng.choice([0.05, 0.2, 0.2, 0.35, 0.5]),
            "style_blend": rng.choice(["tokens", "attention"]),
            "auto_levels": rng.choice([1.0, 1.0, 1.0, 0.5]), "n_seconds": rng.choice([8.0, 10.0, 12.0])}
    ctrl = rng.choice(CTRL)
    aspect = rng.choice([16 / 9, 16 / 9, 1.0, 4 / 3])
    if ctrl:
        key, pp = ctrl
        over.update(use_controlnet1=True, control_input=key, preprocessor1=pp,
                    controlnet_strength1=round(rng.uniform(0.38, 0.6), 2))
        if key in ("pyramid.png", "petra.webp") and rng.random() < 0.6:
            over["denoise"] = round(rng.uniform(0.75, 0.92), 2)
        if key == "regions.png":
            over["map_shape_input_to_ip_masks"] = True
            styles = (styles * 3)[:3]
    if len(styles) >= 2 and over["mapping_mode"] != "crossfade" and rng.random() < 0.25:
        n = len(styles)
        over["style_paths"] = f"1>{n}" if n == 2 else f"1>2, {n}>3"
        over["style_hold"] = round(rng.uniform(0.2, 0.7), 2)
    add("K-wild", f"w{i:02d}", 3, "wildcard: random combo inside the good ranges", styles, aspect=aspect, **over)


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    by_old_id = {c["id"]: c for c in configs}  # anchors hold pre-sort ids
    # tier first (tier 1 must finish even if the run is cut short), then checkpoint (fewer model reloads)
    order = sorted(configs, key=lambda c: (c["tier"], list(MODEL_TAG).index(c["args"]["base_model"])))
    for n, c in enumerate(order, 1):
        c["id"] = f"{n:03d}_{c['id'].split('_', 1)[1]}"
    for c in order:
        if c["anchor"]:
            c["anchor"] = by_old_id[c["anchor"]]["id"]
        (OUT / f"{c['id']}.json").write_text(json.dumps(c, indent=2) + "\n")
    print(f"{len(order)} configs → {OUT.relative_to(ROOT)}")
    for t in (1, 2, 3):
        tier = [c for c in order if c["tier"] == t]
        print(f"  tier {t}: {len(tier):3d} renders, est {sum(c['est_s'] for c in tier) / 3600:.2f} h")
    print(f"  total est {sum(c['est_s'] for c in order) / 3600:.2f} h (+ ≈ 1 min boot)")


if __name__ == "__main__":
    main()

"""Test cases: (name, args, files) triples built locally from `test_inputs/`.

`matrix_cases()` is the production endpoint's arg matrix (every spec.yaml
param + enum value, plus inputs that must be rejected). `QUICK` (2 renders) and `PARITY_FULL` (14) pick the
spread that covers every branch of `texture_flow()`; `TRACE` is the larger
set the pruning trace runs (every code path, tiny renders).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_INPUTS = ROOT / "test_inputs"

STYLE_URLS = [
    "https://d14i3advvh2bvd.cloudfront.net/53c044a1d7fcc46587ba82ff95c1241f56a4b1d62f95241569d26a15d7aff39a_2560.webp",
    "https://d14i3advvh2bvd.cloudfront.net/66890d4e0d7d975d4a10e0dc9ba0b9e61d15d2deaaf1ceeb0c5a372f8f50e122_2560.webp",
    "https://d14i3advvh2bvd.cloudfront.net/c0379a280e07ab777193b4148e652bb1f830c1f757fd09d35e824b62c12050b9_2560.webp",
]
# Eden's test.json == the 2026-03-17 reference render in test_inputs/reference/ (seed 42)
SMOKE_ARGS = {
    "images": STYLE_URLS, "n_seconds": 2.5, "n_steps": 4, "output_width": 384, "output_height": 384,
    "seed": 42,
    "use_upscale": False, "upscale_esrgan": False, "use_controlnet1": False,
    "preprocessor1": "DepthAnythingV2Preprocessor", "controlnet_strength1": 0.5,
}

# The quick suite (2026-10-21, picked by Xander from three review sweeps): 2 show-like renders — what `ab` and default
# `parity` render. Inputs are his test_inputs/style_images/ + animations/, each driving animation with the
# control mode its filename names. Shared: juggernaut, upscale + ESRGAN off, lengths that are whole loops of the
# control GIF at 8 fps (the loader resamples color_canny.gif to 17 frames, scribble.gif to 38) so the
# output loops seamlessly. Coverage:
#   q1  color_canny.gif's 3 flat colours → 3 style regions (map_shape_input_to_ip_masks) + Canny ControlNet +
#       img2img from the GIF (denoise 0.8), 640×480, 6 s (51 frames, 3 GIF loops), 8 steps, hevc10. The style
#       on the GIF's big cream region dominates the look (here clover on wood; ripples gave gold rings)
#   q2  scribble.gif → Scribble ControlNet (strong, 0.7), 5 styles moving in horizontal stripes, stretch,
#       640², 4.5 s (38 frames), 6 steps, lively motion
# Not covered (use --suite full): Depth / LineArt / OpenPose / `none` preprocessors, diffusion masks, latent
# upscale, ESRGAN, the other checkpoints, fit pad, still-image control inputs, 1 or 6 styles.
QUICK = ["q1_regions_img2img", "q2_scribble_5styles"]

PARITY_FULL = ["smoke", "pre_Scribble_XDoG_Preprocessor", "pre_DepthAnythingV2Preprocessor", "pose_person",
          "map_shape_to_ip_masks", "denoise_0.7", "mask_mp4_bytes", "control_mp4_bytes", "style_1",
          "model_darkSushiMixMix", "map_horizontal_stripes_up", "fit_pad", "upscale_esrgan", "upscale_latent_only"]


# A 320² first pass under the latent pass (density = its megapixels), at the 1920² output ESRGAN gave before 2.0.0
UP_320 = {"output_width": 1920, "output_height": 1920, "density": 320 * 320 / 1e6}


def _spec() -> dict:
    from tflab import contract

    return contract.load_spec()


def matrix_cases() -> list[tuple[str, dict, dict, str | None]]:
    """(case, args, files, expect_error_substring). Short renders by default:
    2 s / 320² (api.yaml minimum) / 4 steps / upscale off."""
    ti = TEST_INPUTS
    b = lambda p: (ti / p).read_bytes()  # noqa: E731
    style = _matrix_styles()
    base = {"images": list(style), "n_seconds": 2, "output_width": 320, "output_height": 320, "n_steps": 4,
            "use_upscale": False, "upscale_esrgan": False, "seed": 7}
    shape = {"shape.png": b("shape.png")}
    cn = {**base, "use_controlnet1": True, "control_input": "shape.png", "controlnet_strength1": 0.6}
    f_style_shape = {**style, **shape}
    video_url = "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/360/Big_Buck_Bunny_360_10s_1MB.mp4"
    image_url = "https://storage.googleapis.com/public-assets-xander/A_workbox/init_imgs/img_00024.jpg"
    cases = []
    for pp in ["Scribble_XDoG_Preprocessor", "CannyEdgePreprocessor", "DepthAnythingV2Preprocessor",
               "AnyLineArtPreprocessor_aux", "OpenposePreprocessor", "none"]:
        cases.append((f"pre_{pp}", {**cn, "preprocessor1": pp}, f_style_shape, None))
    # Pose transfer needs a person: public-domain Wikimedia "Pyei Sandy.jpg" (960px thumb), portrait 2:3.
    cases.append(("pose_person", {**cn, "preprocessor1": "OpenposePreprocessor", "control_input": "person.jpg",
                                  "controlnet_strength1": 0.8, "output_height": 480},
                  {**style, "person.jpg": b("person.jpg")}, None))
    spec = _spec()
    for mm in spec["parameters"]["mapping_mode"]["choices"]:
        cases.append((f"map_{mm}", {**base, "mapping_mode": mm}, style, None))
    for bm in spec["parameters"]["base_model"]["choices"]:
        cases.append((f"model_{Path(bm).stem.split('_')[0]}", {**base, "base_model": bm}, style, None))
    wide = {"wide.png": b("wide.png")}
    for fs in spec["parameters"]["control_input_fit_strategy"]["choices"]:
        cases.append((f"fit_{fs.replace(' / ', '_')}",
                      {**cn, "control_input": "wide.png", "control_input_fit_strategy": fs}, {**style, **wide}, None))
    cases += [
        ("control_mp4_bytes", {**cn, "control_input": "control.mp4"}, {**style, "control.mp4": b("control.mp4")}, None),
        ("control_gif_bytes", {**cn, "control_input": "anim.gif"},
         {**style, "anim.gif": b("animations/scribble.gif")}, None),
        ("control_image_url", {**cn, "control_input": image_url}, style, None),
        ("control_mp4_url", {**cn, "control_input": video_url, "preprocessor1": "CannyEdgePreprocessor"}, style, None),
        ("mask_image_bytes", {**base, "diffusion_mask": "mask.png"}, {**style, "mask.png": b("mask.png")}, None),
        ("mask_mp4_bytes", {**base, "diffusion_mask": "mask.mp4"}, {**style, "mask.mp4": b("mask.mp4")}, None),
        ("mask_mp4_url", {**base, "diffusion_mask": video_url}, style, None),
        ("map_shape_to_ip_masks", {**cn, "control_input": "regions.png", "map_shape_input_to_ip_masks": True},
         {**style, "regions.png": b("regions.png")}, None),
        ("upscale_esrgan", {**base, "use_upscale": True, "upscale_esrgan": True, "upscale_resolution": 1024,
                            **UP_320}, style, None),
        ("upscale_latent_only", {**base, "use_upscale": True, "upscale_esrgan": False, "upscale_resolution": 1088,
                                 **UP_320, "output_width": 1088, "output_height": 1088}, style, None),
        ("esrgan_only", {**base, "use_upscale": False, "upscale_esrgan": True, "output_width": 640,
                         "output_height": 640}, style, None),
        ("denoise_0.7", {**cn, "denoise": 0.7, "motion_scale": 0.9}, f_style_shape, None),
        ("codec_hevc10", {**base, "output_codec": "hevc10"}, style, None),
        ("style_1", {**base, "images": ["style0.jpg"]}, style, None),
        ("style_6", {**base, "images": [*style, *STYLE_URLS]}, style, None),
        ("size_512x320", {**base, "output_width": 512, "output_height": 320}, style, None),
        ("legacy_width_height", {**{k: v for k, v in base.items() if not k.startswith("output_")}, "width": 384,
                                 "height": 320}, style, None),  # spec < 2.0.0 callers: contract._legacy_size
        ("n_seconds_24", {**base, "n_seconds": 24}, style, None),
        ("output_size_wide", {**base, "use_upscale": True, "upscale_esrgan": True, "output_width": 1920,
                              "output_height": 640, "density": 0.1}, style, None),
        ("output_size_plain", {**base, "output_width": 1366, "output_height": 768, "density": 0.15}, style, None),
        ("n_steps_14", {**base, "n_steps": 14}, style, None),
        ("seed_omitted", {k: v for k, v in base.items() if k != "seed"}, style, None),
        ("uppercase_exts", {**base, "images": ["A.PNG", "B.WEBP", "C.JPG"]},
         {"A.PNG": b("upper/A.PNG"), "B.WEBP": b("upper/B.WEBP"), "C.JPG": style["style0.jpg"]}, None),
        ("odd_formats", {**base, "images": ["noext", "anim.gif"]},
         {"noext": style["style1.jpg"], "anim.gif": b("animations/color_canny.gif")}, None),
        ("defaults_only", {"images": list(style)}, style, None),
        # Invalid: must be rejected by validation, before anything renders.
        ("bad_output_range", {**base, "output_width": 200, "output_height": 200}, style, "'output_width' must be in"),
        ("bad_first_pass_size", {**base, "output_width": 3840, "output_height": 2160}, style, "megapixels"),
        ("bad_n_seconds", {**base, "n_seconds": 30}, style, "'n_seconds' must be in"),
        ("bad_enum_mapping", {**base, "mapping_mode": "spiral"}, style, "'mapping_mode'"),
        ("bad_enum_preproc", {**base, "preprocessor1": "Sobel"}, style, "'preprocessor1'"),
        ("bad_type_bool", {**base, "use_upscale": "yes"}, style, "'use_upscale' must be true/false"),
        ("bad_output_half", {**{k: v for k, v in base.items() if k != "output_height"}, "output_width": 1920}, style,
         "set both or neither"),
        ("bad_output_odd", {**base, "output_width": 1921, "output_height": 640}, style, "multiple of 2"),
        ("bad_unknown_arg", {**base, "n_second": 3}, style, "unknown arg 'n_second'"),
        ("bad_images_7", {**base, "images": [*style, *STYLE_URLS, STYLE_URLS[0]]}, style, "needs 1–6 items"),
        ("bad_images_missing", {k: v for k, v in base.items() if k != "images"}, style, "'images' is required"),
        ("bad_media_ref", {**base, "diffusion_mask": "nope.png"}, style, "not an http(s) URL or a key in files"),
        ("bad_image_bytes", {**base, "images": ["junk.png"]}, {"junk.png": b"not an image"},
         "not a decodable image"),
    ]
    return cases


# Xander's style images by colour family. Style order rule (every suite case): consecutive styles never
# share a family (warm: foam, ripples, lava · green: vines, clover · mono: crowd); for a moving mapping_mode
# the list cycles, so last → first counts too.
STYLES = {"foam": "297334a82bfaed6d39798350cf9cf2e4.jpeg", "ripples": "462f97a1c7b798a779345a7274594fcc.jpg",
          "crowd": "4e53fe9f168d029d71fab6dc70c80ea1.jpg", "lava": "8b7cf6fa04bee53eb9d6ebc12a9fdda1.jpg",
          "vines": "d5a51c365e18d46b2a65a950466ac4a5.jpeg", "clover": "e009962c3ef89db31daa23b3325dc177.jpeg"}


def _matrix_styles() -> dict[str, bytes]:
    """The matrix's and bench_hd_15s's 3 styles (style0..2.jpg): one per colour family. Until 2026-10-21 these
    were img_00019/21/24.jpg (since removed), so older bench / parity numbers rendered other images."""
    return {f"style{i}.jpg": (TEST_INPUTS / "style_images" / STYLES[s]).read_bytes()
            for i, s in enumerate(["ripples", "vines", "crowd"])}


def _case(styles: list[str], media: list[str], **args) -> tuple[dict, dict]:
    """(args, files) from style names (STYLES) + driving animations (test_inputs/animations/)."""
    keys = [f"{s}.jpg" for s in styles]
    files = {f"{s}.jpg": (TEST_INPUTS / "style_images" / STYLES[s]).read_bytes() for s in styles}
    files.update({m: (TEST_INPUTS / "animations" / m).read_bytes() for m in media})
    return {"images": keys, "use_upscale": False, "upscale_esrgan": False, "seed": 7, **args}, files


Q1 = {"use_controlnet1": True, "control_input": "color_canny.gif", "preprocessor1": "CannyEdgePreprocessor",
      "map_shape_input_to_ip_masks": True, "base_model": "SD15/juggernaut_reborn.safetensors", "denoise": 0.8,
      "controlnet_strength1": 0.45, "output_width": 640, "output_height": 480, "n_seconds": 6, "n_steps": 8,
      "motion_scale": 1.15, "output_codec": "hevc10"}


def quick_cases() -> dict[str, tuple[dict, dict]]:
    """The QUICK suite (see the coverage note at QUICK)."""
    return {
        "q1_regions_img2img": _case(["crowd", "lava", "clover"], ["color_canny.gif"], **Q1),
        "q2_scribble_5styles": _case(
            ["foam", "vines", "crowd", "lava", "clover"], ["scribble.gif"], use_controlnet1=True,
            control_input="scribble.gif", preprocessor1="Scribble_XDoG_Preprocessor",
            base_model="SD15/juggernaut_reborn.safetensors", mapping_mode="horizontal_stripes_down",
            control_input_fit_strategy="stretch", controlnet_strength1=0.7, output_width=640, output_height=640,
            n_seconds=4.5, n_steps=6, motion_scale=1.3),
    }


def all_cases() -> dict[str, tuple[dict, dict]]:
    """Every renderable case by name (smoke, the quick suite, the bench case, the matrix minus rejections)."""
    return {"smoke": (SMOKE_ARGS, {}), **quick_cases(), "bench_hd_15s": bench_hd_15s(),
            "stress_max": stress_max(),
            **{n: (a, f) for n, a, f, expect in matrix_cases() if not expect}}


def bench_hd_15s() -> tuple[dict, dict]:
    """N1's show-like render: 15 s, 768×448 (≈16:9), 8 steps, latent upscale to 1280 + ESRGAN → 1920,
    3 styles, Scribble ControlNet on the ring shape."""
    files = {**_matrix_styles(), "shape.png": (TEST_INPUTS / "shape.png").read_bytes()}
    args = {"images": ["style0.jpg", "style1.jpg", "style2.jpg"], "n_seconds": 15, "output_width": 1920,
            "output_height": 1120, "density": 768 * 448 / 1e6, "n_steps": 8, "use_upscale": True,
            "upscale_resolution": 1280, "upscale_esrgan": True,
            "use_controlnet1": True, "control_input": "shape.png", "preprocessor1": "Scribble_XDoG_Preprocessor",
            "controlnet_strength1": 0.5, "seed": 42}
    return args, files


def stress_max() -> tuple[dict, dict]:
    """VRAM-fit case for a 24 GB card (docs/TODO/local-gpu.md, phase 0): the spec ceilings that drive GPU memory —
    24 s, density 1.0 (first pass ≈ 1333×750), 14 steps, latent upscale to 1536 + ESRGAN, 6 styles, DepthAnythingV2
    (the biggest detector). Output stays 1920×1080 at RIFE ×4: the frames live in host RAM as float32 after
    ESRGAN, so the 3840 / ×6 ceilings test the host's RAM, not the card."""
    styles = ["foam", "vines", "crowd", "lava", "clover", "ripples"]
    args, files = _case(styles, [], n_seconds=24, output_width=1920, output_height=1080, density=1.0, n_steps=14,
                        use_upscale=True, upscale_resolution=1536, upscale_esrgan=True, use_controlnet1=True,
                        control_input="shape.png", preprocessor1="DepthAnythingV2Preprocessor",
                        controlnet_strength1=0.5, seed=42)
    files["shape.png"] = (TEST_INPUTS / "shape.png").read_bytes()
    return args, files


# The pruning trace: every renderable case except slow ones (long / many steps / defaults)
# and network-only duplicates of a bytes case.
TRACE_SKIP = {"bench_hd_15s", "stress_max", "n_seconds_24", "n_steps_14", "defaults_only",
              "control_image_url", "control_mp4_url", "mask_mp4_url",
              "map_crossfade"}  # native only (trace renders the ComfyUI path); touches no vendored node


def select(names: list[str], only: str = "") -> list[tuple[str, dict, dict]]:
    """Cases by name, filtered by `only` (comma-separated substrings)."""
    light = quick_cases()
    table = light if all(n in light for n in names) else all_cases()
    picked = [(n, *table[n]) for n in names]
    if only:
        picked = [c for c in picked if any(k in c[0] for k in only.split(","))]
    return picked

"""The render contract: spec.yaml defaults + validation, media staging, graph injection.

`tflab/spec.yaml` is the live arg contract (what production and the lab accept, served to clients by
`deploy.py::spec`); `resolve_args` validates every render against it. The frozen `reference/api.yaml` is
only the reference graph's mapping: `inject` writes resolved values into the original ComfyUI graph through
its `comfyui` blocks (reference path only; the pipeline itself never sees the graph). Behaviour was ported
verbatim from the original endpoint `comfyui_app/app.py` (app wzrd-textureflow); `tools/spec_check.py`
proves spec.yaml still agrees with api.yaml on every shared param.
"""

from __future__ import annotations

import os
import random
import re
import subprocess
from pathlib import Path

# Output node id -> name in the response (the names the WZRD client uses).
OUTPUT_NODES = {
    "249": "output_video",
    "226": "first_pass_video",
    "131": "control_signal_preview",
    "69": "mapping_motion_preview",
}

# `output_codec` (in spec.yaml, not in api.yaml, which stays Eden-verbatim): VHS settings for
# the two diffusion outputs (249 final, 226 first pass).
OUTPUT_CODECS = {
    "h264": {"format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": 19},
    "hevc10": {"format": "video/h265-mp4", "pix_fmt": "yuv420p10le", "crf": 22},
}
CODEC_NODES = ("249", "226")
SPEC_PATH = Path(__file__).with_name("spec.yaml")

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")  # what LoadRandomImage accepts (lowercase)
VIDEO_EXTS = (".mp4", ".mov")  # what Eden_AllMediaLoader decodes as video
MEDIA_PARAMS = ("images", "control_input", "diffusion_mask")


def _is_media(p: dict) -> bool:
    return "anyOf" in p or (p.get("type") == "array" and p.get("items", {}).get("type") in ("image", "video"))


def load_spec() -> dict:
    """The live arg contract, `tflab/spec.yaml`."""
    import yaml

    return yaml.safe_load(SPEC_PATH.read_text())


# Args removed from spec.yaml, ignored with a warning for at least one release (breaking-change rule,
# docs/reference/deploy.md): WZRD's running hubs and saved recipes still send them.
REMOVED_ARGS = {"cfg": "2.0.0: NAG replaced cfg; use nag_scale", "cfg_fraction": "2.0.0: NAG guides every step",
                "upscale_cfg": "2.0.0: NAG also guides the latent upscale pass"}


# Sizing (spec 2.0.0): output_width × output_height is the only size, `first_pass_size` derives the generating pass
# from it. Each side snaps to SNAP on its own and step 13's final stretch absorbs the ≤ 8 px (batch 20261022-res:
# aspect ratio doesn't hurt the look, a 64-px grid buys nothing).
SNAP = 16
LEGACY_SIZE_ARGS = ("width", "height")  # removed in 2.0.0, still accepted: `_legacy_size`
MAX_FIRST_PASS_MP = 2.4  # with use_upscale off the output size itself is generated: 1920×1200 fits, 1920² doesn't


def snap_size(aspect: float, pixels: float) -> tuple[int, int]:
    """(w, h) of shape `aspect` (w / h) holding ≈ `pixels`, each side snapped to SNAP on its own."""
    h = (pixels / aspect) ** 0.5
    return max(SNAP, round(h * aspect / SNAP) * SNAP), max(SNAP, round(h / SNAP) * SNAP)


def first_pass_size(*, output_width: int, output_height: int, density: float, use_upscale: bool,
                    upscale_esrgan: bool, **_) -> tuple[int, int]:
    """The first (generating) pass's (w, h) at the output's shape: `density` megapixels when the latent upscale pass
    follows; without it the output size itself (half per side when ESRGAN's ×2 still follows)."""
    if use_upscale:
        pixels = density * 1e6
    else:
        pixels = output_width * output_height / (4 if upscale_esrgan else 1)
    return snap_size(output_width / output_height, pixels)


def _legacy_size(args: dict, params: dict) -> dict:
    """width / height (the first pass's size before spec 2.0.0; WZRD's saved recipes still send them) → the
    output_width / output_height (+ density) that render the same first pass. Ignored, as before, next to an
    output size. Kept for at least one release (breaking-change rule)."""
    if not set(args) & set(LEGACY_SIZE_ARGS):
        return args
    args = dict(args)
    w, h = args.pop("width", None), args.pop("height", None)
    if args.get("output_width") is not None or args.get("output_height") is not None:
        print("[contract] ignoring removed args width / height (spec 2.0.0): output_width / output_height set",
              flush=True)
        return args
    w, h = (640 if x is None else x for x in (w, h))  # the old spec's defaults
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or x <= 0 for x in (w, h)):
        raise ValueError("Invalid TextureFlow args:\n  - 'width' / 'height' must be positive numbers, "
                         f"got {w!r} / {h!r}")
    arg = lambda k: params[k]["default"] if args.get(k) is None else args[k]  # noqa: E731
    if arg("use_upscale"):  # the old output: 1920 px long side after ESRGAN, else the latent pass's long side
        long = 1920 if arg("upscale_esrgan") else arg("upscale_resolution")
        out = (long, long * h / w) if w >= h else (long * w / h, long)
        lo, hi = params["density"]["minimum"], params["density"]["maximum"]
        args["density"] = round(min(max(w * h / 1e6, lo), hi), 6)
    else:  # the old output: the first pass, ×2 with ESRGAN
        out = (2 * w, 2 * h) if arg("upscale_esrgan") else (w, h)
    args["output_width"], args["output_height"] = (max(256, int(round(x / 2)) * 2) for x in out)
    print(f"[contract] width / height were removed in spec 2.0.0: rendering {w}×{h} as output_width="
          f"{args['output_width']}, output_height={args['output_height']}"
          + (f", density={args['density']}" if arg("use_upscale") else ""), flush=True)
    return args


def resolve_args(args: dict, spec: dict, files: dict) -> dict:
    """spec.yaml (`load_spec()`) defaults for omitted args, then type/range/choice validation.
    Raises ValueError listing every problem; nothing renders first. `REMOVED_ARGS` are dropped with a warning,
    legacy width / height become an output size (`_legacy_size`)."""
    params = spec["parameters"]
    args = _legacy_size(args, params)
    for k in sorted(set(args) & set(REMOVED_ARGS) - set(params)):
        print(f"[contract] ignoring removed arg '{k}' (spec {REMOVED_ARGS[k]})", flush=True)
    errors = [f"unknown arg '{k}'" for k in args if k not in params and k not in REMOVED_ARGS]
    out: dict = {}
    for name, p in params.items():
        v = args.get(name)
        if name == "seed" and v in (None, -1, "random"):
            out[name] = random.randint(0, 2**31 - 1)
            continue
        if v is None:
            if "default" in p:
                out[name] = p["default"]
            elif p.get("required"):
                errors.append(f"'{name}' is required")
            continue
        err = _check(name, v, p, files)
        if err:
            errors.append(err)
        else:
            out[name] = _coerce(v, p)
    if out.get("style_paths") and "images" in out:
        n = len(out["images"])
        for part in out["style_paths"].split(","):
            nums = [s.strip() for s in part.split(">")]
            if not all(s.isdigit() and 1 <= int(s) <= n for s in nums):
                errors.append(f"'style_paths' {out['style_paths']!r}: comma-separated regions of '>'-chained style "
                              f"numbers 1–{n} (one per image), e.g. '1>2, 3'")
                break
    if (args.get("output_width") is None) != (args.get("output_height") is None):
        errors.append("'output_width' and 'output_height' go together: set both or neither")
    if not errors:
        fw, fh = first_pass_size(**out)
        if fw * fh > MAX_FIRST_PASS_MP * 1e6:
            errors.append(f"output {out['output_width']}x{out['output_height']} would generate a {fw}x{fh} first pass "
                          f"(over {MAX_FIRST_PASS_MP} megapixels): with use_upscale off the output size is generated "
                          "directly (half per side with upscale_esrgan). Turn use_upscale on (density then sets the "
                          "first pass), turn upscale_esrgan on, or ask for a smaller output")
    if errors:
        raise ValueError("Invalid TextureFlow args:\n  - " + "\n  - ".join(errors))
    return out


def _check(name: str, v, p: dict, files: dict) -> str | None:
    def media_ok(x) -> bool:
        return isinstance(x, str) and (x.startswith(("http://", "https://")) or x in files)

    if _is_media(p):
        if p.get("type") == "array":
            if isinstance(v, str):
                v = [v]
            if not isinstance(v, list):
                return f"'{name}' must be a list of URLs / file keys"
            lo, hi = p.get("min_length", 0), p.get("max_length", 10**9)
            if not lo <= len(v) <= hi:
                return f"'{name}' needs {lo}–{hi} items, got {len(v)}"
            bad = [x for x in v if not media_ok(x)]
            return f"'{name}': not an http(s) URL or a key in files: {bad}" if bad else None
        return None if media_ok(v) else f"'{name}': {v!r} is not an http(s) URL or a key in files"
    t = p.get("type")
    if "choices" in p:
        return None if v in p["choices"] else f"'{name}': {v!r} is not one of {p['choices']}"
    if t == "boolean":
        return None if isinstance(v, bool) else f"'{name}' must be true/false, got {v!r}"
    if t in ("integer", "float"):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return f"'{name}' must be a number, got {v!r}"
        if t == "integer" and float(v) != int(v):
            return f"'{name}' must be an integer, got {v!r}"
        lo, hi = p.get("minimum"), p.get("maximum")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            return f"'{name}' must be in [{lo}, {hi}], got {v!r}"
        if t == "integer" and p.get("step") and lo is not None and (int(v) - lo) % p["step"]:
            return f"'{name}' must be {lo} + a multiple of {p['step']}, got {v!r}"
        return None
    if t == "string":
        return None if isinstance(v, str) else f"'{name}' must be a string"
    return None


def _coerce(v, p: dict):
    t = p.get("type")
    if t == "integer":
        return int(v)
    if t == "float":
        return float(v)
    if t == "array" and isinstance(v, str):
        return [v]
    return v


def inject(workflow: dict, spec: dict, values: dict) -> dict:
    """Write each resolved value into its node per api.yaml's comfyui block
    (comma-separated subfields + remap). Reference path only: `spec` is api.yaml, and args
    it doesn't know (lab-only spec.yaml additions) are left out of the frozen graph."""
    for name, p in spec["parameters"].items():
        if name not in values:
            continue
        c, value = p["comfyui"], values[name]
        for sub in str(c["subfield"]).split(","):
            workflow[str(c["node_id"])][c["field"]][sub.strip()] = value
        for remap in c.get("remap") or []:
            mapped = remap["map"].get(value)
            if mapped is not None:
                for sub in str(remap["subfield"]).split(","):
                    workflow[str(remap["node_id"])][remap["field"]][sub.strip()] = mapped
    if "output_codec" in values:
        for node_id in CODEC_NODES:
            workflow[node_id]["inputs"].update(OUTPUT_CODECS[values["output_codec"]])
    return workflow


# ---------------------------------------------------------------------------
# Media staging
# ---------------------------------------------------------------------------

def _safe_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("._") or "file"
    stem, ext = os.path.splitext(name)
    return stem[:80] + ext.lower()  # lowercase ext: LoadRandomImage skips .PNG/.WEBP


def fetch(ref: str, files: dict, dest: Path) -> Path:
    """A key into `files` (bytes) or an http(s) URL → a file under `dest`."""
    import requests

    if ref in files:
        data, name = files[ref], os.path.basename(ref)
    else:
        r = requests.get(ref, timeout=120, headers={"User-Agent": "textureflow-lab/1"})
        if r.status_code != 200:
            raise ValueError(f"could not download {ref}: HTTP {r.status_code}")
        data = r.content
        name = os.path.basename(ref.split("?")[0].split("#")[0])
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / _safe_name(name)
    path.write_bytes(data)
    return path


def normalize(path: Path, allow_video: bool) -> Path:
    """Make the file loadable by the Eden nodes: a decodable image with a
    lowercase png/jpg/webp/bmp ext, or (media params) .gif / .mp4 / .mov.
    Anything else that decodes (extensionless, .avif, .webm, …) is converted."""
    from PIL import Image, ImageSequence

    ext = path.suffix.lower()
    if allow_video and ext in VIDEO_EXTS + (".gif",):
        if ext != ".gif" and not _has_video_stream(path):
            raise ValueError(f"{path.name}: not a decodable video")
        return path
    try:
        with Image.open(path) as im:
            im.verify()
        is_image = True
    except Exception:  # noqa: BLE001 — PIL raises a zoo of types on junk
        is_image = False
    if is_image:
        if ext in IMG_EXTS:
            return path
        with Image.open(path) as im:
            if allow_video and getattr(im, "n_frames", 1) > 1:
                out = path.with_suffix(".gif")
                im.save(out, save_all=True)
            else:
                out = path.with_suffix(".png")
                next(ImageSequence.Iterator(im)).convert("RGB").save(out)
        if out != path:
            path.unlink(missing_ok=True)
        return out
    if allow_video and _has_video_stream(path):
        out = path.with_suffix(".mp4")
        if out == path:
            out = path.with_name(path.stem + "_t.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-an", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "16", str(out)], check=True)
        return out
    raise ValueError(f"{path.name}: not a decodable image{' or video' if allow_video else ''}")


def _has_video_stream(path: Path) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return r.returncode == 0 and bool(r.stdout.strip())


def stage_media(values: dict, files: dict, in_dir: Path) -> dict:
    """Fetch + normalise the media args → `texture_flow()` kwargs (local paths;
    None = the graph's fallback black video / white mask)."""
    out = {"images": [str(normalize(fetch(ref, files, in_dir / "raw" / f"{i:02d}"), allow_video=False))
                      for i, ref in enumerate(values["images"])]}
    for name in ("control_input", "diffusion_mask"):
        out[name] = (str(normalize(fetch(values[name], files, in_dir / name), allow_video=True))
                     if values.get(name) else None)
    return out

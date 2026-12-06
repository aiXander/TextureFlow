# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""Look at a video without watching it: frames every N seconds as one labelled contact sheet (or loose PNGs), plus
a few numbers that matter for projection (brightness, black share, motion, loop seam). Built so an agent can judge
a render from one image read; works on any video or GIF (renders, driving clips, style animations).

    uv run tools/frames.py results/x/render.mp4                      # → results/x/render.sheet.jpg + stats line
    uv run tools/frames.py a.mp4 b.mp4 c.mp4 --out cmp.jpg --size 320  # one row per video, same timestamps: A/B sheet
    uv run tools/frames.py render.mp4 --burst 8 --start 2            # 8 consecutive frames from 2 s: motion
    uv run tools/frames.py render.mp4 --every 0.5 --png out_dir/     # loose PNGs instead of a sheet
    uv run tools/frames.py render.mp4 --stats-only                   # numbers only, no image
    uv run tools/frames.py assets/style/*/*.jpg --grid --size 200    # one frame per file (images too), tiled + named

Sheet layout: one row per video (header = file name, then the stats), columns = timestamps (labelled), each frame
at most --size px on its long side. With one video the frames wrap into rows of --cols.

Stats (on the frames decoded at the native rate, downscaled to 128 px):
  luma     mean brightness 0–1
  black    share of pixels darker than 0.06 (what an additive projector leaves unlit)
  motion   mean |frame − previous frame| / mean luma-ish scale, ×100 (0 = still; ~2–6 typical texture flow)
  jerk     mean |change of the frame-to-frame change| / mean change (high = flicker / jumps, ~1 = smooth)
  seam     |last − first| / mean consecutive change (≈1 = the loop wraps as smoothly as any other frame step)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"  # Linux; elsewhere Pillow's own font


def _font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default(size)


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_read_packets:format=duration", "-of", "json",
                          str(path)], capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    fps = num / den if den else 0.0
    n = int(s.get("nb_read_packets") or 0)
    dur = float(j.get("format", {}).get("duration") or (n / fps if fps else 0))
    return {"w": int(s["width"]), "h": int(s["height"]), "fps": fps, "frames": n, "dur": dur}


def decode(path: Path, size: int, vf_extra: str = "") -> np.ndarray:
    """All frames at the native rate, long side = size → uint8 (N, H, W, 3)."""
    p = probe(path)
    if p["w"] >= p["h"]:
        w, h = size, max(2, round(size * p["h"] / p["w"] / 2) * 2)
    else:
        w, h = max(2, round(size * p["w"] / p["h"] / 2) * 2), size
    vf = f"{vf_extra + ',' if vf_extra else ''}scale={w}:{h}:flags=area"
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def stats(path: Path) -> dict:
    f = decode(path, 128).astype(np.float32) / 255.0
    p = probe(path)
    luma = f @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    d = np.abs(np.diff(luma, axis=0)).mean(axis=(1, 2)) if len(f) > 1 else np.zeros(1)
    jerk = (np.abs(np.diff(d)).mean() / d.mean()) if len(d) > 1 and d.mean() > 0 else 0.0
    seam = (np.abs(luma[-1] - luma[0]).mean() / d.mean()) if d.mean() > 0 else 0.0
    sat = (f.max(-1) - f.min(-1)).mean()
    return {"file": path.name, "size": f"{p['w']}x{p['h']}", "fps": round(p["fps"], 2), "dur": round(p["dur"], 2),
            "luma": round(float(luma.mean()), 3), "black": round(float((luma < 0.06).mean()), 3),
            "sat": round(float(sat), 3), "motion": round(float(d.mean() * 100), 2), "jerk": round(float(jerk), 2),
            "seam": round(float(seam), 2)}


def stats_line(s: dict) -> str:
    return (f"{s['size']} {s['fps']}fps {s['dur']}s | luma {s['luma']} black {s['black']} sat {s['sat']} | "
            f"motion {s['motion']} jerk {s['jerk']} seam {s['seam']}")


def grab(path: Path, times: list[float], size: int) -> list[Image.Image]:
    p = probe(path)
    frames = decode(path, size)
    n = len(frames)
    idx = [min(n - 1, int(round(t * p["fps"]))) for t in times]
    return [Image.fromarray(frames[i]) for i in idx]


def burst(path: Path, start: float, count: int, size: int) -> tuple[list[Image.Image], list[float]]:
    p = probe(path)
    frames = decode(path, size)
    i0 = min(len(frames) - 1, int(round(start * p["fps"])))
    sel = list(range(i0, min(len(frames), i0 + count)))
    return [Image.fromarray(frames[i]) for i in sel], [i / p["fps"] for i in sel]


def sheet(rows: list[tuple[str, list[Image.Image], list[float]]], cols: int | None) -> Image.Image:
    font = _font(13)
    head, lab, pad = 20, 16, 4
    blocks = []  # (header, [(img, t)]) chunked into rows of `cols`
    for title, imgs, ts in rows:
        c = cols or len(imgs)
        chunks = [list(zip(imgs[i:i + c], ts[i:i + c], strict=True)) for i in range(0, len(imgs), c)]
        blocks.append((title, chunks))
    fw = max(im.width for _, ims, _ in rows for im in ims)
    fh = max(im.height for _, ims, _ in rows for im in ims)
    ncol = max(len(ch) for _, chunks in blocks for ch in chunks)
    W = pad + ncol * (fw + pad)
    H = sum(head + len(chunks) * (fh + lab + pad) for _, chunks in blocks) + pad
    out = Image.new("RGB", (max(W, 400), H), (24, 24, 24))
    d = ImageDraw.Draw(out)
    y = pad
    for title, chunks in blocks:
        d.text((pad, y + 2), title, fill=(230, 230, 120), font=font)
        y += head
        for ch in chunks:
            for k, (im, t) in enumerate(ch):
                x = pad + k * (fw + pad)
                out.paste(im, (x, y))
                d.text((x + 2, y + fh + 1), f"{t:.2f}s", fill=(180, 180, 180), font=font)
            y += fh + lab + pad
    return out


def grid_sheet(a) -> None:
    font = _font(12)
    tiles = []
    for v in a.videos:
        frames = decode(v, a.size)
        im = Image.fromarray(frames[min(len(frames) - 1, int(len(frames) * a.at))])
        tiles.append((v.stem[-int(a.size / 7.5):], im))
    cols = a.cols or 6
    fw, fh, lab, pad = a.size, max(im.height for _, im in tiles), 15, 3
    rows = math.ceil(len(tiles) / cols)
    out = Image.new("RGB", (pad + cols * (fw + pad), pad + rows * (fh + lab + pad)), (24, 24, 24))
    d = ImageDraw.Draw(out)
    for i, (name, im) in enumerate(tiles):
        x, y = pad + (i % cols) * (fw + pad), pad + (i // cols) * (fh + lab + pad)
        out.paste(im, (x, y))
        d.text((x + 1, y + fh + 1), name, fill=(220, 220, 140), font=font)
    path = a.out or a.videos[0].with_suffix(".grid.jpg")
    out.save(path, quality=88)
    print(f"grid: {path} ({len(tiles)} tiles)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--every", type=float, default=None, help="seconds between frames (default 1, spread evenly "
                    "over the video when that exceeds --max; set explicitly, the first --max frames from --start)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--max", type=int, default=12, help="at most this many frames per video (spread evenly)")
    ap.add_argument("--size", type=int, default=512, help="long side of each frame in px")
    ap.add_argument("--cols", type=int, default=None, help="wrap frames into rows of this many (default: 4 for one "
                    "video, else one row per video)")
    ap.add_argument("--burst", type=int, default=0, help="instead: this many consecutive native frames from --start")
    ap.add_argument("--out", type=Path, default=None, help="sheet path (default <first video>.sheet.jpg)")
    ap.add_argument("--png", type=Path, default=None, help="write loose PNGs into this folder instead of a sheet")
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--json", action="store_true", help="print stats as JSON lines")
    ap.add_argument("--grid", action="store_true", help="one frame per input (at --at of its length), tiled with "
                    "names: overview of many renders or style images")
    ap.add_argument("--at", type=float, default=0.5, help="--grid: where in each video (0–1)")
    a = ap.parse_args()
    if a.grid:
        return grid_sheet(a)

    rows = []
    for v in a.videos:
        if not v.exists():
            sys.exit(f"missing: {v}")
        s = stats(v)
        print(json.dumps(s) if a.json else f"{v.name}: {stats_line(s)}")
        if a.stats_only:
            continue
        if a.burst:
            imgs, ts = burst(v, a.start, a.burst, a.size)
        else:
            dur = probe(v)["dur"]
            ts = list(np.arange(a.start, max(a.start + 1e-6, dur - 1e-3), a.every or 1.0))
            if a.every:
                ts = ts[:a.max]
            elif len(ts) > a.max:
                ts = list(np.linspace(a.start, dur - 1e-3, a.max, endpoint=False))
            imgs = grab(v, ts, a.size)
        if a.png:
            a.png.mkdir(parents=True, exist_ok=True)
            for im, t in zip(imgs, ts, strict=True):
                im.save(a.png / f"{v.stem}_{t:06.2f}s.png")
            continue
        rows.append((f"{v.name}  |  {stats_line(s)}", imgs, ts))
    if rows:
        cols = a.cols or (4 if len(rows) == 1 and not a.burst else None)
        out = a.out or a.videos[0].with_suffix(".sheet.jpg")
        sheet(rows, cols).save(out, quality=88)
        print(f"sheet: {out}")


if __name__ == "__main__":
    main()

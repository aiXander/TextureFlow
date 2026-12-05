# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""Look at ONE video as ONE image: a labelled contact sheet of frames sampled the way you ask, plus a stats line.
The way an agent judges a render (or a driving clip) without watching it. Prints the sheet's path; Read that image.

    uv run tools/look.py render.mp4                          # 6 frames spread over the whole clip, 384 px, 3 columns
    uv run tools/look.py render.mp4 --frames 12 --size 256   # 12 frames evenly spread
    uv run tools/look.py render.mp4 --fps 4 --start 2 --end 3.5 --cols 6   # every 0.25 s between 2 s and 3.5 s
    uv run tools/look.py render.mp4 --fps 8 --frames 8 --start 2   # 8 rendered frames in a row from 2 s (motion, beats)
    uv run tools/look.py render.mp4 --out /tmp/x.jpg

Sampling: with --fps, frames are taken every 1/fps s from --start (capped at --frames if given, else up to --end or
the clip's end); without --fps, --frames (default 6) are spread evenly over [--start, --end). Each frame is at most
--size px on its long side. Keep it small: one video per image, ≤ ~12 frames, so each frame gets real attention.

From Python:  `from look import look; path = look("render.mp4", frames=8, size=320)` (tools/ on sys.path).
Stats line: see tools/frames.py (luma, black share, saturation, motion, jerk, loop seam). For several videos side by
side or a grid of many files, tools/frames.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames import decode, probe, sheet, stats, stats_line  # noqa: E402


def look(video: str | Path, *, fps: float | None = None, frames: int | None = None, size: int = 384,
         start: float = 0.0, end: float | None = None, cols: int | None = None, out: str | Path | None = None,
         quiet: bool = False) -> Path:
    """Write one contact sheet of `video` and return its path (default `<video>.look.jpg`)."""
    video = Path(video)
    p = probe(video)
    end = min(end if end is not None else p["dur"], p["dur"]) - 1e-3
    if fps:
        ts = list(np.arange(start, end, 1.0 / fps))
        if frames:
            ts = ts[:frames]
    else:
        ts = list(np.linspace(start, end, frames or 6, endpoint=False))
    all_frames = decode(video, size)
    idx = [min(len(all_frames) - 1, int(round(t * p["fps"]))) for t in ts]
    imgs = [Image.fromarray(all_frames[i]) for i in idx]
    s = stats(video)
    path = Path(out) if out else video.with_suffix(".look.jpg")
    sheet([(f"{video.name}  |  {stats_line(s)}", imgs, ts)], cols or (3 if len(imgs) <= 6 else 4)).save(
        path, quality=88)
    if not quiet:
        print(f"{video.name}: {stats_line(s)}")
        print(path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--fps", type=float, default=None, help="sample rate in frames per second")
    ap.add_argument("--frames", type=int, default=None, help="number of frames (default 6 when no --fps)")
    ap.add_argument("--size", type=int, default=384, help="max(w, h) of each frame in px")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--cols", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    look(a.video, fps=a.fps, frames=a.frames, size=a.size, start=a.start, end=a.end, cols=a.cols, out=a.out)


if __name__ == "__main__":
    main()

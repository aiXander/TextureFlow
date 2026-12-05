"""Video comparison: decode mp4 bytes, SSIM/PSNR/max-abs per output, a side-by-side sheet.

Runs in the container (ffmpeg + torch/CUDA are there).
"""

from __future__ import annotations

import math
import subprocess


def decode_video(data: bytes):
    """mp4 bytes → uint8 array (N, H, W, 3)."""
    import tempfile

    import numpy as np

    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(data)
        f.flush()
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0", f.name],
                               capture_output=True, text=True, check=True).stdout.strip().split(",")
        w, h = int(probe[0]), int(probe[1])
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def _ssim(a, b) -> float:
    """Mean SSIM on luma (11×11 gaussian, σ 1.5) over all frames."""
    import torch
    import torch.nn.functional as F

    def luma(x):
        x = torch.from_numpy(x).float().cuda() / 255
        return (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[:, None]

    x, y = luma(a), luma(b)
    g = torch.exp(-((torch.arange(11, device=x.device) - 5) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    k = (g[:, None] * g[None, :])[None, None]
    mu_x, mu_y = F.conv2d(x, k), F.conv2d(y, k)
    sxx = F.conv2d(x * x, k) - mu_x ** 2
    syy = F.conv2d(y * y, k) - mu_y ** 2
    sxy = F.conv2d(x * y, k) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return float(s.mean())


def compare_videos(a_bytes: bytes, b_bytes: bytes) -> dict:
    """a = reference, b = candidate."""
    import numpy as np

    a, b = decode_video(a_bytes), decode_video(b_bytes)
    res = {"identical_bytes": a_bytes == b_bytes, "shape_a": list(a.shape), "shape_b": list(b.shape)}
    if a.shape != b.shape:
        return res
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mse = float((d.astype(np.float32) ** 2).mean())
    res.update(identical_pixels=bool(d.max() == 0), max_abs=int(d.max()), mean_abs=round(float(d.mean()), 3),
               psnr=round(10 * math.log10(255 ** 2 / mse), 2) if mse else float("inf"), ssim=round(_ssim(a, b), 4))
    return res


def comparison_sheet(ref_bytes: bytes, py_bytes: bytes) -> bytes:
    """PNG: rows = frames at 25 / 50 / 75 %; columns = reference | candidate | |diff|×4."""
    import io

    import numpy as np
    from PIL import Image

    a, b = decode_video(ref_bytes), decode_video(py_bytes)
    n = min(len(a), len(b))
    rows = []
    for i in (n // 4, n // 2, (3 * n) // 4):  # not the ends: masked / looping clips are often empty there
        fa, fb = a[i], b[i] if b.shape[1:] == a.shape[1:] else np.zeros_like(a[i])
        diff = np.clip(np.abs(fa.astype(np.int16) - fb.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        rows.append(np.concatenate([fa, fb, diff], axis=1))
    im = Image.fromarray(np.concatenate(rows, axis=0))
    im.thumbnail((1536, 1536))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def shape_f1(hint_bytes: bytes, video_bytes: bytes, tol: int = 2) -> float | None:
    """How well a render follows its control signal: per frame, edge F1 between the control signal (binary
    previews thresholded at 50 %; anything else through Canny) and Canny edges of the render, each side
    dilated by `tol` px for the other's hits; mean over frames. 1 = every edge matches, 0 = none."""
    import cv2
    import numpy as np

    hint, img = decode_video(hint_bytes), decode_video(video_bytes)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    scores = []
    for i in range(min(len(hint), len(img))):
        h = cv2.cvtColor(hint[i], cv2.COLOR_RGB2GRAY)
        if h.shape != img.shape[1:3]:
            h = cv2.resize(h, (img.shape[2], img.shape[1]), interpolation=cv2.INTER_AREA)
        binary = ((h < 32) | (h > 223)).mean() > 0.9
        he = h > 127 if binary else cv2.Canny(h, 100, 200) > 0
        e = cv2.Canny(cv2.cvtColor(img[i], cv2.COLOR_RGB2GRAY), 100, 200) > 0
        if not he.any() or not e.any():
            continue
        hd = cv2.dilate(he.astype(np.uint8), k) > 0
        ed = cv2.dilate(e.astype(np.uint8), k) > 0
        p, r = (e & hd).sum() / e.sum(), (he & ed).sum() / he.sum()
        scores.append(2 * p * r / (p + r) if p + r else 0.0)
    return round(float(np.mean(scores)), 4) if scores else None

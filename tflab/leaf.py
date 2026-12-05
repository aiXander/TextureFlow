"""The pipeline's leaf steps without ComfyUI's node API (ComfyUI-exit phase 1, docs/TODO/comfyui-exit.md).

Each function is the vendored node's code copied out of `vendor/ComfyUI/` (node, file and pin named in its
docstring) and trimmed to the branch TextureFlow takes, so with the same inputs it returns the same tensor bit
for bit (`native/components.py::c_leaf` checks every function against its node). No `comfy` imports: what the
nodes took from ComfyUI (lanczos resize, tiled upscale, devices) is copied here too.

Still read from the vendored tree (`root`, the ComfyUI tree the weights are linked into): the preprocessor
library `custom_controlnet_aux` (a standalone package under comfyui_controlnet_aux/src), RIFE's network
`rife_arch.py` (plain torch) and the weights' ComfyUI-relative paths.

  steps 2–5   load_styles, resize, load_media, rgb_bands, kmeans_masks, grow_mask, mask_blur, mask_to_image
  step 8      preprocess (AIO_Preprocessor's five preprocessors + "none")
  step 13     load_upscaler, esrgan_fp16, esrgan_tiled
  step 14     rife
  step 15     encode (VHS_VideoCombine's ffmpeg call)
"""

from __future__ import annotations

import importlib.util
import itertools
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

log = logging.getLogger("tflab.leaf")


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Step 2 — style images (eden LoadRandomImage, essentials ImageResize+)
# ---------------------------------------------------------------------------

IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".JPEG", ".JPG")  # LoadRandomImage's list (case-sensitive)


def _load_image_as_array(path: str):
    """eden img_nodes.load_image_as_array."""
    import numpy as np
    from PIL import Image, ImageOps

    img = Image.open(path)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception as e:  # noqa: BLE001 — malformed EXIF should not prevent loading the pixels
        log.warning(f"Error during EXIF transpose for {path}: {e}")
    if img.mode == "I":
        img = img.point(lambda i: i * (1 / 255))
    return np.array(img.convert("RGB")).astype(np.float32) / 255.0


def _uniform_crops(imgs, target_n_pixels: int):
    """eden img_nodes.get_uniformly_sized_crops: one shared centre-crop aspect (the mean), ≈ target_n_pixels,
    sides multiples of 8, bilinear (cv2.INTER_LINEAR)."""
    import cv2
    import numpy as np

    def crop(img, aspect):
        h, w = img.shape[:2]
        if w / h > aspect:
            new_w = int(h * aspect)
            return img[:, (w - new_w) // 2:(w + new_w) // 2]
        new_h = int(w / aspect)
        return img[(h - new_h) // 2:(h + new_h) // 2, :]

    def round8(x):
        return int(8 * round(x / 8))

    aspect = np.mean([img.shape[1] / img.shape[0] for img in imgs])
    final_h = np.sqrt(target_n_pixels / aspect)
    final_w, final_h = round8(final_h * aspect), round8(final_h)
    return [cv2.resize(crop(img, aspect), (final_w, final_h), interpolation=cv2.INTER_LINEAR) for img in imgs]


def load_styles(paths: list[str]):
    """eden `LoadRandomImage(n_images=-1, sort=True)` on a folder holding exactly `paths` (pin eden 52e5b2d…):
    every readable image, in the given order (the folder sort the graph relies on), one image as is, several
    centre-cropped to their mean aspect at ≈ 1 MP. → (n, H, W, 3) float32 on the CPU."""
    import numpy as np
    import torch
    from PIL import Image

    valid = []
    for p in paths:
        if not (p.endswith(IMG_EXTENSIONS) and os.path.isfile(p)):
            continue
        try:
            with Image.open(p):
                valid.append(p)
        except OSError as e:
            log.warning(f"Skipping invalid image: {p} - {e}")
    if not valid:
        raise ValueError(f"No valid images found in: {paths}")
    imgs = [_load_image_as_array(p) for p in valid]
    if len(imgs) > 1:
        imgs = _uniform_crops(imgs, 1024 ** 2)
    return torch.from_numpy(np.stack(imgs))


def to_uint8(images):
    """Float frames in [0, 1] → uint8, with the encode's own formula (VHS: `clip(x·255 + 0.5)`, in numpy fp32), so
    storing frames this way early hands ffmpeg the same bytes. Exact inverse of `dequantize` on uint8-rounded
    values (`lanczos` output)."""
    import numpy as np
    import torch

    return torch.from_numpy(np.clip(images.cpu().numpy() * (2 ** 8 - 1) + 0.5, 0, 2 ** 8 - 1).astype(np.uint8))


def dequantize(images):
    """uint8 frames → fp32 in [0, 1], bit-identical to `lanczos`'s `uint8 / 255.0`; float frames pass through."""
    import torch

    return images.float() / 255.0 if images.dtype == torch.uint8 else images


def lanczos(samples, width: int, height: int):
    """comfy.utils.lanczos: PIL LANCZOS through uint8 (the rounding is part of the output)."""
    import numpy as np
    import torch
    from PIL import Image

    samples = samples.squeeze(1) if samples.shape[1] == 1 else samples.movedim(1, -1)
    images = [Image.fromarray(np.clip(255. * image.cpu().numpy(), 0, 255).astype(np.uint8)) for image in samples]
    images = [image.resize((width, height), resample=Image.Resampling.LANCZOS) for image in images]
    images = [torch.from_numpy(np.array(image).astype(np.float32) / 255.0).movedim(-1, 0) for image in images]
    return torch.stack(images).to(samples.device, samples.dtype)


def resize(image, width: int, height: int, method: str, multiple_of: int):
    """essentials `ImageResize+` (interpolation lanczos, condition always; pin essentials 9d9f4be…) →
    (image, width, height). method: "stretch" | "keep proportion" | "fill / crop" | "pad"."""
    import torch
    import torch.nn.functional as F

    MAX_RESOLUTION = 16384  # nodes.MAX_RESOLUTION
    _, oh, ow, _ = image.shape
    x = y = x2 = y2 = 0
    pad_left = pad_right = pad_top = pad_bottom = 0
    if multiple_of > 1:
        width = width - (width % multiple_of)
        height = height - (height % multiple_of)
    if method in ("keep proportion", "pad"):
        if width == 0 and oh < height:
            width = MAX_RESOLUTION
        elif width == 0 and oh >= height:
            width = ow
        if height == 0 and ow < width:
            height = MAX_RESOLUTION
        elif height == 0 and ow >= width:
            height = oh
        ratio = min(width / ow, height / oh)
        new_width, new_height = round(ow * ratio), round(oh * ratio)
        if method == "pad":
            pad_left = (width - new_width) // 2
            pad_right = width - new_width - pad_left
            pad_top = (height - new_height) // 2
            pad_bottom = height - new_height - pad_top
        width, height = new_width, new_height
    elif method.startswith("fill"):
        width = width if width > 0 else ow
        height = height if height > 0 else oh
        ratio = max(width / ow, height / oh)
        new_width, new_height = round(ow * ratio), round(oh * ratio)
        x = (new_width - width) // 2
        y = (new_height - height) // 2
        x2, y2 = x + width, y + height
        if x2 > new_width:
            x -= (x2 - new_width)
        if x < 0:
            x = 0
        if y2 > new_height:
            y -= (y2 - new_height)
        if y < 0:
            y = 0
        width, height = new_width, new_height
    else:
        width = width if width > 0 else ow
        height = height if height > 0 else oh

    outputs = lanczos(image.permute(0, 3, 1, 2), width, height)
    if method == "pad" and (pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0):
        outputs = F.pad(outputs, (pad_left, pad_right, pad_top, pad_bottom), value=0)
    outputs = outputs.permute(0, 2, 3, 1)
    if method.startswith("fill") and (x > 0 or y > 0 or x2 > 0 or y2 > 0):
        outputs = outputs[:, y:y2, x:x2, :]
    if multiple_of > 1 and (outputs.shape[2] % multiple_of != 0 or outputs.shape[1] % multiple_of != 0):
        width, height = outputs.shape[2], outputs.shape[1]
        x = (width % multiple_of) // 2
        y = (height % multiple_of) // 2
        x2 = width - ((width % multiple_of) - x)
        y2 = height - ((height % multiple_of) - y)
        outputs = outputs[:, y:y2, x:x2, :]
    outputs = torch.clamp(outputs, 0, 1)
    return outputs, outputs.shape[2], outputs.shape[1]


# ---------------------------------------------------------------------------
# Steps 3 / 5 — control input + diffusion mask media (eden Eden_AllMediaLoader)
# ---------------------------------------------------------------------------

VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v")


def _max_size(image, max_res: int):
    """eden general_utils.resize_image_max_size."""
    from PIL import Image

    w, h = image.size
    if max_res <= 0 or (w <= max_res and h <= max_res):
        return image
    if w > h:
        new_w, new_h = max_res, int(h * (max_res / w))
    else:
        new_w, new_h = int(w * (max_res / h)), max_res
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _video_frames(path: str, force_rate: float, cap: int, max_res: int) -> list:
    """eden general_utils.load_video_frames (OpenCV, sequential)."""
    import cv2
    import numpy as np
    from PIL import Image

    vc = cv2.VideoCapture(path)
    if not vc.isOpened():
        raise ValueError(f"Cannot open video file: {path}")
    original_fps = vc.get(cv2.CAP_PROP_FPS)
    interval = max(1, round(original_fps / force_rate)) if force_rate > 0 and original_fps > 0 else 1
    frames, index = [], 0
    while cap <= 0 or len(frames) < cap:
        if index % interval:
            if not vc.grab():
                break
        else:
            ok, frame = vc.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]
            if max_res > 0 and max(w, h) > max_res:
                frame = np.asarray(_max_size(Image.fromarray(frame), max_res))
            frames.append(frame)
        index += 1
    vc.release()
    if not frames:
        raise ValueError(f"No frames extracted from video: {path}")
    return frames


def _gif_frames(path: str, force_rate: float, cap: int, max_res: int) -> list:
    """eden general_utils.load_gif_frames (a still GIF = one frame)."""
    import numpy as np
    from PIL import Image, ImageSequence

    gif = Image.open(path)
    if not getattr(gif, "is_animated", False):
        return [np.asarray(_max_size(gif, max_res).convert("RGB"))]
    duration = gif.info.get("duration", 100)
    original_fps = 1000 / duration if duration else 10.0
    interval = max(1, round(original_fps / force_rate)) if force_rate > 0 else 1
    frames = []
    for i, frame in enumerate(ImageSequence.Iterator(gif)):
        if cap > 0 and len(frames) >= cap:
            break
        if i % interval == 0:
            frames.append(np.asarray(_max_size(frame.convert("RGB"), max_res)))
    if not frames:
        raise ValueError(f"No frames extracted from GIF: {path}")
    return frames


def load_media(path: str, image_load_cap: int, force_rate: float, max_res: int):
    """eden `Eden_AllMediaLoader` for one local file (what `contract.stage_media` hands the pipeline: an image,
    a .gif or a video; pin eden 52e5b2d…) → (frames (n, H, W, 3) float32 on the CPU, n)."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    lower = path.lower()
    if lower.endswith(VIDEO_EXTENSIONS):
        frames = _video_frames(path, force_rate, image_load_cap, max_res)
    elif lower.endswith(".gif"):
        frames = _gif_frames(path, force_rate, image_load_cap, max_res)
    else:
        frames = [np.asarray(_max_size(ImageOps.exif_transpose(Image.open(path)), max_res).convert("RGB"))]
    images = torch.from_numpy(np.stack(frames)).float().div_(255.0)
    return images, images.shape[0]


# ---------------------------------------------------------------------------
# Step 4 — style mapping (eden Animation_RGB_Mask, MaskFromRGB_KMeans; core MaskToImage)
# ---------------------------------------------------------------------------

def rgb_bands(total_frames: int, num_colors: int, bands_visible: float, mode: str, width: int, height: int):
    """eden `Animation_RGB_Mask` (img_utils/animation.py `Animation`): a looping grayscale band animation,
    num_colors shades from white to black → (total_frames, H, W, 3) float32 on the CPU."""
    import numpy as np
    import torch

    w, h, n = width, height, num_colors
    shades = np.linspace(255, 0, n, dtype=np.uint8).astype(np.float32) / 255.0
    invert = any(k in mode for k in ("_outwards", "_down", "_right", "_counter"))

    def angle_map():
        x, y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        return (np.arctan2(y, x) + np.pi) % (2 * np.pi)

    frames = np.empty((total_frames, h, w), dtype=np.float32)
    if "pushing_segments" in mode:
        angle = angle_map()
        total_rotations = max(1, total_frames // n)
        for f in range(total_frames):
            progress = (f % total_rotations) / total_rotations
            if invert:
                progress = 1 - progress
            current = (f // total_rotations) % n
            mask = angle > progress * 2 * np.pi if invert else angle < progress * 2 * np.pi
            frames[f] = shades[np.where(mask, (current + 1) % n, current)]
    else:
        if "concentric_circles" in mode:
            cx, cy = w / 2, h / 2
            yy, xx = np.ogrid[:h, :w]
            radius = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / min(cx, cy)
            base = radius / (1 / bands_visible)
        elif "concentric_rectangles" in mode:
            xx, yy = np.meshgrid(np.linspace(-w // 2, w // 2, w), np.linspace(-h // 2, h // 2, h))
            base = np.maximum(np.abs(xx), np.abs(yy)) / ((max(w, h) / 2) / bands_visible)
        elif "vertical_stripes" in mode:
            base = np.tile(np.linspace(0, w - 1, w), (h, 1)) / (w / bands_visible)
        elif "horizontal_stripes" in mode:
            base = np.tile(np.linspace(0, h - 1, h)[:, np.newaxis], (1, w)) / (h / bands_visible)
        elif "rotating_segments" in mode:
            base = (angle_map() / (2 * np.pi)) * n
        else:
            raise ValueError(f"Unknown mode {mode}")
        for f in range(total_frames):
            shift = f * n / total_frames
            phase = (-shift if "rotating_segments" in mode else shift) % n
            phase = -phase if invert else phase
            idx = np.floor((base + phase) % n).astype(int)
            frames[f] = shades[np.mod(idx, n)]
    return torch.from_numpy(frames).unsqueeze(-1).repeat(1, 1, 1, 3)


def _rgb_to_lab(srgb):
    """eden img_utils.rgb_to_lab: sRGB [..., 3] → CIE Lab (D65), on the GPU."""
    import torch

    device = _device()
    px = torch.reshape(srgb, [-1, 3]).to(device)
    lin, exp = (px <= 0.04045).float(), (px > 0.04045).float()
    rgb = (px / 12.92 * lin) + (((px + 0.055) / 1.055) ** 2.4) * exp
    rgb_to_xyz = torch.tensor([[0.412453, 0.212671, 0.019334], [0.357580, 0.715160, 0.119193],
                               [0.180423, 0.072169, 0.950227]], dtype=torch.float32, device=device)
    xyz = torch.mul(torch.mm(rgb, rgb_to_xyz),
                    torch.tensor([1 / 0.950456, 1.0, 1 / 1.088754], dtype=torch.float32, device=device))
    eps = 6.0 / 29.0
    lin, exp = (xyz <= (eps ** 3)).float(), (xyz > (eps ** 3)).float()
    f = (xyz / (3 * eps ** 2) + 4.0 / 29.0) * lin + ((xyz + 0.000001) ** (1.0 / 3.0)) * exp
    f_to_lab = torch.tensor([[0.0, 500.0, 0.0], [116.0, -500.0, 200.0], [0.0, 0.0, -200.0]],
                            dtype=torch.float32, device=device)
    lab = torch.mm(f, f_to_lab) + torch.tensor([-16.0, 0.0, 0.0], dtype=torch.float32, device=device)
    return torch.reshape(lab, srgb.shape)


def _sq_dists(a, b):
    a_sq = (a * a).sum(dim=1, keepdim=True)
    b_sq = (b * b).sum(dim=1).unsqueeze(0)
    return (a_sq + b_sq - 2.0 * a @ b.t()).clamp_min(0.0)


def _kmeans(x, k: int, iters: int = 25, tol: float = 1e-4, seed: int = 12345):
    """eden clustering.kmeans_torch: KMeans++ init + Lloyd iterations, seeded — with one deliberate change: the
    per-cluster sums are plain reductions instead of `scatter_add_`, whose CUDA float atomics made the node
    differ from itself run to run (masks ±1e-3, so a colour-region render like q1 was not reproducible;
    native/components.py::c_leaf measured it). Same arithmetic otherwise, so this lands within that noise."""
    import torch

    n = x.shape[0]
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    centers = x[torch.randint(0, n, (1,), device=x.device, generator=g)]
    for _ in range(1, k):
        dist2 = _sq_dists(x, centers).min(dim=1).values
        probs = dist2 / (dist2.sum() + 1e-12)
        centers = torch.cat([centers, x[torch.multinomial(probs, 1, generator=g)]], dim=0)
    prev = None
    for _ in range(iters):
        dist2 = _sq_dists(x, centers)
        labels = dist2.argmin(dim=1)
        inertia = dist2.gather(1, labels.unsqueeze(1)).sum()
        counts = torch.bincount(labels, minlength=k).clamp_min(1).unsqueeze(1).to(centers.dtype)
        new = torch.stack([x[labels == j].sum(dim=0) for j in range(k)]) / counts
        if prev is not None and (prev - inertia).abs() < tol * (prev + 1e-12):
            return new
        centers, prev = new, inertia
    return centers


def _separable_blur(masks, sigma: float):
    """eden clustering._separable_gaussian_blur (replicate padding)."""
    import torch
    import torch.nn.functional as F

    if sigma < 0.5:
        return masks
    b, k, h, w = masks.shape
    radius = int(3.0 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, device=masks.device, dtype=masks.dtype)
    k1d = torch.exp(-0.5 * (x / sigma) ** 2)
    k1d = k1d / k1d.sum()
    m = masks.reshape(b * k, 1, h, w)
    m = F.conv2d(F.pad(m, (radius, radius, 0, 0), mode="replicate"), k1d.reshape(1, 1, 1, -1))
    m = F.conv2d(F.pad(m, (0, 0, radius, radius), mode="replicate"), k1d.reshape(1, 1, -1, 1))
    return m.reshape(b, k, h, w)


def kmeans_masks(image, n_clusters: int, softness: float):
    """eden `MaskFromRGB_KMeans(equalize_areas=0)` (img_utils/clustering.py): k-means in Lab over the whole
    clip (content-seeded), clusters sorted dark → light, hard per-pixel labels, Gaussian-softened and
    renormalised → a 9-tuple like the node's outputs: masks 1–8 (n, H, W) (zeros past n_clusters) + the
    combined preview, all on the input's device."""
    import hashlib

    import torch
    import torch.nn.functional as F

    MAX_SAMPLES = 200_000
    device = _device()
    original_device = image.device
    image = image.to(device)
    b, h, w, _ = image.shape
    k = n_clusters
    with torch.no_grad():
        lab = torch.stack([_rgb_to_lab(img) for img in image])
        del image  # its device copy (≈ 2.3 GB at 24 s / 1 MP) is dead once `lab` exists
        lab_flat = lab.reshape(-1, 3).float()
        n = lab_flat.shape[0]
        seed = int.from_bytes(hashlib.blake2b(lab_flat.mean(dim=0).cpu().numpy().tobytes(), digest_size=8).digest(),
                              "little") & 0x7FFFFFFF
        if n > MAX_SAMPLES:
            g = torch.Generator(device=device)
            g.manual_seed(seed)
            fit = lab_flat[torch.randperm(n, device=device, generator=g)[:MAX_SAMPLES]]
        else:
            fit = lab_flat
        centers = _kmeans(fit, k, iters=25, seed=seed)
        centers = centers[centers[:, 0].argsort()]
        cluster_vals = torch.arange(k, device=device, dtype=torch.float32) / max(k - 1, 1)
        # Labels → blur → renormalise → combined, per chunk of ≈ 64 Mpx of masks (every op is per frame or per
        # pixel: bit-identical to the whole clip at once, which peaked at ≈ 4 × frames·k·h·w floats and OOMed a
        # 24 GB card on a 24 s 6-style 1 MP render; docs/reference/local-gpu.md). Results go straight to the input's
        # device.
        out = [torch.empty(b, h, w, device=original_device) for _ in range(min(k, 8))]
        combined = torch.empty(b, h, w, device=original_device)
        step = max(1, int(64e6 // (k * h * w)))
        for s in range(0, b, step):
            e = min(b, s + step)
            masks = torch.empty(e - s, k, h, w, device=device)
            for i in range(s, e):
                labels = _sq_dists(lab[i].reshape(-1, 3).float(), centers).sqrt().argmin(dim=1)
                masks[i - s] = F.one_hot(labels, k).float().T.reshape(k, h, w)
            masks = _separable_blur(masks, softness * min(h, w) * 0.02)
            masks = masks / masks.sum(dim=1, keepdim=True).clamp_min(1e-8)
            combined[s:e] = torch.einsum("bkhw,k->bhw", masks, cluster_vals)
            for j, o in enumerate(out):
                o[s:e] = masks[:, j]
    zeros = torch.zeros(b, h, w, device=original_device)  # one tensor shared by every unused slot
    return tuple(out) + (zeros,) * (8 - len(out)) + (combined,)


def mask_to_image(mask):
    """core `MaskToImage`."""
    return mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])).movedim(1, -1).expand(-1, -1, -1, 3)


# ---------------------------------------------------------------------------
# Step 5 — diffusion mask (core ImageToMask / GrowMask, essentials MaskBlur+)
# ---------------------------------------------------------------------------

def grow_mask(mask, expand: int, tapered_corners: bool):
    """core `GrowMask`: `expand` grey dilations (erosions if < 0) with a 3×3 cross (tapered) or square."""
    import numpy as np
    import scipy.ndimage
    import torch

    c = 0 if tapered_corners else 1
    kernel = np.array([[c, 1, c], [1, 1, 1], [c, 1, c]])
    out = []
    for m in mask.reshape((-1, mask.shape[-2], mask.shape[-1])):
        o = m.numpy()
        for _ in range(abs(expand)):
            o = (scipy.ndimage.grey_erosion if expand < 0 else scipy.ndimage.grey_dilation)(o, footprint=kernel)
        out.append(torch.from_numpy(o))
    return torch.stack(out, dim=0)


def mask_blur(mask, amount: int):
    """essentials `MaskBlur+(device="gpu")`: torchvision Gaussian blur, kernel `amount` (made odd), on the GPU,
    result back on the CPU (ComfyUI's intermediate device)."""
    import torchvision.transforms.v2 as T

    if amount == 0:
        return mask
    mask = mask.to(_device())
    if amount % 2 == 0:
        amount += 1
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    return T.functional.gaussian_blur(mask.unsqueeze(1), amount).squeeze(1).to("cpu")


# ---------------------------------------------------------------------------
# Step 8 — preprocessors (comfyui_controlnet_aux AIO_Preprocessor → custom_controlnet_aux detectors)
# ---------------------------------------------------------------------------

_DETECTORS: dict = {}  # preprocessor → its loaded detector (`detector`); the model manager evicts from it
# Preprocessors whose detector has weights → (from_pretrained args, kwargs, files under the pack's ckpts/: the
# model manager's size estimate). Scribble XDoG, Canny and "none" have none: they cost no VRAM.
DETECTORS = {
    "DepthAnythingV2Preprocessor": ((), {"filename": "depth_anything_v2_vitl.pth"},
                                    ("depth-anything/Depth-Anything-V2-Large/depth_anything_v2_vitl.pth",)),
    "OpenposePreprocessor": ((), {}, tuple(f"lllyasviel/Annotators/{f}.pth"
                                           for f in ("body_pose_model", "hand_pose_model", "facenet"))),
    "AnyLineArtPreprocessor_aux": (("TheMistoAI/MistoLine", "MTEED.pth"), {"subfolder": "Anyline"},
                                   ("TheMistoAI/MistoLine/Anyline/MTEED.pth",)),
}


def _aux(root: str):
    """Make `custom_controlnet_aux` importable from the vendored pack (what the pack's __init__ does)."""
    pack = Path(root) / "custom_nodes" / "comfyui_controlnet_aux"
    src = str((pack / "src").resolve())
    if src not in sys.path:
        sys.path.insert(0, src)
        for pkg in ("custom_controlnet_aux", "custom_mmpkg"):
            sys.path.append(str(pack / "src" / pkg))
    os.environ.setdefault("AUX_ANNOTATOR_CKPTS_PATH", str(pack / "ckpts"))
    os.environ.setdefault("AUX_USE_SYMLINKS", "False")


def detector_class(preprocessor: str, root: str):
    """The custom_controlnet_aux detector class of a preprocessor in DETECTORS (imports it)."""
    _aux(root)
    if preprocessor == "DepthAnythingV2Preprocessor":
        from custom_controlnet_aux.depth_anything_v2 import DepthAnythingV2Detector as cls
    elif preprocessor == "OpenposePreprocessor":
        from custom_controlnet_aux.open_pose import OpenposeDetector as cls
    else:
        from custom_controlnet_aux.teed import TEDDetector as cls
    return cls


def detector_files(preprocessor: str, root: str) -> tuple[str, ...]:
    pack = Path(root) / "custom_nodes" / "comfyui_controlnet_aux" / "ckpts"
    return tuple(str(pack / f) for f in DETECTORS[preprocessor][2])


def detector(preprocessor: str, root: str):
    """comfyui_controlnet_aux utils.cached_detector (the lab's patch): the preprocessor's detector, loaded on the
    GPU once per process (`_DETECTORS`). Only for preprocessors in DETECTORS."""
    if preprocessor not in _DETECTORS:
        args, kwargs, _files = DETECTORS[preprocessor]
        _DETECTORS[preprocessor] = detector_class(preprocessor, root).from_pretrained(*args, **kwargs).to(_device())
    return _DETECTORS[preprocessor]


def _annotate(model, frames, resolution: int, **kwargs):
    """comfyui_controlnet_aux utils.common_annotator_call (per frame, uint8 in, float out)."""
    import numpy as np
    import torch

    detect_resolution = resolution if isinstance(resolution, int) and resolution >= 64 else 512
    out = None
    for i, image in enumerate(frames):
        np_image = np.asarray(image.cpu() * 255., dtype=np.uint8)
        res = model(np_image, output_type="np", detect_resolution=detect_resolution, **kwargs)
        res = torch.from_numpy(res.astype(np.float32) / 255.0)
        if out is None:
            out = torch.zeros(frames.shape[0], *res.shape, dtype=torch.float32)
        out[i] = res
    return out


def preprocess(preprocessor: str, frames, resolution: int, root: str):
    """`AIO_Preprocessor(preprocessor, resolution)` with each preprocessor node's default inputs (pin
    comfyui_controlnet_aux 136f125…; the five spec.yaml choices + "none") → (n, H, W, 3) float32 on the CPU."""
    import numpy as np
    import torch

    if preprocessor == "none":
        return frames
    _aux(root)
    if preprocessor == "Scribble_XDoG_Preprocessor":
        from custom_controlnet_aux.scribble import ScribbleXDog_Detector

        return _annotate(ScribbleXDog_Detector(), frames, resolution, thr_a=32)
    if preprocessor == "CannyEdgePreprocessor":
        from custom_controlnet_aux.canny import CannyDetector

        return _annotate(CannyDetector(), frames, resolution, low_threshold=100, high_threshold=200)
    if preprocessor == "DepthAnythingV2Preprocessor":
        return _annotate(detector(preprocessor, root), frames, resolution, max_depth=1)
    if preprocessor == "OpenposePreprocessor":
        model = detector(preprocessor, root)
        return _annotate(lambda image, **kw: model(image, **kw)[0], frames, resolution, include_hand=True,
                         include_face=True, include_body=True, image_and_json=True, xinsr_stick_scaling=False)
    if preprocessor == "AnyLineArtPreprocessor_aux":  # node_wrappers/anyline.py: MTEED lines ∪ cleaned lineart
        from custom_controlnet_aux.lineart_standard import LineartStandardDetector
        from skimage import morphology

        teed = detector(preprocessor, root)
        mteed = _annotate(teed, frames, resolution).numpy()
        lineart = _annotate(LineartStandardDetector(), frames, resolution, guassian_sigma=2,
                            intensity_threshold=3).numpy()
        out = []
        for i in range(len(frames)):
            la = lineart[i][:, :, 0]
            la = np.expand_dims(np.where((la >= 0) & (la <= 1), la, 0), 2).repeat(3, axis=2)
            la = la * morphology.remove_small_objects(la.astype(bool), min_size=36, connectivity=1)
            top, base = la, mteed[i]
            mask = top.astype(bool)
            out.append(torch.from_numpy(base * (~mask) + (1 - (1 - top) * (1 - base)) * mask))
        return torch.stack(out)
    raise ValueError(f"unknown preprocessor {preprocessor!r}")


# ---------------------------------------------------------------------------
# Step 13 — ESRGAN (core UpscaleModelLoader / ImageUpscaleWithModel → spandrel)
# ---------------------------------------------------------------------------

def load_upscaler(path: str):
    """core `UpscaleModelLoader`: comfy.utils.load_torch_file + spandrel → an ImageModelDescriptor (eval, CPU)."""
    import torch
    from spandrel import ImageModelDescriptor, ModelLoader

    if path.lower().endswith((".safetensors", ".sft")):
        import safetensors.torch

        sd = safetensors.torch.load_file(path, device="cpu")
    else:
        pl_sd = torch.load(path, map_location="cpu", weights_only=True)
        if "state_dict" in pl_sd:
            sd = pl_sd["state_dict"]
        elif len(pl_sd) == 1:
            sd = next(iter(pl_sd.values()))
            sd = sd if isinstance(sd, dict) else pl_sd
        else:
            sd = pl_sd
    if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
        sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    out = ModelLoader().load_from_state_dict(sd).eval()
    if not isinstance(out, ImageModelDescriptor):
        raise Exception("Upscale model must be a single-image model.")
    return out


_FP16_NETS: dict = {}


def esrgan_fp16(upscale_model, image, batch: int = 4, tick=None, size: tuple[int, int] | None = None):
    """Step 13's default since batch 1 (S3): the spandrel net in fp16 / channels_last on whole frames, `batch`
    frames per call (≈ 3× faster than the node's tiled fp32 path, output ≈ RIFE noise from it). A private fp16
    copy of the net is kept, so the fp32 loader output stays untouched. (N, H, W, 3) → (N, H·s, W·s, 3) on the CPU.
    `size` (w, h): step 13's stretch to it, per batch, kept as uint8 ((N, h', w', 3); the lanczos already rounds
    through uint8, so `dequantize` gives back its exact floats) instead of the whole clip at H·s × W·s in fp32."""
    import torch

    dev = _device()
    net = esrgan_fp16_net(upscale_model)
    out = None
    for i in range(0, image.shape[0], batch):
        x = image[i:i + batch].movedim(-1, -3).to(dev, torch.float16).contiguous(memory_format=torch.channels_last)
        y = net(x).float().clamp(0, 1).movedim(-3, -1).cpu()
        if size is not None and (y.shape[2], y.shape[1]) != size:
            y = to_uint8(resize(y, *size, "stretch", 2)[0])
        if out is None:
            out = torch.empty((image.shape[0], *y.shape[1:]), dtype=y.dtype)
        out[i:i + len(y)] = y
        if tick:
            tick(min(i + batch, image.shape[0]), image.shape[0])
    return out


def esrgan_fp16_net(upscale_model):
    """`esrgan_fp16`'s private fp16 / channels_last GPU copy of the loaded net, made once per upscaler
    (`_FP16_NETS`, keyed by the loader output's id; the model manager drops the entry with the upscaler)."""
    import copy

    import torch

    key = id(upscale_model)
    if key not in _FP16_NETS:
        net = copy.deepcopy(upscale_model.model).to(_device()).half().eval()
        _FP16_NETS[key] = net.to(memory_format=torch.channels_last)
    return _FP16_NETS[key]


def _tiled_scale(samples, function, tile: int, overlap: int, upscale_amount, out_channels: int = 3):
    """comfy.utils.tiled_scale_multidim for 2-D tiles (feathered overlap, output on the CPU)."""
    import torch

    dims = 2
    up = [upscale_amount] * dims
    ov = [overlap] * dims
    tiles = (tile, tile)
    output = torch.empty([samples.shape[0], out_channels] + [round(up[i] * samples.shape[2 + i]) for i in range(dims)],
                         device="cpu")
    for b in range(samples.shape[0]):
        s = samples[b:b + 1]
        if all(s.shape[d + 2] <= tiles[d] for d in range(dims)):
            output[b:b + 1] = function(s).to("cpu")
            continue
        size = [round(up[i] * s.shape[2 + i]) for i in range(dims)]
        out = torch.zeros([s.shape[0], out_channels] + size, device="cpu")
        out_div = torch.zeros([s.shape[0], out_channels] + size, device="cpu")
        positions = [range(0, s.shape[d + 2] - ov[d], tiles[d] - ov[d]) if s.shape[d + 2] > tiles[d] else [0]
                     for d in range(dims)]
        for it in itertools.product(*positions):
            s_in, upscaled = s, []
            for d in range(dims):
                pos = max(0, min(s.shape[d + 2] - ov[d], it[d]))
                length = min(tiles[d], s.shape[d + 2] - pos)
                s_in = s_in.narrow(d + 2, pos, length)
                upscaled.append(round(up[d] * pos))
            ps = function(s_in).to("cpu")
            mask = torch.ones_like(ps)
            for d in range(2, dims + 2):
                feather = round(up[d - 2] * ov[d - 2])
                if feather >= mask.shape[d]:
                    continue
                for t in range(feather):
                    a = (t + 1) / feather
                    mask.narrow(d, t, 1).mul_(a)
                    mask.narrow(d, mask.shape[d] - 1 - t, 1).mul_(a)
            o, o_d = out, out_div
            for d in range(dims):
                o = o.narrow(d + 2, upscaled[d], mask.shape[d + 2])
                o_d = o_d.narrow(d + 2, upscaled[d], mask.shape[d + 2])
            o.add_(ps * mask)
            o_d.add_(mask)
        output[b:b + 1] = out / out_div
    return output


def esrgan_tiled(upscale_model, image):
    """core `ImageUpscaleWithModel`: the graph's path (fp32, 512 px tiles, 32 px overlap; halves the tile on
    OOM down to 128). Only `exp={"esrgan_fast": False}` (and parity's REFERENCE_EXP) take it."""
    import torch

    dev = _device()
    upscale_model.to(dev)
    in_img = image.movedim(-1, -3).to(dev)
    tile, overlap = 512, 32
    try:
        while True:
            try:
                with torch.inference_mode():
                    s = _tiled_scale(in_img, lambda a: upscale_model(a), tile, overlap, upscale_model.scale)
                break
            except torch.cuda.OutOfMemoryError:
                tile //= 2
                if tile < 128:
                    raise
    finally:
        upscale_model.to("cpu")
    return torch.clamp(s.movedim(-3, -1), min=0, max=1.0)


# ---------------------------------------------------------------------------
# Step 14 — RIFE (Frame-Interpolation `RIFE VFI` → rife_arch.IFNet)
# ---------------------------------------------------------------------------

RIFE_ARCH = {"rife47.pth": "4.7", "rife49.pth": "4.7", "rife417.pth": "4.17", "rife426.pth": "4.26",
             "sudo_rife4_269.662_testV1_scale1.pth": "4.0"}  # the node's CKPT_NAME_VER_DICT
_RIFE_NETS: dict = {}  # (ckpt, dtype, torch_compile) → IFNet, like the node's _model_cache


def _rife_arch(root: str):
    """The vendored `rife_arch` module (plain torch; ComfyUI's import of it is reused when booted)."""
    for name, mod in list(sys.modules.items()):
        if name.endswith("vfi_models.rife.rife_arch"):
            return mod
    path = Path(root) / "custom_nodes" / "ComfyUI-Frame-Interpolation" / "vfi_models" / "rife" / "rife_arch.py"
    spec = importlib.util.spec_from_file_location("tflab_rife_arch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["tflab_rife_arch"] = mod
    return mod


def rife_path(root: str, ckpt_name: str) -> Path:
    return Path(root) / "custom_nodes" / "ComfyUI-Frame-Interpolation" / "ckpts" / "rife" / ckpt_name


def rife_net(root: str, ckpt_name: str, dtype: str, torch_compile: bool, state_dict: dict | None = None):
    """The cached IFNet for (ckpt, dtype, compile), loaded on first use (`state_dict` overrides the file:
    `exp.preload_rife` strips training-only keys)."""
    import torch

    key = (ckpt_name, dtype, torch_compile)
    if key not in _RIFE_NETS:
        net = _rife_arch(root).IFNet(arch_ver=RIFE_ARCH[ckpt_name])
        net.load_state_dict(state_dict if state_dict is not None
                            else torch.load(rife_path(root, ckpt_name), weights_only=False))
        if dtype != "float32":
            net = net.to(getattr(torch, dtype))
        net.eval().to(_device())
        _RIFE_NETS[key] = torch.compile(net) if torch_compile else net
    return _RIFE_NETS[key]


def rife(frames, *, root: str, ckpt_name: str, multiplier: int, scale_factor: float, dtype: str = "float32",
         torch_compile: bool = False, batch_size: int = 1, fast_mode: bool = True, ensemble: bool = True,
         clear_cache_after_n_frames: int = 36, tick=None, quantize: bool = False):
    """Frame-Interpolation `RIFE VFI` (pin 4a6c3e6…): `multiplier − 1` frames between each pair, IFNet called
    positionally exactly as the node does — so `fast_mode` lands on IFNet's `training` and `ensemble` on its
    `fastmode` (ensembling never runs; docs/reference/pipeline.md traps). (N, H, W, 3) → ((N−1)·m + 1, H, W, 3).
    `frames` may be uint8 (`dequantize`d per pair). `quantize`: each frame goes straight into one preallocated
    uint8 tensor (`to_uint8`, the encode's bytes) instead of an fp32 list + `torch.cat` (≈ 33 GB at 1080p × 768)."""
    import gc

    import torch

    torch_dtype = getattr(torch, dtype)
    dev = _device()
    arch = RIFE_ARCH[ckpt_name]
    if arch == "4.26":
        ensemble = False
    net = rife_net(root, ckpt_name, dtype, torch_compile)
    frames = frames[..., :3].movedim(-1, 1)  # n h w c → n c h w
    n_pairs = len(frames) - 1

    def frame(p):
        return dequantize(frames[p:p + 1])

    if quantize:
        store = torch.empty((n_pairs * multiplier + 1, frames.shape[2], frames.shape[3], 3), dtype=torch.uint8)

        def put(i, f):  # what `torch.cat(out).to(float32).movedim(1, -1)` then the encode's quantisation make of it
            store[i:i + 1] = to_uint8(f.to(torch.float32).movedim(1, -1))
    if arch == "4.26":
        scale_list = [16 / scale_factor, 8 / scale_factor, 4 / scale_factor, 2 / scale_factor, 1 / scale_factor]
    else:
        scale_list = [8 / scale_factor, 4 / scale_factor, 2 / scale_factor, 1 / scale_factor]
    tasks = [(p, step / multiplier) for p in range(n_pairs) for step in range(1, multiplier)]
    remaining = {p: max(multiplier - 1, 0) for p in range(n_pairs)}
    results: dict[int, list] = {p: [] for p in range(n_pairs)}
    since_clear, pos = 0, 0
    with torch.inference_mode():
        while pos < len(tasks):
            batch = tasks[pos:pos + batch_size]
            f0 = torch.cat([frame(p) for p, _ in batch], dim=0).to(dev, dtype=torch_dtype)
            f1 = torch.cat([frame(p + 1) for p, _ in batch], dim=0).to(dev, dtype=torch_dtype)
            ts = torch.tensor([t for _, t in batch], dtype=torch_dtype, device=dev).view(-1, 1, 1, 1)
            mid = net(f0, f1, ts, scale_list, fast_mode, ensemble).clamp(0, 1).detach().cpu()
            for i, (p, _) in enumerate(batch):
                if quantize:  # pair p's k-th in-between lands at p·m + k
                    put(p * multiplier + multiplier - remaining[p], mid[i:i + 1].to(dtype=torch_dtype))
                else:
                    results[p].append(mid[i:i + 1].to(dtype=torch_dtype))
                remaining[p] -= 1
                if remaining[p] == 0:
                    since_clear += 1
                    if since_clear >= clear_cache_after_n_frames:
                        torch.cuda.empty_cache()
                        gc.collect()
                        since_clear = 0
            pos += len(batch)
            if tick:
                tick(pos, len(tasks))
    torch.cuda.empty_cache()
    if quantize:
        for p in range(n_pairs + 1):
            put(p * multiplier, frame(p).to(dtype=torch_dtype))
        return store
    out = []
    for p in range(n_pairs):
        out.append(frame(p).to(dtype=torch_dtype))
        out.extend(results[p])
    out.append(frame(n_pairs).to(dtype=torch_dtype))
    return torch.cat(out, dim=0).to(torch.float32).movedim(1, -1)[..., :3].cpu()


# ---------------------------------------------------------------------------
# Step 15 — encode (VideoHelperSuite VHS_VideoCombine → ffmpeg)
# ---------------------------------------------------------------------------

# video_formats/*.json main_pass of the lab's VHS pin (4d907be…), `pix_fmt` / `crf` filled in by `encode`
_BT709 = ["-vf", "scale=out_color_matrix=bt709",
          "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
MAIN_PASS = {
    "video/h264-mp4": ["-n", "-c:v", "libx264", "-pix_fmt", "{pix_fmt}", "-crf", "{crf}", *_BT709],
    "video/h265-mp4": ["-n", "-c:v", "libx265", "-vtag", "hvc1", "-pix_fmt", "{pix_fmt}", "-crf", "{crf}",
                       "-preset", "medium", "-x265-params", "log-level=quiet", *_BT709],
}
FAKE_TRC = "bt709"  # both formats' "fake_trc"
_FFMPEG: list[str] = []


def ffmpeg_path() -> str:
    """VHS utils' ffmpeg pick: $VHS_FORCE_FFMPEG_PATH, else the most "suitable" of imageio-ffmpeg's binary and
    the system one (libvpx / 264 / 265 / svtav1 / opus support + build year), so encodes use the same binary."""
    if _FFMPEG:
        return _FFMPEG[0]
    if "VHS_FORCE_FFMPEG_PATH" in os.environ:
        _FFMPEG.append(os.environ["VHS_FORCE_FFMPEG_PATH"])
        return _FFMPEG[0]

    def suitability(path):
        try:
            version = subprocess.run([path, "-version"], check=True, capture_output=True).stdout.decode(
                "utf-8", "backslashreplace")
        except Exception:  # noqa: BLE001
            return 0
        score = sum(s for c, s in (("libvpx", 20), ("264", 10), ("265", 3), ("svtav1", 5), ("libopus", 1))
                    if version.find(c) >= 0)
        i = version.find("2000-2")
        if i >= 0 and version[i + 6:i + 9].isnumeric():
            score += int(version[i + 6:i + 9])
        return score

    paths = []
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        paths.append(get_ffmpeg_exe())
    except Exception:  # noqa: BLE001
        pass
    if "VHS_USE_IMAGEIO_FFMPEG" in os.environ and paths:
        _FFMPEG.append(paths[0])
        return _FFMPEG[0]
    if shutil.which("ffmpeg"):
        paths.append(shutil.which("ffmpeg"))
    if not paths:
        raise FileNotFoundError("ffmpeg not found")
    _FFMPEG.append(paths[0] if len(paths) == 1 else max(paths, key=suitability))
    return _FFMPEG[0]


def encode(images, fps: float, out_dir: Path, filename: str, settings: dict) -> Path:
    """`VHS_VideoCombine(images, frame_rate=fps, loop_count=0, pingpong=False, save_output=True, **settings)`:
    float → uint8 with +0.5 rounding, RGB-tagged rawvideo into ffmpeg with the format's main_pass, the
    metadata pass when settings["save_metadata"]. Writes `<out_dir>/<filename>_<counter:05>.mp4` (counter =
    1 + the highest existing, as VHS numbers files) and returns it. settings: format, pix_fmt, crf,
    save_metadata (+ ignored trim_to_audio)."""
    import re

    import numpy as np
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    matcher = re.compile(f"{re.escape(filename)}_(\\d+)\\D*\\..+", re.IGNORECASE)
    counter = 1 + max([int(m.group(1)) for f in os.listdir(out_dir) if (m := matcher.fullmatch(f))] or [0])
    path = out_dir / f"{filename}_{counter:05}.mp4"
    # uint8 frames (`to_uint8`, e.g. RIFE's `quantize`) are already the bytes ffmpeg gets: no float copies
    raw = images.cpu().numpy() if images.dtype == torch.uint8 else to_uint8(images).numpy()
    h, w = raw.shape[1], raw.shape[2]
    if h % 2 or w % 2:  # VHS dim_alignment 2: replicate-pad odd sizes (commutes with the per-pixel quantisation)
        raw = np.pad(raw, ((0, 0), (-h % 2 // 2, -h % 2 - (-h % 2 // 2)), (-w % 2 // 2, -w % 2 - (-w % 2 // 2)),
                           (0, 0)), mode="edge")
        h, w = raw.shape[1], raw.shape[2]
    raw = memoryview(np.ascontiguousarray(raw).reshape(-1))  # handed to ffmpeg's stdin as is: no .tobytes() copy
    main = [a.format(pix_fmt=settings["pix_fmt"], crf=settings["crf"]) for a in MAIN_PASS[settings["format"]]]
    args = [ffmpeg_path(), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-color_range", "pc",
            "-colorspace", "rgb", "-color_primaries", "bt709", "-color_trc", FAKE_TRC,
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *main]
    res = None
    if settings.get("save_metadata"):
        meta = out_dir / f".{filename}_{counter:05}.ffmeta"
        meta.write_text(";FFMETADATA1\n")  # VHS writes prompt / workflow here; an in-process render has neither
        m_args = args[:1] + ["-i", str(meta)] + args[1:] + ["-metadata", "creation_time=now", "-movflags",
                                                            "use_metadata_tags"]
        res = subprocess.run(m_args + [str(path)], input=raw, capture_output=True).stderr
        meta.unlink(missing_ok=True)
    if res != b"":
        proc = subprocess.run(args + [str(path)], input=raw, capture_output=True)
        if proc.returncode:
            raise Exception("An error occurred in the ffmpeg subprocess:\n" + proc.stderr.decode("utf-8", "replace"))
        res = proc.stderr
    if res:
        print(res.decode("utf-8", "backslashreplace"), end="", file=sys.stderr)
    return path


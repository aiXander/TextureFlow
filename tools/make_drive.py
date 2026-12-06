# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""Procedural driving clips for TextureFlow's control_input / diffusion_mask: perfect loops at the pipeline's own
8 fps, optionally beat-synced (a VJ loop of `bars` 4/4 bars at `bpm`; 120 BPM = one beat every 4 frames).

    uv run tools/make_drive.py rings out.mp4 --seconds 8 --bpm 120
    uv run tools/make_drive.py voronoi out.mp4 --cells 5          # flat colour cells → map_shape_input_to_ip_masks
    uv run tools/make_drive.py text out.mp4 --text WZRD
    uv run tools/make_drive.py --list

Every pattern is a pure function of the loop phase, so frame N == frame 0 and any clip length loops seamlessly.
Luminance patterns are white on black (invert with --invert). `--size WxH` (default 768x432). The pipeline resamples
control clips to 8 fps by time, so writing at 8 fps means every written frame is exactly one rendered frame.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FPS = 8
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"  # Linux; elsewhere Pillow's own font
PALETTE = [(230, 40, 40), (40, 200, 60), (40, 80, 230), (240, 210, 30), (200, 40, 220), (30, 210, 220)]


def _font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default(size)


def grid(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    s = min(w, h) / 2
    return (x - w / 2) / s, (y - h / 2) / s  # centred, short side = [-1, 1]


def beat_env(t, beats, sharp=6.0):
    """1 on every beat, decaying exponentially until the next (t = loop phase 0..1, `beats` per loop)."""
    ph = (t * beats) % 1.0
    return math.exp(-sharp * ph)


def pat_rings(t, w, h, a):
    x, y = grid(w, h)
    r = np.sqrt(x * x + y * y)
    k = a.freq
    v = np.sin(2 * math.pi * (r * k - t * a.cycles))  # rings travel outward, `cycles` per loop
    return (v > a.duty * 2 - 1).astype(np.float32)


def pat_tunnel(t, w, h, a):
    """Square tunnel: concentric squares on a 1/r scale zooming in forever."""
    x, y = grid(w, h)
    r = np.maximum(np.abs(x), np.abs(y)) + 1e-3
    v = np.sin(2 * math.pi * (a.freq / r * 0.25 + t * a.cycles))
    return ((v > 0) * np.clip(r * 1.6, 0, 1)).astype(np.float32)


def pat_pulse(t, w, h, a):
    """A disc (or --sides polygon) that kicks out on every beat and relaxes."""
    e = beat_env(t, a.beats)
    x, y = grid(w, h)
    r = np.sqrt(x * x + y * y)
    ang = np.arctan2(y, x) + 2 * math.pi * t * a.cycles / max(a.sides, 1)
    if a.sides >= 3:
        n = a.sides
        r = r * np.cos(math.pi / n) / np.cos((ang % (2 * math.pi / n)) - math.pi / n)
    rad = 0.35 + 0.45 * e
    return ((r < rad) & (r > rad - a.thick)).astype(np.float32) if a.thick > 0 else (r < rad).astype(np.float32)


def pat_polygon(t, w, h, a):
    """Nested rotating polygons, alternating direction (op-art mandala)."""
    x, y = grid(w, h)
    out = np.zeros_like(x)
    for i in range(a.layers):
        n = a.sides
        rot = (1 if i % 2 else -1) * 2 * math.pi * t * a.cycles / n
        ang = np.arctan2(y, x) + rot
        r = np.sqrt(x * x + y * y) * np.cos(math.pi / n) / np.cos((ang % (2 * math.pi / n)) - math.pi / n)
        rad = 0.95 * (1 - i / a.layers)
        out = np.where(r < rad, 1.0 - (i % 2), out)
    return out.astype(np.float32)


def pat_spiral(t, w, h, a):
    x, y = grid(w, h)
    r = np.sqrt(x * x + y * y) + 1e-4
    th = np.arctan2(y, x)
    v = np.sin(a.arms * th + a.freq * 2 * math.pi * np.log(r) - 2 * math.pi * t * a.cycles)
    return (v > 0).astype(np.float32)


def pat_stripes(t, w, h, a):
    """Sine-warped stripes drifting (Bridget Riley)."""
    x, y = grid(w, h)
    warp = 0.25 * np.sin(2 * math.pi * (y * 0.8 + t))
    v = np.sin(2 * math.pi * (x * a.freq + warp * a.freq * 0.5 - t * a.cycles))
    return (v > 0).astype(np.float32)


def pat_blobs(t, w, h, a):
    """Metaballs on closed Lissajous paths: white islands on black (diffusion_mask islands)."""
    x, y = grid(w, h)
    rng = np.random.default_rng(a.seed)
    f = np.zeros_like(x)
    asp = w / h
    for _ in range(a.cells):
        fx, fy = rng.integers(1, 3, 2)
        px, py = rng.uniform(0, 2 * math.pi, 2)
        cx = 0.75 * asp * math.sin(2 * math.pi * fx * t + px)
        cy = 0.7 * math.sin(2 * math.pi * fy * t + py)
        rr = rng.uniform(0.18, 0.32)
        f += rr * rr / ((x - cx) ** 2 + (y - cy) ** 2 + 1e-4)
    return (f > 1.0).astype(np.float32)


def pat_strobe(t, w, h, a):
    """Full-frame flash on every beat (luminance strobe), decaying."""
    return np.full((h, w), beat_env(t, a.beats, sharp=a.sharp), np.float32)


def pat_lissajous(t, w, h, a):
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    s = min(w, h) * 0.45
    ph = 2 * math.pi * t
    pts = [(w / 2 + s * w / h * math.sin(3 * u + ph), h / 2 + s * math.sin(2 * u + 2 * ph))
           for u in np.linspace(0, 2 * math.pi, 600)]
    d.line(pts, fill=255, width=a.line)
    return np.asarray(img, np.float32) / 255


def pat_text(t, w, h, a):
    """A word, breathing on the beat (scale 1 → 1.1)."""
    e = beat_env(t, a.beats) if a.beats else 0.0
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    size = int(h * 0.55 * (1 + 0.1 * e))
    font = _font(size)
    while d.textlength(a.text, font=font) > w * 0.92:
        size = int(size * 0.92)
        font = _font(size)
    d.text((w / 2, h / 2), a.text, fill=255, font=font, anchor="mm")
    return np.asarray(img, np.float32) / 255


def pat_voronoi(t, w, h, a):
    """Flat colour cells whose seeds drift on closed loops: one style per cell with map_shape_input_to_ip_masks."""
    x, y = grid(w, h)
    rng = np.random.default_rng(a.seed)
    asp = w / h
    d = []
    for i in range(a.cells):
        px, py = rng.uniform(0, 2 * math.pi, 2)
        cx0, cy0 = rng.uniform(-0.6 * asp, 0.6 * asp), rng.uniform(-0.6, 0.6)
        cx = cx0 + 0.35 * math.sin(2 * math.pi * t + px)
        cy = cy0 + 0.35 * math.cos(2 * math.pi * t * (1 + i % 2) + py)
        d.append((x - cx) ** 2 + (y - cy) ** 2)
    idx = np.argmin(np.stack(d), axis=0)
    pal = np.array(PALETTE[:a.cells] + [(255, 255, 255)] * max(0, a.cells - len(PALETTE)), np.float32) / 255
    return pal[idx]


def pat_orbit(t, w, h, a):
    """Small discs orbiting the centre on rings at different speeds (particles)."""
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    s = min(w, h) / 2
    for ring in range(1, a.layers + 1):
        n = 3 + ring * 2
        rr = s * ring / (a.layers + 0.5)
        for k in range(n):
            ang = 2 * math.pi * (k / n + t * (1 if ring % 2 else -1) * a.cycles * (a.layers + 1 - ring) / n)
            cx, cy = w / 2 + rr * math.cos(ang) * w / h, h / 2 + rr * math.sin(ang)
            rad = s * 0.06 * (1 + 0.5 * (beat_env(t, a.beats) if a.beats else 0))
            d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=255)
    return np.asarray(img, np.float32) / 255


# ---------------------------------------------------------------------------------------------------------------
# Periodic noise: a sum of random plane waves whose temporal frequencies are whole numbers of cycles per loop, so any
# field built from it loops exactly. Domain warping (evaluating it at coordinates displaced by itself) gives the
# organic, "shader" look. `--detail` = number of waves, `--freq` = spatial scale, `--cycles` = temporal speed.
# ---------------------------------------------------------------------------------------------------------------

class Noise:
    def __init__(self, seed, n=24, freq=3.0, speed=1):
        r = np.random.default_rng(seed)
        ang = r.uniform(0, 2 * math.pi, n)
        k = freq * r.uniform(0.5, 1.6, n) * (1.0 / (1 + np.arange(n) / n)) ** 0.5
        self.kx, self.ky = k * np.cos(ang), k * np.sin(ang)
        self.m = r.integers(-speed, speed + 1, n).astype(np.float32)
        self.m[self.m == 0] = speed  # every wave moves
        self.ph = r.uniform(0, 2 * math.pi, n)
        self.amp = 1.0 / np.sqrt(np.arange(1, n + 1)) / np.sqrt((1.0 / np.arange(1, n + 1)).sum())

    def __call__(self, x, y, t):
        out = np.zeros_like(x)
        for kx, ky, m, ph, a in zip(self.kx, self.ky, self.m, self.ph, self.amp, strict=True):
            out += a * np.cos(kx * x + ky * y + 2 * math.pi * m * t + ph)
        return out  # ~N(0, 0.5)


_NOISE: dict = {}


def noise(a, slot=0):
    key = (a.seed, slot, a.detail, a.freq, int(a.cycles))
    if key not in _NOISE:
        _NOISE[key] = Noise(a.seed * 101 + slot, a.detail, a.freq, max(1, int(a.cycles)))
    return _NOISE[key]


def warped(t, w, h, a):
    x, y = grid(w, h)
    wx, wy = noise(a, 1)(x, y, t), noise(a, 2)(x, y, t)
    return noise(a, 0)(x + a.warp * wx, y + a.warp * wy, t)


def colorize(idx, n):
    pal = np.array([PALETTE[i % len(PALETTE)] for i in range(n)], np.float32) / 255
    return pal[idx]


def pat_plasma(t, w, h, a):
    """Demoscene plasma: soft, flowing luminance (domain-warped noise), for preprocessor none / img2img."""
    v = warped(t, w, h, a)
    return np.clip(0.5 + v * a.gain, 0, 1)


def pat_lavaregions(t, w, h, a):
    """--cells flat colour regions from warped noise quantiles: lava-lamp style regions, one style each."""
    v = warped(t, w, h, a)
    qs = np.quantile(v, np.linspace(0, 1, a.cells + 1)[1:-1])
    return colorize(np.digitize(v, qs), a.cells)


def pat_ripregions(t, w, h, a):
    """Concentric colour bands with noise-warped borders, travelling outward (--cells colours)."""
    x, y = grid(w, h)
    r = np.sqrt(x * x + y * y) + 0.25 * a.warp * noise(a, 3)(x, y, t)
    idx = np.floor(r * a.freq * 0.6 - t * a.cycles * a.cells) % a.cells  # whole palette turns: loops
    return colorize(idx.astype(int), a.cells)


def pat_petals(t, w, h, a):
    """Rotating pie of --cells colour petals with wavy, breathing borders (flower / mandala regions)."""
    x, y = grid(w, h)
    th = np.arctan2(y, x) / (2 * math.pi) + t * a.cycles / a.arms  # whole palette turns per loop: loops
    r = np.sqrt(x * x + y * y)
    th = th + 0.08 * np.sin(2 * math.pi * (r * 2 - t * a.cycles))
    idx = np.floor(th * a.cells * a.arms) % a.cells
    return colorize(idx.astype(int), a.cells)


def pat_kaleido(t, w, h, a):
    """--sides-fold kaleidoscope of warped noise (luminance); mirrors make mandala symmetry."""
    x, y = grid(w, h)
    n = max(a.sides, 3)
    th = np.arctan2(y, x) + 2 * math.pi * t / n * a.cycles
    r = np.sqrt(x * x + y * y)
    seg = 2 * math.pi / n
    th = np.abs((th % seg) - seg / 2)
    xx, yy = r * np.cos(th), r * np.sin(th)
    v = noise(a, 0)(xx + a.warp * noise(a, 1)(xx, yy, t), yy, t)
    return np.clip(0.5 + v * a.gain, 0, 1)


def pat_kaleregions(t, w, h, a):
    """Kaleidoscope as --cells flat colour regions (mandala region choreography)."""
    v = pat_kaleido(t, w, h, a)
    qs = np.quantile(v, np.linspace(0, 1, a.cells + 1)[1:-1])
    return colorize(np.digitize(v, qs), a.cells)


def pat_contours(t, w, h, a):
    """Topographic isolines of a warped, moving noise field: thin white lines for Scribble / LineArt / Canny."""
    v = warped(t, w, h, a) * a.levels
    f = np.abs(v - np.round(v))
    return (f < a.width).astype(np.float32)


def pat_interference(t, w, h, a):
    """Two (or --cells) moving point sources' wave interference: moiré rings (luminance)."""
    x, y = grid(w, h)
    v = np.zeros_like(x)
    for i in range(max(2, min(a.cells, 4))):
        ang = 2 * math.pi * (i / max(2, min(a.cells, 4)) + t)
        cx, cy = 0.6 * math.cos(ang) * w / h, 0.5 * math.sin(2 * ang)
        v += np.sin(2 * math.pi * (np.sqrt((x - cx) ** 2 + (y - cy) ** 2) * a.freq * 2 - t * a.cycles * 4))
    return (v > 0).astype(np.float32) if a.hard else np.clip(0.5 + v * 0.25, 0, 1)


def pat_hexpulse(t, w, h, a):
    """Honeycomb cells lighting up in a wave from the centre, one ring per beat (luminance, beat-synced)."""
    x, y = grid(w, h)
    s = 1.0 / a.freq
    q = (2 / 3 * x) / s
    r = (-1 / 3 * x + math.sqrt(3) / 3 * y) / s
    # axial → nearest hex (cube rounding)
    cx, cz = q, r
    cy = -cx - cz
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    rx = np.where((dx > dy) & (dx > dz), -ry - rz, rx)
    rz = np.where(~((dx > dy) & (dx > dz)) & ~(dy > dz), -rx - ry, rz)
    ry = -rx - rz
    ring = (np.abs(rx) + np.abs(ry) + np.abs(rz)) / 2
    L = max(1, int(a.layers))
    while round(a.beats) % L:  # the wave period must divide the loop's beats, or it would not loop
        L -= 1
    ph = (t * a.beats - ring * 0.5) % L  # wave front moves out half a ring per beat
    lit = np.exp(-a.sharp * 0.5 * np.minimum(ph, L - ph))
    edge = np.maximum(np.maximum(dx, dy), dz)  # distance to cell border ~0.5
    return (lit * (edge < 0.42)).astype(np.float32)


def pat_truchet(t, w, h, a):
    """Truchet tiles of quarter-circle arcs whose tiles flip in a travelling wave: maze lines for edge ControlNets."""
    x, y = grid(w, h)
    s = 1.0 / a.freq
    gx, gy = np.floor(x / s), np.floor(y / s)
    fx, fy = x / s - gx, y / s - gy
    rng = np.random.default_rng(a.seed)
    base = rng.random((64, 64)) < 0.5
    flipwave = (np.sin(2 * math.pi * (t * a.cycles - (gx + gy) / 12)) > 0)
    flip = base[(gx.astype(int) % 64), (gy.astype(int) % 64)] ^ flipwave
    fx = np.where(flip, 1 - fx, fx)
    d1 = np.abs(np.sqrt(fx ** 2 + fy ** 2) - 0.5)
    d2 = np.abs(np.sqrt((1 - fx) ** 2 + (1 - fy) ** 2) - 0.5)
    return (np.minimum(d1, d2) < a.width * 3).astype(np.float32)


def pat_flowlines(t, w, h, a):
    """Streaks along a looping curl-ish flow: white hair-like lines drifting (Scribble / LineArt texture)."""
    x, y = grid(w, h)
    n = noise(a, 4)
    eps = 0.01
    fx = (n(x, y + eps, t) - n(x, y - eps, t)) / (2 * eps)
    fy = -(n(x + eps, y, t) - n(x - eps, y, t)) / (2 * eps)
    ang = np.arctan2(fy, fx)
    stripes = np.sin(a.freq * 12 * (x * np.sin(ang) - y * np.cos(ang)) + 2 * math.pi * t * a.cycles)
    return (stripes > 0.85).astype(np.float32)


def pat_eye(t, w, h, a):
    """An iris-like radial burst: radial rays + rings + a pupil that dilates on the beat (luminance)."""
    x, y = grid(w, h)
    r = np.sqrt(x * x + y * y)
    th = np.arctan2(y, x)
    e = beat_env(t, a.beats)
    rays = 0.5 + 0.5 * np.sin(th * a.arms * 8 + 3 * noise(a, 0)(x, y, t))
    iris = (r < 0.9) * (r > 0.2 + 0.12 * e) * rays * (0.6 + 0.4 * np.cos(r * 18))
    return np.clip(iris, 0, 1).astype(np.float32)


def _cube_faces(t, w, h, a):
    """Face index (0 top, 1 left, 2 right, -1 outside) of an isometric cube: a pointy-top hexagon of circumradius
    `--thick` (0 → 0.85) split into three rhombi at its centre; `--warp` > 0 bobs it gently (0 = static)."""
    x, y = grid(w, h)
    s = a.thick or 0.85
    y = -(y + 0.08 * math.sin(2 * math.pi * t) * a.warp)  # math orientation, y up
    inside = (np.abs(x) <= s * math.sqrt(3) / 2) & (np.abs(y) + np.abs(x) / math.sqrt(3) <= s)
    ang = np.degrees(np.arctan2(y, x)) % 360
    idx = np.where((ang >= 30) & (ang < 150), 0, np.where((ang >= 150) & (ang < 270), 1, 2))
    return np.where(inside, idx, -1)


def pat_isocube(t, w, h, a):
    """An isometric cube's three faces as flat colours on black (projection-mapping a real box: one style per face).
    Pair with diffusion_mask = isocubemask so the background stays unlit."""
    idx = _cube_faces(t, w, h, a)
    out = colorize(np.maximum(idx, 0), 3)
    out[idx < 0] = 0
    return out


def pat_isocubemask(t, w, h, a):
    """White silhouette of isocube (its diffusion_mask)."""
    return (_cube_faces(t, w, h, a) >= 0).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# Raymarched SDF scenes (numpy sphere tracing at half resolution, upscaled). Output = depth (near white, far black)
# with --render depth (feed it to the Depth ControlNet with exp {"hint": "raw"}: exact geometry, no estimator), or
# Lambert shading with --render shade (luminance / img2img). Camera paths move exactly one scene period per loop.
# ---------------------------------------------------------------------------------------------------------------

def _sdf_gyroid(p, t, a):
    x, y, z = p
    sc = a.freq
    g = np.abs(np.sin(x * sc) * np.cos(y * sc) + np.sin(y * sc) * np.cos(z * sc) + np.sin(z * sc) * np.cos(x * sc))
    return (g - 0.25) / sc * 0.6


def _sdf_spheres(p, t, a):
    x, y, z = p
    c = 2.0
    q = [np.mod(v + c / 2, c) - c / 2 for v in (x, y, z)]
    r = 0.45 + 0.25 * beat_env(t, a.beats)
    return np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2) - r


def _sdf_torus(p, t, a):
    x, y, z = p
    z = z - 2.6
    th = 2 * math.pi * t * a.cycles
    # rotate about y then x
    x, z = x * math.cos(th) + z * math.sin(th), -x * math.sin(th) + z * math.cos(th)
    y, z = y * math.cos(th / 2 * 2) - z * math.sin(th), y * math.sin(th) + z * math.cos(th)
    ang = np.arctan2(z, x)
    q = np.sqrt(x * x + z * z) - 1.1
    # twisted square cross-section with --arms lobes
    tw = ang * a.arms / 2 + th * 2
    u, v = q * np.cos(tw) - y * np.sin(tw), q * np.sin(tw) + y * np.cos(tw)
    return np.maximum(np.abs(u), np.abs(v)) - 0.28


def _sdf_lattice(p, t, a):
    x, y, z = p
    c = 1.6
    q = [np.abs(np.mod(v + c / 2, c) - c / 2) for v in (x, y, z)]
    bar = 0.12 + 0.08 * beat_env(t, a.beats)
    return np.minimum(np.minimum(np.maximum(q[0], q[1]), np.maximum(q[1], q[2])), np.maximum(q[2], q[0])) - bar


SDF = {"gyroid": (_sdf_gyroid, lambda t: (0.0, 0.0, 2 * math.pi / 3.0 * t * 1.0)),  # set per scene below
       "spheres": (_sdf_spheres, lambda t: (1.0, 1.0, 2.0 * t)),
       "torus": (_sdf_torus, lambda t: (0.0, 0.0, 0.0)),
       "lattice": (_sdf_lattice, lambda t: (0.8, 0.8, 1.6 * t))}


def _march(t, w, h, a, scene):
    f, cam = SDF[scene]
    if scene == "gyroid":
        cam = lambda t: (math.pi / 2 / a.freq, 0.0, 2 * math.pi / a.freq * t * a.cycles)  # noqa: E731 (in a channel)
    ww, hh = w // 2, h // 2
    ys, xs = np.mgrid[0:hh, 0:ww].astype(np.float32)
    s = min(ww, hh) / 2
    dx, dy = (xs - ww / 2) / s, -(ys - hh / 2) / s
    roll = 2 * math.pi * t * a.roll
    dx, dy = dx * math.cos(roll) - dy * math.sin(roll), dx * math.sin(roll) + dy * math.cos(roll)
    dz = np.full_like(dx, 1.4)
    n = np.sqrt(dx * dx + dy * dy + dz * dz)
    d = [dx / n, dy / n, dz / n]
    o = cam(t)
    dist = np.zeros_like(dx)
    hit = np.zeros(dx.shape, bool)
    far = a.far
    for _ in range(a.steps):
        p = [o[i] + d[i] * dist for i in range(3)]
        sd = f(p, t, a)
        hit |= sd < 0.002
        dist = np.where(hit, dist, dist + sd * 0.9)
        if (hit | (dist > far)).all():
            break
    dist = np.minimum(dist, far)
    if a.render == "shade":
        p = [o[i] + d[i] * dist for i in range(3)]
        e = 0.01
        g = [f([p[j] + (e if j == i else 0) for j in range(3)], t, a) - f([p[j] - (e if j == i else 0)
             for j in range(3)], t, a) for i in range(3)]
        gn = np.sqrt(sum(x * x for x in g)) + 1e-6
        lam = np.clip(-(g[0] * d[0] + g[1] * d[1] + g[2] * d[2]) / gn, 0, 1)
        v = lam * np.clip(1 - dist / far, 0, 1) * hit
    else:
        v = np.clip(1 - dist / far, 0, 1) ** 1.2 * hit
    im = Image.fromarray((v * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    return np.asarray(im, np.float32) / 255


def pat_gyroid(t, w, h, a):
    """Raymarched flight through a gyroid's endless organic tunnels, one period per --cycles."""
    return _march(t, w, h, a, "gyroid")


def pat_spheres(t, w, h, a):
    """Raymarched endless grid of spheres flying past, spheres swelling on every beat."""
    return _march(t, w, h, a, "spheres")


def pat_torus(t, w, h, a):
    """Raymarched twisted torus (--arms twist), tumbling --cycles times per loop."""
    return _march(t, w, h, a, "torus")


def pat_lattice(t, w, h, a):
    """Raymarched flight through an endless cubic lattice of bars, bars thickening on every beat."""
    return _march(t, w, h, a, "lattice")


def pat_cellwalls(t, w, h, a):
    """Thin walls between --cells drifting Voronoi cells (cell tissue, cracked mud, honeycomb, giraffe): edge drive."""
    x, y = grid(w, h)
    rng = np.random.default_rng(a.seed)
    asp = w / h
    d1 = np.full(x.shape, 1e9, np.float32)
    d2 = np.full(x.shape, 1e9, np.float32)
    for _ in range(a.cells):
        px, py = rng.uniform(0, 2 * math.pi, 2)
        cx0, cy0 = rng.uniform(-1.1 * asp, 1.1 * asp), rng.uniform(-1.1, 1.1)
        rr = rng.uniform(0.05, 0.18)
        ph = 2 * math.pi * t * a.cycles
        cx, cy = cx0 + rr * math.sin(ph + px), cy0 + rr * math.cos(ph + py)
        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        d2 = np.where(d < d1, d1, np.minimum(d2, d))
        d1 = np.minimum(d1, d)
    return ((d2 - d1) < a.width).astype(np.float32)


def pat_grain(t, w, h, a):
    """Wood-grain / feather-barb lines: contours of a stretched, slowly sliding warped field (anisotropic contours)."""
    x, y = grid(w, h)
    xs = x * 0.35
    v = (y * a.freq + 0.6 * noise(a, 0)(xs, y * 0.5, t) + a.warp * 0.4 * noise(a, 1)(xs * 2, y, t)) * a.levels / 3
    f = np.abs(v - np.round(v))
    return (f < a.width).astype(np.float32)


PATTERNS = {k[4:]: v for k, v in globals().items() if k.startswith("pat_")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern", nargs="?")
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--size", default="768x432")
    ap.add_argument("--bpm", type=float, default=120.0, help="sets --beats = beats in the loop")
    ap.add_argument("--beats", type=float, default=None, help="beats per loop (default from bpm × seconds)")
    ap.add_argument("--cycles", type=float, default=1.0, help="how many times the motion repeats per loop")
    ap.add_argument("--freq", type=float, default=3.0, help="spatial frequency (rings, stripes, spiral, tunnel)")
    ap.add_argument("--duty", type=float, default=0.5)
    ap.add_argument("--sides", type=int, default=0)
    ap.add_argument("--arms", type=int, default=3)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--thick", type=float, default=0.0)
    ap.add_argument("--cells", type=int, default=5)
    ap.add_argument("--line", type=int, default=18)
    ap.add_argument("--sharp", type=float, default=6.0)
    ap.add_argument("--text", default="WZRD")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--blur", type=float, default=0.0, help="Gaussian blur radius in px (soft luminance)")
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--detail", type=int, default=24, help="noise patterns: number of plane waves")
    ap.add_argument("--warp", type=float, default=0.6, help="noise patterns: domain-warp strength")
    ap.add_argument("--gain", type=float, default=1.0, help="plasma / kaleido: contrast")
    ap.add_argument("--levels", type=float, default=5.0, help="contours: isolines per unit of the field")
    ap.add_argument("--width", type=float, default=0.06, help="contours / truchet: line width")
    ap.add_argument("--hard", action="store_true", help="interference: binary instead of soft")
    ap.add_argument("--render", default="depth", choices=["depth", "shade"], help="SDF scenes: output")
    ap.add_argument("--steps", type=int, default=64, help="SDF scenes: march steps")
    ap.add_argument("--far", type=float, default=8.0, help="SDF scenes: far plane (depth fades to black there)")
    ap.add_argument("--roll", type=float, default=0.0, help="SDF scenes: camera roll turns per loop (integer loops)")
    a = ap.parse_args()
    if a.list or not a.pattern:
        for k, f in PATTERNS.items():
            print(f"{k:13} {(f.__doc__ or '').strip().splitlines()[0] if f.__doc__ else ''}")
        return
    w, h = (int(v) for v in a.size.split("x"))
    n = int(round(a.seconds * FPS))
    if a.beats is None:
        a.beats = a.bpm / 60 * a.seconds
    a.out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", str(FPS), "-i", "-", "-c:v", "h264_nvenc", "-rc", "constqp", "-qp", "10",
                            "-pix_fmt", "yuv420p", str(a.out)], stdin=subprocess.PIPE)
    for f in range(n):
        v = PATTERNS[a.pattern](f / n, w, h, a)
        if v.ndim == 2:
            v = np.repeat(v[..., None], 3, -1)
        if a.invert:
            v = 1 - v
        im = Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8))
        if a.blur:
            im = im.filter(ImageFilter.GaussianBlur(a.blur))
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"{a.out}: {a.pattern} {w}x{h} {n} frames @ {FPS} fps, {a.beats:g} beats/loop")


if __name__ == "__main__":
    main()

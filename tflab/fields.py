"""Style fields (lab; docs/TODO/style-fields.md): which style images condition each region, and how that changes over
the loop.

A region (one k-means cluster of step 4) follows a *path* through the style images: "1>2" = style 1 → 2 → 1 over the
loop, so the path comes back to where it started and the loop seam stays clean. `envelopes` turns a path into
per-frame style weights (cosine crossfades, summing to 1 at every frame); `blend_embeds` turns those weights into one
IP-Adapter embedding per frame (the "embedding" way to blend; the "attention" way multiplies the weights into the
style masks instead, `native/render.py`). Pure torch on the CPU, no GPU or model needed.
"""

from __future__ import annotations

import math

import torch

PATH_BLENDS = ("attention", "lerp", "slerp", "clip")  # clip: native/render.py path_slots


def parse_style_paths(spec: str, n_styles: int) -> list[list[int]]:
    """exp `style_paths` → one list of 0-based style indices per region. "crossfade" = one region (the whole frame)
    cycling through every style in order; otherwise commas separate regions and ">" chains the styles a region
    cycles through, 1-based: "1>2, 3" = region 1 cycles style 1 → 2 → 1, region 2 holds style 3."""
    if spec.strip() == "crossfade":
        return [list(range(n_styles))]
    paths = []
    for part in spec.split(","):
        try:
            path = [int(s) - 1 for s in part.split(">")]
        except ValueError:
            raise ValueError(f"style_paths {spec!r}: regions are '>'-chained style numbers, e.g. '1>2, 3'") from None
        if not path or any(not 0 <= i < n_styles for i in path):
            raise ValueError(f"style_paths {spec!r}: style numbers must be 1–{n_styles}")
        paths.append(path)
    return paths


def envelopes(path: list[int], n_frames: int, n_styles: int, hold: float = 0.0) -> torch.Tensor:
    """(n_frames, n_styles) style weights of one region over the loop, each row summing to 1. The loop splits into
    one segment per path entry; segment j fades path[j] → path[j + 1] (wrapping) with a cosine, after holding path[j]
    at 100 % for the first `hold` share of the segment. Frame n_frames would be frame 0 again: the loop closes."""
    w = torch.zeros(n_frames, n_styles, dtype=torch.float64)
    m = len(path)
    if m == 1:
        w[:, path[0]] = 1.0
        return w.float()
    for f in range(n_frames):
        p = f * m / n_frames
        j = int(p)
        t = p - j
        t = 0.0 if hold >= 1 else min(max((t - hold) / (1 - hold), 0.0), 1.0)
        a = 0.5 - 0.5 * math.cos(math.pi * t)
        w[f, path[j % m]] += 1 - a
        w[f, path[(j + 1) % m]] += a
    return w.float()


def slerp(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Per-token spherical interpolation of a → b (…, tokens, dim) at t (broadcastable): the direction moves along
    the great circle, the length linearly, so a 50/50 mix keeps the tokens' norm (a lerp of two far-apart tokens
    shrinks it, i.e. a weaker style)."""
    na, nb = a.norm(dim=-1, keepdim=True), b.norm(dim=-1, keepdim=True)
    ua, ub = a / na.clamp_min(1e-8), b / nb.clamp_min(1e-8)
    omega = (ua * ub).sum(-1, keepdim=True).clamp(-1, 1).acos()
    so = omega.sin()
    straight = so < 1e-4  # (anti)parallel: the circle is undefined, fall back to a lerp of the directions
    sa = torch.where(straight, 1 - t, ((1 - t) * omega).sin() / so.clamp_min(1e-8))
    sb = torch.where(straight, t * torch.ones_like(so), (t * omega).sin() / so.clamp_min(1e-8))
    d = sa * ua + sb * ub
    return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8) * ((1 - t) * na + t * nb)


def blend_embeds(embeds: torch.Tensor, weights: torch.Tensor, how: str) -> torch.Tensor:
    """One embedding per frame: embeds (n_styles, tokens, dim), weights (frames, n_styles) → (frames, tokens, dim)
    in embeds' dtype. "lerp" = the weighted sum; "slerp" = `slerp` between the (at most two) styles a frame mixes."""
    e = embeds.float()
    w = weights.to(e.device, torch.float32)
    if how == "lerp":
        out = torch.einsum("fs,std->ftd", w, e)
    elif how == "slerp":
        out = torch.empty(w.shape[0], *e.shape[1:], device=e.device)
        for f in range(w.shape[0]):
            used = torch.nonzero(w[f] > 0).flatten().tolist()
            if len(used) == 1:
                out[f] = e[used[0]]
            elif len(used) == 2:
                i, j = used
                out[f] = slerp(e[i], e[j], w[f, j] / (w[f, i] + w[f, j]))
            else:
                raise ValueError(f"slerp mixes two styles per frame; frame {f} has {len(used)}")
    else:
        raise ValueError(f"embedding blend must be lerp | slerp, not {how!r}")
    return out.to(embeds.dtype)


# ---------------------------------------------------------------------------------------------------------------------
# Procedural style fields (docs/TODO/style-fields.md phase 4, lab exp `style_field`): the per-region style weights
# generated directly as looping fields, instead of k-means clustering a grey-band animation (step 4). Both return
# kmeans_masks' 9-tuple: hard per-pixel labels from the fields, blurred with σ = style_softness × short side
# (the k-means path's own border rule) and renormalised, so `style_softness` keeps its meaning.

FIELD_KINDS = ("flow_noise", "edge_grow")


def _waves(g: torch.Generator, n: int, k_lo: float, k_hi: float, harmonics: tuple[int, ...]):
    """n random travelling waves: wave vectors (cycles per short side) with |k| in [k_lo, k_hi], a loop harmonic
    each (how many wavelengths it travels per loop; an integer, so the field closes on the loop) and a phase."""
    ang = torch.rand(n, generator=g, dtype=torch.float64) * 2 * math.pi
    mag = k_lo + torch.rand(n, generator=g, dtype=torch.float64) * (k_hi - k_lo)
    harm = torch.tensor(harmonics, dtype=torch.float64)[torch.randint(len(harmonics), (n,), generator=g)]
    phase = torch.rand(n, generator=g, dtype=torch.float64) * 2 * math.pi
    return mag * ang.cos(), mag * ang.sin(), harm, phase


def _wave_sum(u, v, theta: float, waves) -> torch.Tensor:
    kx, ky, harm, phase = (t.to(u.device, u.dtype) for t in waves)
    arg = 2 * math.pi * (kx.view(-1, 1, 1) * u + ky.view(-1, 1, 1) * v) + (harm * theta + phase).view(-1, 1, 1)
    return arg.cos().sum(0) / math.sqrt(len(kx))


def _labels_to_masks(labels: torch.Tensor, k: int, softness: float):
    """(frames, H, W) int labels → kmeans_masks' 9-tuple (masks 1–8 + the combined preview), on the CPU."""
    import torch.nn.functional as F

    from tflab.leaf import _separable_blur

    f, h, w = labels.shape
    masks = F.one_hot(labels, k).permute(0, 3, 1, 2).float()
    masks = _separable_blur(masks, softness * min(h, w))
    masks = masks / masks.sum(dim=1, keepdim=True).clamp_min(1e-8)
    combined = torch.einsum("bkhw,k->bhw", masks, torch.arange(k, device=masks.device) / max(k - 1, 1))
    if k < 8:
        masks = F.pad(masks, (0, 0, 0, 0, 0, 8 - k))
    return tuple(masks[:, i].cpu() for i in range(8)) + (combined.cpu(),)


def _plane(w: int, h: int):
    """Pixel coordinates in short sides (u right, v down), float32 on the GPU when there is one."""
    from tflab.leaf import _device

    s = min(w, h)
    dev = _device()
    return torch.meshgrid(torch.arange(h, device=dev) / s, torch.arange(w, device=dev) / s, indexing="ij")


def flow_noise(n_frames: int, k: int, w: int, h: int, softness: float, seed: int):
    """k regions as drifting organic blobs: region i owns the pixels where its noise field is the largest. Each field
    is a sum of low-frequency travelling waves over a domain-warped plane, every wave travelling a whole number of
    wavelengths per loop, so the last frame flows into the first."""
    g = torch.Generator().manual_seed(seed)
    v, u = _plane(w, h)
    warp = [_waves(g, 4, 0.4, 1.0, (-1, 1)) for _ in range(2)]
    fields = [_waves(g, 6, 1.2, 2.6, (-1, 1)) for _ in range(k)]
    labels = torch.empty(n_frames, h, w, dtype=torch.long, device=u.device)
    for f in range(n_frames):
        theta = 2 * math.pi * f / n_frames
        uu, vv = u + 0.12 * _wave_sum(u, v, theta, warp[0]), v + 0.12 * _wave_sum(u, v, theta, warp[1])
        labels[f] = torch.stack([_wave_sum(uu, vv, theta, fw) for fw in fields]).argmax(0)
    return _labels_to_masks(labels, k, softness)


def edge_grow(n_frames: int, k: int, w: int, h: int, softness: float, seed: int, edge_mask=None,
              band_width: float = 0.06):
    """k regions as bands that follow a surface's outline and grow inward from it over the loop: the field is the
    distance to the diffusion mask's edge (`edge_mask` (frames or 1, H, W), white = the surface; inside and outside
    alike), or to the frame border without one, wobbled by a little looping noise. `band_width` is in short sides
    (0.06: every style appears within ≈ 0.3 short side of an edge). The bands shift by k band widths per loop, so
    the loop closes."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    g = torch.Generator().manual_seed(seed)
    v, u = _plane(w, h)
    if edge_mask is not None and bool(((edge_mask > 0.5).any() & (edge_mask <= 0.5).any())):
        inside = (edge_mask > 0.5).cpu().numpy()
        dist = torch.from_numpy(np.stack([distance_transform_edt(m) + distance_transform_edt(~m) for m in inside]))
        dist = dist.to(u.device, u.dtype) / min(w, h)
    else:  # no surface edge: grow in from the frame border
        dist = torch.minimum(torch.minimum(u, u.max() - u), torch.minimum(v, v.max() - v)).unsqueeze(0)
    wobble = _waves(g, 6, 1.0, 2.5, (-1, 1))
    labels = torch.empty(n_frames, h, w, dtype=torch.long, device=u.device)
    for f in range(n_frames):
        theta = 2 * math.pi * f / n_frames
        d = dist[f % dist.shape[0]] / band_width + 0.4 * _wave_sum(u, v, theta, wobble)
        labels[f] = torch.floor(d - k * f / n_frames).long() % k
    return _labels_to_masks(labels, k, softness)


def procedural_masks(kind: str, n_frames: int, k: int, w: int, h: int, softness: float, seed: int, edge_mask=None):
    """exp `style_field` → kmeans_masks' 9-tuple. `softness` = style_softness (σ / short side)."""
    if kind == "flow_noise":
        return flow_noise(n_frames, k, w, h, softness, seed)
    if kind == "edge_grow":
        return edge_grow(n_frames, k, w, h, softness, seed, edge_mask)
    raise ValueError(f"style_field must be one of {FIELD_KINDS}, not {kind!r}")

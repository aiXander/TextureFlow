"""The SD1.5 VAE as ComfyUI runs it (comfy/ldm/modules/diffusionmodules/model.py Encoder / Decoder +
ldm/models/autoencoder.py AutoencodingEngineLegacy), 2-D only, in plain torch with the checkpoint's own
`first_stage_model.*` parameter names (loads with strict=True, no key conversion).

Why not diffusers' AutoencoderKL: in bf16 its encode lands 4× further from fp32 than ComfyUI's (Linear q/k/v
instead of 1×1 convs, SDPA instead of ComfyUI's xformers VAE attention), and the img2img start latent is part
of the look. Here every op is ComfyUI's: GroupNorm(32, eps 1e-6), SiLU, the asymmetric (0, 1, 0, 1) pad before
each stride-2 conv, nearest ×2 upsampling, single-head attention through xformers (ComfyUI's
`xformers_attention`, with its slice-attention fallback), quant_conv → the Gaussian's mean.

`VAE.encode(pixels)` / `decode(latents)` are ComfyUI's VAE.encode / decode: (b, H, W, 3) in [0, 1] ↔ (b, 4, h, w)
unscaled latents, run in `vae_dtype` on the GPU, returned fp32 on the CPU (ComfyUI's output_device), in chunks of
`batch` frames. A different chunk size can change a frame's last bits (cuDNN picks per batch shape), so the default
(`batch=None`) sizes chunks by free VRAM with ComfyUI's own rule (`_auto_batch`); a fixed `batch` is for tests.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

PREFIX = "first_stage_model."
CH, CH_MULT, N_RES, Z = 128, (1, 2, 4, 4), 2, 4


def _norm(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=32, num_channels=c, eps=1e-6, affine=True)


def _slice_attention(q, k, v):
    """comfy slice_attention with one slice (q: (b, hw, c), k / v: (b, c, hw))."""
    scale = int(q.shape[-1]) ** (-0.5)
    s = torch.bmm(q, k) * scale
    s = F.softmax(s, dim=2).permute(0, 2, 1)
    return torch.bmm(v, s)


def _xformers_attention(q, k, v):
    import xformers.ops

    shape = q.shape
    b, c = shape[0], shape[1]
    q, k, v = (t.view(b, c, -1).transpose(1, 2).contiguous() for t in (q, k, v))
    try:
        out = xformers.ops.memory_efficient_attention(q, k, v, attn_bias=None)
        return out.transpose(1, 2).reshape(shape)
    except NotImplementedError:
        return _slice_attention(q.view(b, -1, c), k.view(b, -1, c).transpose(1, 2),
                                v.view(b, -1, c).transpose(1, 2)).reshape(shape)


class _AttnBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.norm = _norm(c)
        self.q, self.k, self.v, self.proj_out = (nn.Conv2d(c, c, 1) for _ in range(4))

    def forward(self, x):
        h = self.norm(x)
        return x + self.proj_out(_xformers_attention(self.q(h), self.k(h), self.v(h)))


class _ResnetBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm1 = _norm(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = _norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.nin_shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return (x if self.nin_shortcut is None else self.nin_shortcut(x)) + h


class _Downsample(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1), mode="constant", value=0))


class _Upsample(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=(2.0, 2.0), mode="nearest"))


def _mid(c: int) -> nn.Module:
    m = nn.Module()
    m.block_1, m.attn_1, m.block_2 = _ResnetBlock(c, c), _AttnBlock(c), _ResnetBlock(c, c)
    return m


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(3, CH, 3, padding=1)
        self.down = nn.ModuleList()
        cin = CH
        for i, mult in enumerate(CH_MULT):
            level = nn.Module()
            level.block = nn.ModuleList()
            for _ in range(N_RES):
                level.block.append(_ResnetBlock(cin, CH * mult))
                cin = CH * mult
            if i != len(CH_MULT) - 1:
                level.downsample = _Downsample(cin)
            self.down.append(level)
        self.mid = _mid(cin)
        self.norm_out = _norm(cin)
        self.conv_out = nn.Conv2d(cin, 2 * Z, 3, padding=1)

    def forward(self, x):
        h = self.conv_in(x)
        for i, level in enumerate(self.down):
            for block in level.block:
                h = block(h)
            if i != len(self.down) - 1:
                h = level.downsample(h)
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        return self.conv_out(F.silu(self.norm_out(h)))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        cin = CH * CH_MULT[-1]
        self.conv_in = nn.Conv2d(Z, cin, 3, padding=1)
        self.mid = _mid(cin)
        up = []
        for i in reversed(range(len(CH_MULT))):
            level = nn.Module()
            level.block = nn.ModuleList()
            for _ in range(N_RES + 1):
                level.block.append(_ResnetBlock(cin, CH * CH_MULT[i]))
                cin = CH * CH_MULT[i]
            if i != 0:
                level.upsample = _Upsample(cin)
            up.insert(0, level)
        self.up = nn.ModuleList(up)
        self.norm_out = _norm(cin)
        self.conv_out = nn.Conv2d(cin, 3, 3, padding=1)

    def forward(self, z):
        h = self.conv_in(z)
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        for i in reversed(range(len(self.up))):
            for block in self.up[i].block:
                h = block(h)
            if i != 0:
                h = self.up[i].upsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class AutoencoderKL(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.quant_conv = nn.Conv2d(2 * Z, 2 * Z, 1)
        self.post_quant_conv = nn.Conv2d(Z, Z, 1)

    def encode(self, x):
        return torch.chunk(self.quant_conv(self.encoder(x)), 2, dim=1)[0]  # DiagonalGaussian mode = mean

    def decode(self, z):
        return self.decoder(self.post_quant_conv(z))


class VAE:
    """ComfyUI's VAE object for SD1.5: pixels in [0, 1] (b, H, W, 3) ↔ unscaled latents (b, 4, H/8, W/8)."""

    def __init__(self, sd: dict, dtype: torch.dtype, device="cuda", batch: int | None = None):
        with torch.device(device):
            model = AutoencoderKL()
        vae_sd = {k[len(PREFIX):]: v for k, v in sd.items() if k.startswith(PREFIX)}
        vae_sd = {k: v for k, v in vae_sd.items() if not k.startswith(("loss.", "model_ema."))}
        model.load_state_dict(vae_sd, strict=True)
        self.model = model.to(device, dtype).eval().requires_grad_(False)
        self.dtype, self.device, self.batch = dtype, device, batch

    def _auto_batch(self, bytes_per_frame: float) -> int:
        """comfy VAE.encode / decode: int(free VRAM / estimated bytes per frame), free = what the driver has left
        plus what torch has reserved but not in use (model_management.get_free_memory)."""
        if self.batch:
            return self.batch
        if not torch.cuda.is_available():
            return 1
        free = torch.cuda.mem_get_info()[0]
        free += torch.cuda.memory_reserved() - torch.cuda.memory_stats()["active_bytes.all.current"]
        return max(1, int(free / max(1, bytes_per_frame)))

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        h, w = (pixels.shape[1] // 8) * 8, (pixels.shape[2] // 8) * 8  # vae_encode_crop_pixels
        if (h, w) != tuple(pixels.shape[1:3]):
            pixels = pixels[:, (pixels.shape[1] % 8) // 2:][:, :h, (pixels.shape[2] % 8) // 2:][:, :, :w]
        pixels = pixels[..., :3].movedim(-1, 1)
        out = []
        size = self.dtype.itemsize if hasattr(self.dtype, "itemsize") else 2
        batch = self._auto_batch(1767 * pixels.shape[2] * pixels.shape[3] * size)
        for i in range(0, pixels.shape[0], batch):
            px = (pixels[i:i + batch] * 2.0 - 1.0).to(self.dtype).to(self.device)
            out.append(self.model.encode(px).cpu().float())
        return torch.cat(out)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        out = []
        size = self.dtype.itemsize if hasattr(self.dtype, "itemsize") else 2
        batch = self._auto_batch(2178 * latents.shape[2] * latents.shape[3] * 64 * size)
        for i in range(0, latents.shape[0], batch):
            z = latents[i:i + batch].to(self.dtype).to(self.device)
            out.append(torch.clamp((self.model.decode(z).cpu().float() + 1.0) / 2.0, min=0.0, max=1.0))
        return torch.cat(out).movedim(1, -1)

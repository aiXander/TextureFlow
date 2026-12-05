"""IP-Adapter "PLUS (high strength)" for SD1.5 without ComfyUI: the style images → per-slot (cond, uncond) image
embeds and the per-layer to_k_ip / to_v_ip projections that `attention.UNetAttnProcessor` applies.

- `CLIPVisionH`: comfy/clip_model.py's CLIPVision + visual projection for CLIP-ViT-H/14, HF weight names. ComfyUI
  stores its weights in fp16 (text_encoder_dtype; the pre/post layer norms and the projection stay fp32) but runs it
  with manual-cast ops on fp32 pixel values, i.e. fp16-rounded weights, fp32 compute, SDPA attention — reproduced
  here as is (bit-identical, native/slices.py).
- `clip_preprocess`: comfy clip_model.clip_preprocess (bicubic antialiased resize of the short side to 224,
  centre crop, 8-bit rounding, CLIP mean / std).
- `Resampler`: IPAdapter_plus image_proj_models.Resampler (depth 4, 12 heads, 16 queries), in fp16 like the
  node's `IPAdapter(...).to(device, dtype=unet_dtype)`.
- `IPAdapterPlus.embeds(image)`: ipadapter_execute's embedding path for one style slot: penultimate hidden states
  of the image and of a black 224² image (the "uncond"), each through the Resampler.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from tflab.native.attention import attention_pytorch

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def clip_preprocess(image, size: int = 224, mean=CLIP_MEAN, std=CLIP_STD):
    """(b, H, W, 3) in [0, 1] → (b, 3, size, size) normalised, in the input's dtype (comfy clip_preprocess, crop)."""
    image = image[:, :, :, :3] if image.shape[3] > 3 else image
    mean = torch.tensor(mean, device=image.device, dtype=image.dtype)
    std = torch.tensor(std, device=image.device, dtype=image.dtype)
    image = image.movedim(-1, 1)
    if not (image.shape[2] == size and image.shape[3] == size):
        scale = size / min(image.shape[2], image.shape[3])
        image = F.interpolate(image, size=(round(scale * image.shape[2]), round(scale * image.shape[3])),
                              mode="bicubic", antialias=True)
        h, w = (image.shape[2] - size) // 2, (image.shape[3] - size) // 2
        image = image[:, :, h:h + size, w:w + size]
    image = torch.clip((255. * image), 0, 255).round() / 255.0
    return (image - mean.view([3, 1, 1])) / std.view([3, 1, 1])


# ---------------------------------------------------------------------------
# CLIP-ViT-H/14 vision tower (comfy/clip_model.py)
# ---------------------------------------------------------------------------

class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        return self.out_proj(attention_pytorch(self.q_proj(x), self.k_proj(x), self.v_proj(x), self.heads))


class _MLP(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, inner)
        self.fc2 = nn.Linear(inner, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class _Layer(nn.Module):
    def __init__(self, dim: int, heads: int, inner: int):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(dim)
        self.self_attn = _Attention(dim, heads)
        self.layer_norm2 = nn.LayerNorm(dim)
        self.mlp = _MLP(dim, inner)

    def forward(self, x):
        x += self.self_attn(self.layer_norm1(x))
        x += self.mlp(self.layer_norm2(x))
        return x


class _Embeddings(nn.Module):
    def __init__(self, dim: int, patch: int = 14, image: int = 224):
        super().__init__()
        self.class_embedding = nn.Parameter(torch.empty(dim))
        self.patch_embedding = nn.Conv2d(3, dim, kernel_size=patch, stride=patch, bias=False)
        self.position_embedding = nn.Embedding((image // patch) ** 2 + 1, dim)

    def forward(self, pixel_values):
        embeds = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        embeds = torch.cat([self.class_embedding.to(embeds.dtype).expand(pixel_values.shape[0], 1, -1), embeds], dim=1)
        return embeds + self.position_embedding.weight.to(embeds.dtype)


class _VisionModel(nn.Module):
    def __init__(self, dim=1280, heads=16, inner=5120, layers=32):
        super().__init__()
        self.embeddings = _Embeddings(dim)
        self.pre_layrnorm = nn.LayerNorm(dim)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([_Layer(dim, heads, inner) for _ in range(layers)])
        self.post_layernorm = nn.LayerNorm(dim)


class CLIPVisionH(nn.Module):
    """forward(pixel_values fp32) → penultimate hidden states (b, 257, 1280) fp32 (comfy intermediate_output=-2)."""

    KEEP_FP32 = {"vision_model.pre_layrnorm.weight", "vision_model.pre_layrnorm.bias",
                 "vision_model.post_layernorm.weight", "vision_model.post_layernorm.bias", "visual_projection.weight"}

    def __init__(self):
        super().__init__()
        self.vision_model = _VisionModel()
        self.visual_projection = nn.Linear(1280, 1024, bias=False)

    @classmethod
    def load(cls, path: str, device="cuda") -> CLIPVisionH:
        from safetensors.torch import load_file

        sd = {k: v for k, v in load_file(path).items() if not k.endswith("position_ids")}
        # ComfyUI stores the tower in fp16 except these (kept fp32) and casts to the fp32 input per op:
        # fp16-rounded weights, fp32 compute
        sd = {k: v if k in cls.KEEP_FP32 else v.half() for k, v in sd.items()}
        with torch.device(device):
            model = cls()
        model.load_state_dict(sd, strict=True)
        return model.float().to(device).eval().requires_grad_(False)

    def forward(self, pixel_values):
        vm = self.vision_model
        x = vm.pre_layrnorm(vm.embeddings(pixel_values))
        layers = vm.encoder.layers
        penultimate = None
        for i, layer in enumerate(layers):
            x = layer(x)
            if i == len(layers) - 2:
                penultimate = x.clone()
        return penultimate


# ---------------------------------------------------------------------------
# Resampler (IPAdapter_plus image_proj_models.py)
# ---------------------------------------------------------------------------

def _reshape_heads(x, heads):
    bs, length, _ = x.shape
    return x.view(bs, length, heads, -1).transpose(1, 2).reshape(bs, heads, length, -1)


class _PerceiverAttention(nn.Module):
    def __init__(self, dim: int, dim_head: int, heads: int):
        super().__init__()
        self.dim_head, self.heads = dim_head, heads
        inner = dim_head * heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x, latents):
        x = self.norm1(x)
        latents = self.norm2(latents)
        b, length, _ = latents.shape
        q = self.to_q(latents)
        k, v = self.to_kv(torch.cat((x, latents), dim=-2)).chunk(2, dim=-1)
        q, k, v = (_reshape_heads(t, self.heads) for t in (q, k, v))
        scale = 1 / math.sqrt(math.sqrt(self.dim_head))
        weight = (q * scale) @ (k * scale).transpose(-2, -1)
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        out = (weight @ v).permute(0, 2, 1, 3).reshape(b, length, -1)
        return self.to_out(out)


class Resampler(nn.Module):
    def __init__(self, dim=768, depth=4, dim_head=64, heads=12, num_queries=16, embedding_dim=1280, output_dim=768,
                 ff_mult=4):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_queries, dim) / dim ** 0.5)
        self.proj_in = nn.Linear(embedding_dim, dim)
        self.proj_out = nn.Linear(dim, output_dim)
        self.norm_out = nn.LayerNorm(output_dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([_PerceiverAttention(dim, dim_head, heads),
                           nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * ff_mult, bias=False), nn.GELU(),
                                         nn.Linear(dim * ff_mult, dim, bias=False))])
            for _ in range(depth)])

    def forward(self, x):
        latents = self.latents.repeat(x.size(0), 1, 1)
        x = self.proj_in(x)
        for attn, ff in self.layers:
            latents = attn(x, latents) + latents
            latents = ff(latents) + latents
        return self.norm_out(self.proj_out(latents))


class IPAdapterPlus:
    """ip-adapter-plus_sd15: Resampler + 16 to_k_ip / to_v_ip pairs (`to_kvs`, keys "<n>_to_k_ip"), in `dtype`."""

    def __init__(self, path: str, clip_vision: CLIPVisionH, dtype=torch.float16, device="cuda"):
        from safetensors.torch import load_file

        sd = load_file(path)
        image_proj = {k[len("image_proj."):]: v for k, v in sd.items() if k.startswith("image_proj.")}
        ip = {k[len("ip_adapter."):]: v for k, v in sd.items() if k.startswith("ip_adapter.")}
        with torch.device(device):
            self.resampler = Resampler()
        self.resampler.load_state_dict(image_proj, strict=True)
        self.resampler = self.resampler.to(device, dtype).eval().requires_grad_(False)
        self.to_kvs = {}
        for key, value in ip.items():
            lin = nn.Linear(value.shape[1], value.shape[0], bias=False)
            lin.weight.data = value
            self.to_kvs[key.replace(".weight", "").replace(".", "_")] = lin.to(device, dtype).requires_grad_(False)
        self.clip_vision = clip_vision
        self.dtype, self.device = dtype, device
        self._uncond = None

    @torch.no_grad()
    def hidden(self, image: torch.Tensor) -> torch.Tensor:
        """One style image (1, H, W, 3) → CLIP's penultimate hidden states (1, 257, 1280) in `dtype`, before the
        Resampler (lab: style paths blended in CLIP space, `render.path_slots`)."""
        px = clip_preprocess(image.to(self.device), size=224).float()
        return self.clip_vision(px).to(self.device, self.dtype)

    @torch.no_grad()
    def project(self, hidden: torch.Tensor, chunk: int = 16) -> torch.Tensor:
        """(n, 257, 1280) hidden states → (n, 16, 768) IP tokens, through the Resampler in chunks."""
        return torch.cat([self.resampler(hidden[i:i + chunk]).to(self.dtype) for i in range(0, len(hidden), chunk)])

    @torch.no_grad()
    def embeds(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One style image (1, H, W, 3) → (cond, uncond), each (1, 16, 768) in `dtype`."""
        cond = self.hidden(image)
        if self._uncond is None:
            zeros = clip_preprocess(torch.zeros([1, 224, 224, 3]).to(self.device), size=224).float()
            self._uncond = self.clip_vision(zeros).to(self.device, self.dtype)
        return self.resampler(cond).to(self.dtype), self.resampler(self._uncond).to(self.dtype)

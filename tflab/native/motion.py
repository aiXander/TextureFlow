"""AnimateDiff-Evolved's motion module (motion_module_ad.py, AnimateLCM = "v2" layout) in plain torch, and its
injection into the diffusers UNet.

Ported op for op from ADE's `VanillaTemporalModule` → `TemporalTransformer3DModel` → `TemporalTransformerBlock`
→ `VersatileAttention` (= utils_motion.CrossAttentionMM), with the checkpoint's own parameter names, so the
AnimateLCM .ckpt loads with `load_state_dict(strict=True)`. The behaviours that are part of the look:

- GroupNorm per frame (the (b·f, c, h, w) tensor; diffusers' AnimateDiff normalises across frames instead)
- `motion_scale`: ADE multiplies the temporal attention's k by it (`set_scale` → `CrossAttentionMM.scale`)
- `effect` (graph: 1.1, an extrapolation): output = x·(1 − e) + module(x)·e; e = 0 returns x untouched (how ADE
  switches the model off outside its start/end percent: the last 5 % of sigmas here)
- positional encoding: the checkpoint's `pe` rows 0…f−1 added to the normed hidden states, same rows for every
  context window (ADE leaves its sub_idxs variant commented out)

Placement (ADE `_inject`, which equals diffusers' AnimateDiff layout): after each down/up block's attention (or
resnet in the attention-free blocks), before the up-samplers; in the mid block between its attention and its
second resnet. `MotionState` (shared by all modules) carries the per-call video length, scale and effect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from tflab.native.attention import attention_pytorch


@dataclass
class MotionState:
    video_length: int = 16     # frames per batch chunk in the current UNet call
    scale: float | None = None  # temporal attention k multiplier (None = untouched)
    effect: float | None = None  # None = plain module output, else the x·(1−e) + mm(x)·e blend (0 = off)


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        cpu = torch.device("cpu")  # ADE computes the table on the CPU; GPU sin / exp round differently
        position = torch.arange(max_len, device=cpu).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, device=cpu) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model, device=cpu)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class _TemporalAttention(nn.Module):
    """VersatileAttention("Temporal") + CrossAttentionMM: attention across frames at every pixel."""

    def __init__(self, dim: int, heads: int, dim_head: int, pe_len: int, state: MotionState):
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.state = state
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_k = nn.Linear(dim, inner, bias=False)
        self.to_v = nn.Linear(dim, inner, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(0.0))
        self.pos_encoder = _PositionalEncoding(dim, pe_len)

    def forward(self, hidden_states, video_length: int):
        d = hidden_states.shape[1]
        x = hidden_states.reshape(-1, video_length, d, hidden_states.shape[2]).permute(0, 2, 1, 3)
        x = x.reshape(-1, video_length, hidden_states.shape[2])                  # (b f) d c → (b d) f c
        x = self.pos_encoder(x).to(x.dtype)
        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)
        if self.state.scale is not None:
            k *= self.state.scale
        out = self.to_out(attention_pytorch(q, k, v, self.heads))
        out = out.reshape(-1, d, video_length, out.shape[2]).permute(0, 2, 1, 3)
        return out.reshape(-1, d, out.shape[3])                                 # (b d) f c → (b f) d c


class _GEGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = nn.Sequential(_GEGLU(dim, dim * mult), nn.Dropout(0.0), nn.Linear(dim * mult, dim))

    def forward(self, x):
        return self.net(x)


class _TemporalTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, pe_len: int, state: MotionState):
        super().__init__()
        self.attention_blocks = nn.ModuleList([_TemporalAttention(dim, heads, dim_head, pe_len, state)
                                               for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
        self.ff = _FeedForward(dim)
        self.ff_norm = nn.LayerNorm(dim)

    def forward(self, hidden_states, video_length: int):
        for attention_block, norm in zip(self.attention_blocks, self.norms, strict=True):
            norm_hidden_states = norm(hidden_states).to(hidden_states.dtype)
            hidden_states = attention_block(norm_hidden_states, video_length) + hidden_states
        return self.ff(self.ff_norm(hidden_states)) + hidden_states


class _TemporalTransformer3D(nn.Module):
    def __init__(self, channels: int, pe_len: int, state: MotionState, heads: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6, affine=True)
        self.proj_in = nn.Linear(channels, channels)
        self.transformer_blocks = nn.ModuleList([_TemporalTransformerBlock(channels, heads, channels // heads,
                                                                           pe_len, state)])
        self.proj_out = nn.Linear(channels, channels)
        self.state = state

    def forward(self, hidden_states):
        batch, channel, height, width = hidden_states.shape
        residual = hidden_states
        hidden_states = self.norm(hidden_states).to(hidden_states.dtype)  # per frame: the batch is (b·f)
        inner_dim = hidden_states.shape[1]
        hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(batch, height * width, inner_dim)
        hidden_states = self.proj_in(hidden_states).to(hidden_states.dtype)
        for block in self.transformer_blocks:
            hidden_states = block(hidden_states, self.state.video_length)
        hidden_states = self.proj_out(hidden_states)
        hidden_states = hidden_states.reshape(batch, height, width, inner_dim).permute(0, 3, 1, 2).contiguous()
        return hidden_states + residual


class TemporalModule(nn.Module):
    """ADE VanillaTemporalModule (effect handling included)."""

    def __init__(self, channels: int, pe_len: int, state: MotionState):
        super().__init__()
        self.temporal_transformer = _TemporalTransformer3D(channels, pe_len, state)
        self.state = state

    def forward(self, x):
        effect = self.state.effect
        if effect is None:
            return self.temporal_transformer(x)
        if math.isclose(effect, 0.0):
            return x
        return x * (1.0 - effect) + self.temporal_transformer(x) * effect


class MotionModel(nn.Module):
    """ADE AnimateDiffModel for SD1.5 v2 checkpoints: down_blocks[4] × 2, up_blocks[4] × 3, mid_block × 1."""

    CHANNELS = (320, 640, 1280, 1280)

    def __init__(self, pe_len: int):
        super().__init__()
        self.state = MotionState()

        def block(c, n):
            m = nn.Module()
            m.motion_modules = nn.ModuleList([TemporalModule(c, pe_len, self.state) for _ in range(n)])
            return m

        self.down_blocks = nn.ModuleList([block(c, 2) for c in self.CHANNELS])
        self.up_blocks = nn.ModuleList([block(c, 3) for c in reversed(self.CHANNELS)])
        self.mid_block = block(1280, 1)

    @classmethod
    def load(cls, path: str, dtype=torch.float16, device="cuda") -> MotionModel:
        """The AnimateLCM .ckpt (or any SD1.5 v2 AnimateDiff motion module); stored positional encodings win."""
        sd = torch.load(path, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        sd = {k: v for k, v in sd.items() if "temporal" in k}  # ADE drops every non-temporal key the same way
        # AnimateLCM stores no `pos_encoder.pe`: ADE builds the sinusoid table itself, 64 long
        pe_len = next((v.shape[1] for k, v in sd.items() if k.endswith("pos_encoder.pe")), 64)
        with torch.device(device):
            model = cls(pe_len)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.endswith("pos_encoder.pe")]
        if missing or unexpected:
            raise ValueError(f"motion module keys: missing {missing[:5]}, unexpected {unexpected[:5]}")
        return model.to(device, dtype).eval().requires_grad_(False)


class _After(nn.Module):
    """`inner` (a diffusers resnet or Transformer2DModel) followed by a motion module, same call signature."""

    def __init__(self, inner: nn.Module, motion: TemporalModule, enabled: list[bool]):
        super().__init__()
        self.inner = inner
        self.motion = motion
        self.enabled = enabled  # shared one-element flag: lets one UNet run with or without motion

    def forward(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        if not self.enabled[0]:
            return out
        if isinstance(out, tuple):
            return (self.motion(out[0]),) + out[1:]
        if hasattr(out, "sample"):
            out.sample = self.motion(out.sample)
            return out
        return self.motion(out)


def inject(unet, motion: MotionModel) -> list[bool]:
    """Place `motion`'s modules into the diffusers UNet (in place). Returns the shared on/off flag ([True])."""
    enabled = [True]
    for blocks, mm_blocks in ((unet.down_blocks, motion.down_blocks), (unet.up_blocks, motion.up_blocks)):
        for blk, mm in zip(blocks, mm_blocks, strict=True):
            host = blk.attentions if hasattr(blk, "attentions") else blk.resnets
            for i, mod in enumerate(mm.motion_modules):
                host[i] = _After(host[i], mod, enabled)
    unet.mid_block.attentions[0] = _After(unet.mid_block.attentions[0], motion.mid_block.motion_modules[0], enabled)
    return enabled

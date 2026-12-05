"""ComfyUI's attention arithmetic as diffusers attention processors.

The UNet's attention runs ComfyUI's `attention_xformers` (comfy/ldm/modules/attention.py), the motion module's
ComfyUI's `attention_pytorch` (what ADE's `optimized_attention_mm` resolves to), so the native UNet computes the
same kernels on the same layouts. `UNetAttnProcessor` also carries the IP-Adapter patch: IPAdapter_plus's
`Attn2Replace` + `ipadapter_attention` (CrossAttentionPatch.py, embeds_scaling "V only", the SD1.5 weight types
of `IP_WEIGHT_TYPES`) for any number of slots, each with its own region mask (not on the middle block: see
`set_unet_processors`).

Per-call state (which batch entries are cond / uncond, the context window, the latent size) lives in one
`AttnState` shared by every processor of a UNet; `sampling.py` sets it before each UNet call.

Production guidance since spec 2.0.0 (docs/reference/native.md "Guidance: NAG"): Normalized Attention Guidance
(arXiv 2505.21179, ChenDarYen/ComfyUI-NAG `utils.nag`) in the cross-attentions, guidance at one UNet pass per step.
Off (`AttnState.nag` None) the code path is the unchanged one above.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

SDP_BATCH_LIMIT = 2 ** 15  # comfy attention.py on NVIDIA


def attention_xformers(q, k, v, heads: int):
    """comfy attention_xformers (no mask): (b, n, h·d) → (b, n, h·d)."""
    import xformers.ops

    b = q.shape[0]
    dim_head = q.shape[-1] // heads
    q, k, v = (t.reshape(b, -1, heads, dim_head) for t in (q, k, v))
    out = xformers.ops.memory_efficient_attention(q, k, v, attn_bias=None)
    return out.reshape(b, -1, heads * dim_head)


def attention_pytorch(q, k, v, heads: int):
    """comfy attention_pytorch (no mask): SDPA in chunks of SDP_BATCH_LIMIT along the batch."""
    b, _, dim_head = q.shape
    dim_head //= heads
    q, k, v = (t.view(b, -1, heads, dim_head).transpose(1, 2) for t in (q, k, v))
    if SDP_BATCH_LIMIT >= b:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        return out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    out = torch.empty((b, q.shape[2], heads * dim_head), dtype=q.dtype, layout=q.layout, device=q.device)
    for i in range(0, b, SDP_BATCH_LIMIT):
        out[i:i + SDP_BATCH_LIMIT] = F.scaled_dot_product_attention(
            q[i:i + SDP_BATCH_LIMIT], k[i:i + SDP_BATCH_LIMIT], v[i:i + SDP_BATCH_LIMIT], attn_mask=None,
            dropout_p=0.0, is_causal=False).transpose(1, 2).reshape(-1, q.shape[2], heads * dim_head)
    return out


def tensor_to_size(source, dest_size: int):
    """IPAdapter_plus utils.tensor_to_size: repeat the last entry / truncate along dim 0."""
    n = source.shape[0]
    if n < dest_size:
        return torch.cat((source, source[-1:].repeat([dest_size - n] + [1] * (source.dim() - 1))), dim=0)
    return source[:dest_size] if n > dest_size else source


# IPAdapter_plus's weight types (IPAdapterPlus.py `ipadapter_execute` + CrossAttentionPatch.py), SD1.5 branch: the
# per-layer weight from ComfyUI's transformer_index t (16 layers; inputs 0–5, middle 6, outputs 7–15). Layer-dict
# types skip the layers they don't list. Not ported: "weak middle" / "strong middle" (the middle block never gets
# the patch, see `set_unet_processors`: identical to linear / a uniform ×0.2), the "precise" and "style and
# composition" variants (they swap cond / uncond per layer and take a second weight).
_STYLE = {0, 1, 2, 3, 9, 10, 11, 12, 13, 14, 15}
_IP_LAYERS = {"style transfer": dict.fromkeys(_STYLE, 1), "composition": {4: 0.25, 5: 1},
              "strong style transfer": dict.fromkeys({0, 1, 2, 3, *range(6, 16)}, 1)}
IP_WEIGHT_TYPES = ("linear", "ease in", "ease out", "ease in-out", "reverse in-out", "weak input", "weak output",
                   *_IP_LAYERS)


def ip_layer_weight(weight: float, weight_type: str, module_key: str) -> float:
    """The slot weight in the cross-attention `module_key` ("1", "3", … "29") for `weight_type`, with
    ipadapter_attention's arithmetic (0 = the layer is skipped)."""
    n = (int(module_key) - 1) // 2
    t, block, layers = (n if n < 6 else n + 1), ("input" if n < 6 else "output"), 16
    if weight_type == "ease in":
        return weight * (0.05 + 0.95 * (1 - t / layers))
    if weight_type == "ease out":
        return weight * (0.05 + 0.95 * (t / layers))
    if weight_type == "ease in-out":
        return weight * (0.05 + 0.95 * (1 - abs(t - (layers / 2)) / (layers / 2)))
    if weight_type == "reverse in-out":
        return weight * (0.05 + 0.95 * (abs(t - (layers / 2)) / (layers / 2)))
    if weight_type in ("weak input", "weak output"):
        return weight * 0.2 if weight_type == f"weak {block}" else weight
    if weight_type in _IP_LAYERS:
        f = _IP_LAYERS[weight_type].get(t, 0)
        return weight if f == 1 else weight * f
    if weight_type != "linear":
        raise ValueError(f"IP-Adapter weight type {weight_type!r} has no native path (one of {IP_WEIGHT_TYPES})")
    return weight


@dataclass
class IPSlot:
    """One IPAdapterAdvanced application: the style's image embeds (Resampler output, (1, 16, 768); lab style
    paths: (frames, 16, 768), one per frame of the clip), the zero image's, its weight, its region mask ((frames, H,
    W), in the UNet dtype; None = everywhere) and its weight type (`IP_WEIGHT_TYPES`: how the weight spreads over the
    UNet's layers)."""
    cond: torch.Tensor
    uncond: torch.Tensor
    weight: float
    mask: torch.Tensor | None = None
    weight_type: str = "linear"


@dataclass
class AttnState:
    """What ComfyUI passes the attention patches as `extra_options` / ADE's `ad_params`, for the current call."""
    cond_or_uncond: list[int] = field(default_factory=lambda: [0])  # 0 = cond, 1 = uncond, per batch chunk
    original_shape: tuple = ()          # the UNet input's (b, c, h, w)
    sub_idxs: list[int] | None = None   # the context window's frame indices (None = all frames, no windows)
    full_length: int = 0                # frames in the whole clip
    slots: list[IPSlot] = field(default_factory=list)
    to_kvs: dict = field(default_factory=dict)  # IP-Adapter "<n>_to_k_ip" / "<n>_to_v_ip" → nn.Linear
    ip_calls: int = 0                    # attention calls that ran the IP-Adapter patch (debugging)
    ip_trace: list | None = None         # debugging: (module_key, q, slot output) per slot call
    nag: dict | None = None              # lab: NAG settings for this call (scale, tau, alpha, where, mid); None = off
    nag_context: torch.Tensor | None = None  # lab: the negative text embedding (1, 77, 768), UNet dtype
    blend: str = "attention"             # lab: how slots combine; "tokens" = one softmax over every slot (`_joint`)


def nag(z_pos, z_neg, scale: float, tau: float, alpha: float):
    """ComfyUI-NAG utils.nag: extrapolate z_pos away from z_neg, cap the per-token L1-norm ratio at tau, blend
    alpha of it into z_pos. Norms in fp32 (1280 fp16 channels summed)."""
    guided = z_pos * scale - z_neg * (scale - 1)
    norm_pos = z_pos.float().norm(p=1, dim=-1, keepdim=True).clamp_min(1e-6)
    norm_guided = guided.float().norm(p=1, dim=-1, keepdim=True).clamp_min(1e-6)
    ratio = norm_guided / norm_pos
    guided = guided * (torch.minimum(ratio, ratio.new_full((1,), tau)) / ratio).to(guided.dtype)
    return guided * alpha + z_pos * (1 - alpha)


class UNetAttnProcessor:
    """ComfyUI CrossAttention.forward for a diffusers `Attention` of the 2-D UNet; for cross-attention layers
    (`module_key` set: IPAdapter_plus's numbering "1", "3", … "31") plus every IP slot in `state.slots`."""

    def __init__(self, state: AttnState, module_key: str | None = None, cross: bool = False):
        self.state = state
        self.module_key = module_key
        self.cross = cross  # a cross-attention (attn2), with or without an IP key (the middle block's has none)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args,
                 **kwargs):
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        q = attn.to_q(hidden_states)
        k = attn.to_k(context)
        v = attn.to_v(context)
        heads = attn.heads
        if self.cross and self.state.nag is not None:
            out = self._nag_attention(attn, q, k, v, heads)
        elif self.module_key is not None and self.state.slots:
            out = self._ip_attention(q, k, v, heads)
        else:
            out = attention_xformers(q, k, v, heads)
        out = attn.to_out[0](out)
        return attn.to_out[1](out)

    def _ip_attention(self, q, k, v, heads):
        """IPAdapter_plus Attn2Replace.__call__ with one `ipadapter_attention` callback per slot."""
        st = self.state
        st.ip_calls += 1
        dtype = q.dtype
        out = attention_xformers(q, k, v, heads)
        if st.blend == "tokens":
            return (out + self._joint(q, heads)).to(dtype=dtype)
        for slot in st.slots:
            out = out + self._slot(slot, q, out, heads)
        return out.to(dtype=dtype)

    def _nag_attention(self, attn, q, k, v, heads):
        """Z+ = what the cross-attention computes today (text + IP slots), Z- = the same from the negative text
        and / or each slot's uncond embeds (`where`: "all", "text", "ip"), from the same queries → nag(Z+, Z-).
        The middle block (no IP patch) guides its text only if `mid`."""
        st = self.state
        cfg = st.nag
        where = cfg.get("where", "all")
        dtype = q.dtype
        use_ip = self.module_key is not None and st.slots
        if use_ip:
            st.ip_calls += 1
        text_pos = attention_xformers(q, k, v, heads)
        neg_text = where in ("all", "text") and (use_ip or cfg.get("mid", True))
        if neg_text:
            ctx = st.nag_context.expand(q.shape[0], -1, -1)
            text_neg = attention_xformers(q, attn.to_k(ctx), attn.to_v(ctx), heads)
        else:
            text_neg = text_pos
        z_pos, z_neg = text_pos, text_neg
        if use_ip:
            neg_ip = where in ("all", "ip")
            if st.blend == "tokens":
                ip_pos = self._joint(q, heads)
                z_pos = z_pos + ip_pos
                z_neg = z_neg + (self._joint(q, heads, uncond=True) if neg_ip else ip_pos)
            else:
                for slot in st.slots:
                    ip_pos = self._slot(slot, q, z_pos, heads)
                    z_pos = z_pos + ip_pos
                    z_neg = z_neg + (self._slot(slot, q, z_neg, heads, uncond=True) if neg_ip else ip_pos)
        elif not neg_text:
            return text_pos
        return nag(z_pos, z_neg, cfg["scale"], cfg["tau"], cfg["alpha"]).to(dtype=dtype)

    def _slot(self, slot: IPSlot, q, out, heads, uncond: bool = False):
        """One slot's masked IP attention; `uncond` = the zero image's embeds on every batch chunk (NAG's Z-)."""
        st = self.state
        weight = ip_layer_weight(slot.weight, slot.weight_type, self.module_key)
        if not weight:
            return 0  # ipadapter_attention's skipped layer: Attn2Replace adds 0
        dtype = q.dtype
        ip_k, ip_v = self._slot_kv(slot, q.shape[0], uncond)
        out_ip = attention_xformers(q, ip_k, ip_v, heads) * weight  # "V only"
        if slot.mask is not None:
            out_ip = out_ip * self._slot_mask(slot.mask, q.shape[0], q.shape[1], out.shape[2])
        if st.ip_trace is not None:
            st.ip_trace.append((self.module_key, q.cpu(), out_ip.cpu()))
        return out_ip.to(dtype=dtype)

    def _slot_kv(self, slot: IPSlot, b: int, uncond: bool = False):
        """The slot's IP keys / values for a batch of b = chunks × frames (cond / uncond per `st.cond_or_uncond`, or
        uncond on every chunk); a per-frame cond (lab style paths) takes the context window's frames."""
        st = self.state
        n_chunks = len(st.cond_or_uncond)
        batch_prompt = b // n_chunks
        to_k, to_v = st.to_kvs[self.module_key + "_to_k_ip"], st.to_kvs[self.module_key + "_to_v_ip"]
        if slot.cond.shape[0] == 1:
            k_cond = to_k(slot.cond).repeat(batch_prompt, 1, 1)
            v_cond = to_v(slot.cond).repeat(batch_prompt, 1, 1)
        else:
            cond = slot.cond[st.sub_idxs] if st.sub_idxs is not None else tensor_to_size(slot.cond, batch_prompt)
            k_cond, v_cond = to_k(cond), to_v(cond)
        k_uncond = to_k(slot.uncond).repeat(batch_prompt, 1, 1)
        v_uncond = to_v(slot.uncond).repeat(batch_prompt, 1, 1)
        chunks = [1] * n_chunks if uncond else st.cond_or_uncond
        ip_k = torch.cat([(k_cond, k_uncond)[i] for i in chunks], dim=0)
        ip_v = torch.cat([(v_cond, v_uncond)[i] for i in chunks], dim=0)
        return ip_k, ip_v

    def _slot_mask(self, mask, b: int, seq_len: int, channels: int):
        """A slot's region mask at this layer's resolution and the window's frames: (b, seq_len, channels)."""
        st = self.state
        n_chunks = len(st.cond_or_uncond)
        batch_prompt = b // n_chunks
        _, _, oh, ow = st.original_shape
        mask_h = oh / math.sqrt(oh * ow / seq_len)
        mask_h = int(mask_h) + int((seq_len % int(mask_h)) != 0)
        mask_w = seq_len // mask_h
        if mask.shape[0] > 1 and st.sub_idxs is not None:
            if mask.shape[0] >= st.full_length:
                mask = F.interpolate(mask[st.sub_idxs].unsqueeze(1), size=(mask_h, mask_w),
                                     mode="bilinear").squeeze(1)
            else:
                mask = F.interpolate(mask.unsqueeze(1), size=(mask_h, mask_w), mode="bilinear").squeeze(1)
                mask = tensor_to_size(mask, st.full_length)[st.sub_idxs]
        else:
            mask = F.interpolate(mask.unsqueeze(1), size=(mask_h, mask_w), mode="bilinear").squeeze(1)
            mask = tensor_to_size(mask, batch_prompt)
        mask = mask.repeat(n_chunks, 1, 1)
        mask = mask.view(mask.shape[0], -1, 1).repeat(1, 1, channels)
        mask_len = mask_h * mask_w
        if mask_len < seq_len:
            pad = seq_len - mask_len
            mask = F.pad(mask, (0, 0, pad // 2, pad - pad // 2), value=0.0)
        elif mask_len > seq_len:
            start = (mask_len - seq_len) // 2
            mask = mask[:, start:start + seq_len, :]
        return mask

    def _joint(self, q, heads, uncond: bool = False):
        """Lab `style_blend` "tokens" (docs/TODO/style-fields.md phase 2): every slot's IP attention as ONE softmax
        over all slots' tokens, style i's logits biased per pixel by log(m_i / Σm) (m = the slots' masks), times Σm.
        Where one mask is 1 (a region's interior) this is exactly that slot's own masked attention; at a border each
        pixel mixes the styles' tokens in one attention instead of summing one attention output per style. Each slot's
        layer weight scales its values (= "V only" when one slot owns the pixel)."""
        st = self.state
        dtype = q.dtype
        b, seq_len = q.shape[0], q.shape[1]
        ks, vs, ms = [], [], []
        for slot in st.slots:
            weight = ip_layer_weight(slot.weight, slot.weight_type, self.module_key)
            if not weight:
                continue
            ip_k, ip_v = self._slot_kv(slot, b, uncond)
            ks.append(ip_k)
            vs.append(ip_v * weight)
            m = q.new_ones(b, seq_len, 1) if slot.mask is None else self._slot_mask(slot.mask, b, seq_len, 1)
            ms.append(m.float().expand(-1, -1, ip_k.shape[1]))
        if not ks:
            return 0
        m = torch.cat(ms, dim=-1)                          # (b, seq, tokens of every slot)
        total = torch.stack([t[..., 0] for t in ms], dim=-1).sum(-1, keepdim=True)  # Σm per pixel, (b, seq, 1)
        bias = torch.where(total > 0, (m / total.clamp_min(1e-12)).log(), torch.zeros_like(m))
        dim_head = q.shape[-1] // heads
        qh = q.view(b, seq_len, heads, dim_head).transpose(1, 2)
        kh, vh = (torch.cat(t, dim=1).view(b, -1, heads, dim_head).transpose(1, 2) for t in (ks, vs))
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=bias.unsqueeze(1).to(dtype))
        out = out.transpose(1, 2).reshape(b, seq_len, heads * dim_head)
        return (out * total.to(dtype)).to(dtype=dtype)


def set_unet_processors(unet, state: AttnState) -> None:
    """Every attention of the 2-D UNet → UNetAttnProcessor; 15 of the 16 cross-attentions get IPAdapter_plus's keys
    (its SD1.5 order: input blocks 1, 2, 4, 5, 7, 8 = down_blocks 0–2, output blocks 3–11 = up_blocks 1–3 →
    "1", "3", … "29").

    The middle block's cross-attention gets no IP-Adapter: IPAdapter_plus patches ("middle", 1), but ComfyUI's UNet
    labels that block ("middle", 0), so its key "31" patch never runs in the ComfyUI graph — part of today's look
    (native/slices.py, IPA layer trace)."""
    names = [n for n in unet.attn_processors if n.endswith("attn2.processor")]
    order = [n for n in names if n.startswith("down_blocks")] + [n for n in names if n.startswith("up_blocks")]
    keys = {n: str(i * 2 + 1) for i, n in enumerate(order)}
    unet.set_attn_processor({n: UNetAttnProcessor(state, keys.get(n), n in names) for n in unet.attn_processors})

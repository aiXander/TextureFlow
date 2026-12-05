"""Weights → modules, without ComfyUI. Every loader mirrors what the ComfyUI node it replaces puts on the GPU
(dtype, device, merge arithmetic), so `native/slices.py` can compare tensors bit for bit.

  load_checkpoint   CheckpointLoaderSimple: the SD1.5 .safetensors → UNet (fp16), CLIP text (fp32), VAE (bf16 on
                    GPUs with bf16, as ComfyUI's vae_dtype picks)
  merge_lora        LoraLoader(strength_model=1): ComfyUI's patch arithmetic — fp16 weight + fp16(α/r · up@down),
                    up@down in fp32 on the GPU (comfy weight_adapter/lora.py, model_patcher.patch_weight_to_device)
  TextEncoder       CLIPTextEncode: ComfyUI's SD1 tokenizer files + transformers CLIPTextModel, last hidden state
  load_controlnet   ControlNetLoader: diffusers ControlNetModel (fp16)
The VAE is `vae.VAE` (ComfyUI's own Encoder / Decoder ported, not diffusers').
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from tflab.native.vae import VAE

LDM_UNET = "model.diffusion_model."
LDM_CLIP = "cond_stage_model.transformer."


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def vae_dtype() -> torch.dtype:
    """comfy model_management.vae_dtype for SD1.5 (working dtypes bf16, fp32): bf16 where the GPU has it."""
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        return torch.bfloat16
    return torch.float32


def on_device():
    """Context for building modules straight on the GPU: random init there takes milliseconds, on the CPU in fp32
    seconds per model. Only for modules whose every tensor is then loaded from a file (computed buffers would
    pick up GPU rounding: motion.py builds its positional table on the CPU on purpose)."""
    return torch.device(device())


def _read(path: str) -> dict:
    if path.endswith((".safetensors", ".sft")):
        from safetensors.torch import load_file

        return load_file(path)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return sd.get("state_dict", sd)


# ---------------------------------------------------------------------------
# UNet + LoRA
# ---------------------------------------------------------------------------

def unet_from_ldm(sd: dict, dtype=torch.float16):
    """The SD1.5 checkpoint's `model.diffusion_model.*` → diffusers UNet2DConditionModel on the GPU."""
    from diffusers import UNet2DConditionModel
    from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint

    with on_device():
        unet = UNet2DConditionModel(cross_attention_dim=768, sample_size=64)  # SD1.5 (diffusers' default: 1280)
    missing, unexpected = unet.load_state_dict(convert_ldm_unet_checkpoint(sd, unet.config), strict=False)
    if missing:
        raise ValueError(f"UNet weights missing after conversion: {missing[:5]}…")
    return unet.to(device(), dtype).eval().requires_grad_(False)


def merge_lora(unet, lora_sd: dict, strength: float = 1.0) -> int:
    """ComfyUI's LoRA merge, in place on the fp16 UNet. Keys are kohya's diffusers-named ones
    (`lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight`, AnimateLCM's format). Returns the number
    of weights patched; raises on a LoRA key with no UNet weight."""
    params = dict(unet.named_parameters())
    by_kohya = {"lora_unet_" + n[:-len(".weight")].replace(".", "_"): n for n in params if n.endswith(".weight")}
    names = sorted({k.split(".")[0] for k in lora_sd})
    unknown = [n for n in names if n not in by_kohya]
    if unknown:
        raise ValueError(f"LoRA keys without a UNet weight: {unknown[:5]}…")
    with torch.no_grad():
        for n in names:
            w = params[by_kohya[n]]
            up = lora_sd[n + ".lora_up.weight"].to(w.device, torch.float32)
            down = lora_sd[n + ".lora_down.weight"].to(w.device, torch.float32)
            alpha = float(lora_sd[n + ".alpha"].item()) / down.shape[0] if n + ".alpha" in lora_sd else 1.0
            diff = torch.mm(up.flatten(start_dim=1), down.flatten(start_dim=1)).reshape(w.shape)
            merged = w.detach().to(torch.float16, copy=True)  # lora_compute_dtype = fp16 on the GPU
            merged += ((strength * alpha) * diff).type(merged.dtype)
            w.copy_(merged.to(w.dtype))
    return len(names)


# ---------------------------------------------------------------------------
# CLIP text
# ---------------------------------------------------------------------------

class TextEncoder:
    """CLIPTextEncode for SD1.5: ComfyUI's tokenizer files, 77 tokens padded with the end token, the last hidden
    state (final layer norm applied) in fp32 → (1, 77, 768). Prompts longer than one 77-token chunk are truncated
    (ComfyUI would add chunks), and ComfyUI's `(word:1.2)` weighting syntax is read as plain text. `embeddings`:
    textual inversion name → (n, 768) vectors, referenced in the text as `embedding:<name>` like ComfyUI."""

    def __init__(self, sd: dict, tokenizer_dir: str, embeddings: dict | None = None):
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

        cfg = CLIPTextConfig(vocab_size=49408, hidden_size=768, intermediate_size=3072, num_hidden_layers=12,
                             num_attention_heads=12, max_position_embeddings=77, hidden_act="quick_gelu",
                             projection_dim=768)
        with on_device():
            model = CLIPTextModel(cfg)
        text_sd = {k[len(LDM_CLIP):]: v for k, v in sd.items() if k.startswith(LDM_CLIP + "text_model.")}
        missing, _ = model.load_state_dict(text_sd, strict=False)
        missing = [m for m in missing if not m.endswith("position_ids")]
        if missing:
            raise ValueError(f"CLIP text weights missing: {missing[:5]}…")
        self.model = model.to(device(), torch.float32).eval().requires_grad_(False)
        self.tok = CLIPTokenizer.from_pretrained(tokenizer_dir)
        self.ti: dict[str, list[str]] = {}
        for name, vecs in (embeddings or {}).items():
            tokens = [f"<{name}_{i}>" for i in range(vecs.shape[0])]
            self.tok.add_tokens(tokens)
            self.model.resize_token_embeddings(len(self.tok))
            with torch.no_grad():
                self.model.get_input_embeddings().weight[-len(tokens):] = vecs.to(device(), torch.float32)
            self.ti[name] = tokens

    def __call__(self, text: str) -> torch.Tensor:
        for name, tokens in self.ti.items():
            text = text.replace(f"embedding:{name}", " ".join(tokens))
        ids = self.tok(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
        with torch.no_grad():
            return self.model(ids.to(device())).last_hidden_state.float()


def load_embedding(path: str) -> torch.Tensor:
    """A textual-inversion file (.pt / .safetensors) → (n, 768) vectors."""
    emb = _read(path) if path.endswith(".safetensors") else torch.load(path, map_location="cpu", weights_only=False)
    if "string_to_param" in emb:
        vecs = emb["string_to_param"]["*"]
    elif "emb_params" in emb:
        vecs = emb["emb_params"]
    else:
        vecs = next(v for v in emb.values() if isinstance(v, torch.Tensor))
    return vecs.reshape(-1, 768).float()


# ---------------------------------------------------------------------------
# The checkpoint as one bundle
# ---------------------------------------------------------------------------

@dataclass
class SD15:
    unet: object
    vae: VAE
    text: TextEncoder


def load_checkpoint(path: str, tokenizer_dir: str, lora: str | None = None,
                    embeddings: dict[str, str] | None = None) -> SD15:
    """CheckpointLoaderSimple (+ LoraLoader with `lora`): UNet fp16 on the GPU with the LoRA merged, CLIP text
    fp32, VAE in `vae_dtype()`. `embeddings`: name → file for `embedding:<name>` in prompts."""
    sd = _read(path)
    unet = unet_from_ldm(sd)
    if lora:
        merge_lora(unet, _read(lora))
    vae = VAE(sd, vae_dtype(), device())
    text = TextEncoder(sd, tokenizer_dir, {n: load_embedding(p) for n, p in (embeddings or {}).items()})
    del sd
    return SD15(unet=unet, vae=vae, text=text)


def load_controlnet(path: str, dtype=torch.float16):
    """ControlNetLoader for an SD1.5 ControlNet (.pth / .safetensors, `control_model.` prefix or not) → diffusers
    ControlNetModel (bit-identical to comfy's cldm ControlNet: native/components.py::c_controlnet)."""
    from diffusers import ControlNetModel
    from diffusers.loaders.single_file_utils import convert_controlnet_checkpoint

    sd = _read(path)
    if not any(k.startswith("control_model.") for k in sd):
        sd = {"control_model." + k: v for k, v in sd.items()}
    with on_device():
        cn = ControlNetModel(cross_attention_dim=768)
    missing, _ = cn.load_state_dict(convert_controlnet_checkpoint(sd, cn.config), strict=False)
    if missing:
        raise ValueError(f"ControlNet weights missing after conversion: {missing[:5]}…")
    return cn.to(device(), dtype).eval().requires_grad_(False)


def weight(root: str, folder: str, name: str) -> str:
    """A weight's path in the ComfyUI-layout weights tree (`root`/models/<folder>/<name>)."""
    return str(Path(root) / "models" / folder / name)

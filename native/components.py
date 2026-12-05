"""Component benchmarks: each heavy TextureFlow component through ComfyUI vs a native equivalent.

Runs inside `native/probe.py::Probe` (ComfyUI already booted in-process, weights linked). Every component
gets identical inputs and weights on both sides and reports seconds (CUDA-synced, after warm-up), peak
VRAM above the starting allocation, and closeness (max-abs, relative L2, PSNR). Weights for the native
side are converted from the same files ComfyUI loads (or taken from ComfyUI's already-patched modules
when the point is to isolate kernels from conversion).
"""

from __future__ import annotations

import math
import time
import traceback
from pathlib import Path

COMFY = "/root/ComfyUI"
CKPT = "SD15/juggernaut_reborn.safetensors"
W, H = 768, 448          # the quick suite's size
LW, LH = W // 8, H // 8  # latent
FRAMES = 16              # one context window
TEXT_NEG = ("nsfw, nude, naked, text, watermark, low resolution, ugly, blurry, low quality, NSFW, boobs, "
            "face, man, woman, person")


# ---------------------------------------------------------------------------
# measurement helpers
# ---------------------------------------------------------------------------

def sync():
    import torch

    torch.cuda.synchronize()


def bench(fn, warmup: int = 2, iters: int = 5) -> dict:
    """Median seconds per call + peak VRAM (GB) above what was allocated before the first timed call."""
    import torch

    out = None
    for _ in range(warmup):
        out = fn()
    sync()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        sync()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return {"s": round(ts[len(ts) // 2], 4), "peak_gb": round((torch.cuda.max_memory_allocated() - base) / 1e9, 2),
            "out": out}


def close(a, b, peak: float | None = None) -> dict:
    """max-abs / mean-abs / relative L2 / PSNR of b vs a (float64 on the GPU). PSNR peak: `peak`, else max|a|."""
    import torch

    a = a.detach().to("cuda", torch.float64)
    b = b.detach().to("cuda", torch.float64)
    d = (a - b).abs()
    mse = float((d ** 2).mean())
    pk = peak if peak is not None else float(a.abs().max())
    return {"max_abs": float(f"{float(d.max()):.3g}"), "mean_abs": float(f"{float(d.mean()):.3g}"),
            "rel_l2": float(f"{float(torch.linalg.norm(a - b) / (torch.linalg.norm(a) + 1e-30)):.3g}"),
            "psnr": round(10 * math.log10(pk ** 2 / mse), 1) if mse > 0 else float("inf"),
            "identical": bool(torch.equal(a, b))}


def strip(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "out"}


# ---------------------------------------------------------------------------
# shared state: ComfyUI's loaded models + the raw checkpoint
# ---------------------------------------------------------------------------

class Ctx:
    def __init__(self):
        import comfy.model_management as mm
        import torch
        from safetensors.torch import load_file

        from tflab import pipeline

        self.torch = torch
        self.mm = mm
        self.pipeline = pipeline
        self.dev = mm.get_torch_device()
        t0 = time.perf_counter()
        self.sd_model, self.clip, self.vae = pipeline.node("CheckpointLoaderSimple", ckpt_name=CKPT)
        self.t_comfy_ckpt = time.perf_counter() - t0
        self.model, self.clip_lora = pipeline.node("LoraLoader", model=self.sd_model, clip=self.clip,
                                                   lora_name=pipeline.LCM_LORA, strength_model=1, strength_clip=1)
        t0 = time.perf_counter()
        self.ckpt = load_file(f"{COMFY}/models/checkpoints/{CKPT}")
        self.t_read_ckpt = time.perf_counter() - t0
        g = torch.Generator().manual_seed(0)
        self.g = g

    def comfy_unet(self, patcher):
        """Load a ModelPatcher to the GPU (merges LoRA patches) and return its UNet module + dtype."""
        self.mm.load_models_gpu([patcher])
        return patcher.model.diffusion_model, patcher.model.get_dtype()


def xformers_on(model):
    """diffusers' enable_xformers_memory_efficient_attention() self-tests with an fp32 call, which xformers 0.0.35
    can't run on Blackwell (sm_120) — set the processor directly instead (fp16 calls work)."""
    from diffusers.models.attention_processor import XFormersAttnProcessor

    model.set_attn_processor(XFormersAttnProcessor())


def diffusers_unet_from_ldm(sd: dict, dtype, prefix: str = "model.diffusion_model."):
    from diffusers import UNet2DConditionModel
    from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint

    unet = UNet2DConditionModel(cross_attention_dim=768, sample_size=64)  # SD1.5 (diffusers' default dim: 1280)
    ck = sd if prefix else {"model.diffusion_model." + k: v for k, v in sd.items()}
    conv = convert_ldm_unet_checkpoint(ck, unet.config)
    missing, unexpected = unet.load_state_dict(conv, strict=False)
    return unet.to("cuda", dtype).eval(), {"missing": len(missing), "unexpected": len(unexpected)}


# ---------------------------------------------------------------------------
# components
# ---------------------------------------------------------------------------

def c_load(ctx: Ctx) -> list[dict]:
    """Checkpoint → modules. ComfyUI CheckpointLoaderSimple (cold read from the volume) vs native
    safetensors read + diffusers key conversion + module build (page cache warm by then)."""
    import torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint, convert_ldm_vae_checkpoint

    t0 = time.perf_counter()
    unet = UNet2DConditionModel(cross_attention_dim=768)
    unet.load_state_dict(convert_ldm_unet_checkpoint(ctx.ckpt, unet.config), strict=False)
    vae = AutoencoderKL(block_out_channels=(128, 256, 512, 512), down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4, latent_channels=4, layers_per_block=2)
    vae.load_state_dict(convert_ldm_vae_checkpoint(ctx.ckpt, vae.config), strict=False)
    unet.to("cuda", torch.float16)
    vae.to("cuda")
    sync()
    t_native = time.perf_counter() - t0
    del unet, vae
    torch.cuda.empty_cache()
    return [{"component": "checkpoint load", "comfy_s": round(ctx.t_comfy_ckpt, 2),
             "native_read_s": round(ctx.t_read_ckpt, 2), "native_convert_build_to_gpu_s": round(t_native, 2),
             "note": "ComfyUI = first (cold) read incl. model detection; native = warm page cache + conversion"}]


def c_unet(ctx: Ctx) -> list[dict]:
    """UNet forward on one context window with CFG batch (2×16 frames, 768×448): ComfyUI's openaimodel
    (xformers, LoRA merged) vs diffusers UNet2DConditionModel loaded with the *same merged* weights,
    with SDPA and with xformers attention."""
    import torch

    cu, dtype = ctx.comfy_unet(ctx.model)
    g = ctx.g
    x = torch.randn(2 * FRAMES, 4, LH, LW, generator=g).to("cuda", dtype)
    t = torch.full((2 * FRAMES,), 799.0, device="cuda")
    c = torch.randn(2 * FRAMES, 77, 768, generator=g).to("cuda", dtype)
    with torch.inference_mode():
        ref = bench(lambda: cu(x, t, context=c))
        merged = {k: v for k, v in cu.state_dict().items()}
        du, keys = diffusers_unet_from_ldm(merged, dtype, prefix="")
        sdpa = bench(lambda: du(x, t, encoder_hidden_states=c).sample)
        xformers_on(du)
        xf = bench(lambda: du(x, t, encoder_hidden_states=c).sample)
        # precision floor: the same weights in fp32 (SDPA) — how far fp16 kernels land from "exact"
        d32, _ = diffusers_unet_from_ldm(merged, torch.float32, prefix="")
        ref32 = d32(x.float(), t, encoder_hidden_states=c.float()).sample
        del d32
    floor = {"comfy_vs_fp32": close(ref32, ref["out"]), "diffusers_xformers_vs_fp32": close(ref32, xf["out"])}
    rows = [{"component": "UNet forward", "impl": "comfy openaimodel (xformers)", "dtype": str(dtype),
             **strip(ref), "floor": floor},
            {"component": "UNet forward", "impl": "diffusers SDPA", **strip(sdpa), **keys,
             **close(ref["out"], sdpa["out"])},
            {"component": "UNet forward", "impl": "diffusers xformers", **strip(xf),
             **close(ref["out"], xf["out"])}]
    ctx.d_unet = du
    ctx.unet_dtype = dtype
    return rows


def c_lora(ctx: Ctx) -> list[dict]:
    """AnimateLCM LoRA: ComfyUI's merged UNet weights vs diffusers' own LoRA load + fuse on the raw checkpoint."""
    import torch
    from diffusers import StableDiffusionPipeline

    cu, dtype = ctx.comfy_unet(ctx.model)
    merged = {k: v for k, v in cu.state_dict().items()}
    du, _ = diffusers_unet_from_ldm(ctx.ckpt, torch.float32)
    from diffusers import AutoencoderKL, LCMScheduler

    # the pipeline only hosts the LoRA loader; the VAE / scheduler are placeholders
    pipe = StableDiffusionPipeline(vae=AutoencoderKL(), text_encoder=None, tokenizer=None, unet=du,
                                   scheduler=LCMScheduler(), safety_checker=None, feature_extractor=None,
                                   requires_safety_checker=False)
    t0 = time.perf_counter()
    from safetensors.torch import load_file

    lora_sd = load_file(f"{COMFY}/models/loras/{ctx.pipeline.LCM_LORA}")
    lora_keys = sorted(lora_sd)[:3]
    pipe.load_lora_weights(lora_sd, adapter_name="lcm")
    pipe.fuse_lora(components=["unet"], lora_scale=1.0)
    pipe.unload_lora_weights()
    t_lora = time.perf_counter() - t0
    # compare a few heavy weights: diffusers name ↔ comfy (ldm) name via the same conversion of `merged`
    from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint

    comfy_as_diffusers = convert_ldm_unet_checkpoint({"model.diffusion_model." + k: v for k, v in merged.items()},
                                                     du.config)
    worst, n, n_diff = 0.0, 0, 0
    for k, v in du.state_dict().items():
        if k in comfy_as_diffusers and v.ndim >= 2:
            dv = (v.float().cuda() - comfy_as_diffusers[k].float().cuda()).abs().max().item()
            worst = max(worst, dv)
            n += 1
            n_diff += dv > 1e-2
    del pipe, du
    torch.cuda.empty_cache()
    return [{"component": "LoRA merge (AnimateLCM)", "native": "diffusers load_lora_weights + fuse_lora (peft)",
             "native_s": round(t_lora, 2), "lora_key_sample": lora_keys, "weights_compared": n,
             "weights_over_1e-2": int(n_diff),
             "worst_weight_max_abs": float(f"{worst:.3g}"),
             "note": "comfy merges in fp16 on the GPU; native fused in fp32 — max-abs is fp16 rounding if ≲1e-3"}]


def c_vae(ctx: Ctx) -> list[dict]:
    """VAE decode of 24 latents (768×448): ComfyUI VAE.decode vs diffusers AutoencoderKL from the checkpoint."""
    import torch
    from diffusers import AutoencoderKL
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint

    vae = ctx.vae
    lat = torch.randn(24, 4, LH, LW, generator=ctx.g) * 1.0
    dtype = vae.vae_dtype
    with torch.inference_mode():
        ref = bench(lambda: vae.decode(lat), warmup=1, iters=3)
        dv = AutoencoderKL(block_out_channels=(128, 256, 512, 512), down_block_types=("DownEncoderBlock2D",) * 4,
                           up_block_types=("UpDecoderBlock2D",) * 4, latent_channels=4, layers_per_block=2)
        missing, unexpected = dv.load_state_dict(convert_ldm_vae_checkpoint(ctx.ckpt, dv.config), strict=False)
        dv = dv.to("cuda", dtype).eval()

        def native(batch=8):
            outs = []
            for i in range(0, lat.shape[0], batch):
                z = lat[i:i + batch].to("cuda", dtype)
                outs.append(((dv.decode(z).sample.float() + 1) / 2).clamp(0, 1).movedim(1, -1).cpu())
            return torch.cat(outs)

        nat = bench(native, warmup=1, iters=3)
        enc_ref = bench(lambda: vae.encode(nat["out"][:8]), warmup=1, iters=3)

        def native_enc():
            px = (nat["out"][:8].movedim(-1, 1).to("cuda", dtype) * 2 - 1)
            return dv.encode(px).latent_dist.mean.float().cpu()

        enc_nat = bench(native_enc, warmup=1, iters=3)
        d32 = dv.float()
        dec32 = torch.cat([((d32.decode(lat[i:i + 8].cuda()).sample + 1) / 2).clamp(0, 1).movedim(1, -1).cpu()
                           for i in range(0, 24, 8)])
        enc32 = d32.encode(nat["out"][:8].movedim(-1, 1).cuda() * 2 - 1).latent_dist.mean.cpu()
        dv = dv.to(dtype)
    floor = {"decode_comfy_vs_fp32": close(dec32, ref["out"], peak=1.0),
             "decode_diffusers_vs_fp32": close(dec32, nat["out"], peak=1.0),
             "encode_comfy_vs_fp32": close(enc32, enc_ref["out"]),
             "encode_diffusers_vs_fp32": close(enc32, enc_nat["out"])}
    rows = [{"component": "VAE decode 24×768×448", "impl": "comfy VAE.decode", "dtype": str(dtype), **strip(ref),
             "floor": floor},
            {"component": "VAE decode 24×768×448", "impl": "diffusers AutoencoderKL (batch 8)", **strip(nat),
             "missing": len(missing), "unexpected": len(unexpected), **close(ref["out"], nat["out"], peak=1.0)},
            {"component": "VAE encode 8×768×448", "impl": "comfy VAE.encode", **strip(enc_ref)},
            {"component": "VAE encode 8×768×448", "impl": "diffusers encode (mean)", **strip(enc_nat),
             **close(enc_ref["out"], enc_nat["out"])}]
    ctx.d_vae = dv
    return rows


def c_clip_text(ctx: Ctx) -> list[dict]:
    """CLIP-L text encoder: ComfyUI CLIPTextEncode path (LoRA-patched clip) vs transformers CLIPTextModel
    loaded from the clip weights ComfyUI holds after patching, with ComfyUI's own tokenizer files.
    The negative prompt's textual-inversion embedding is added natively as extra tokens."""
    import torch
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    clip = ctx.clip_lora
    rows = []
    ctx.mm.load_models_gpu([clip.patcher])
    sd = clip.cond_stage_model.state_dict()
    pre = [k for k in sd if k.endswith("text_model.embeddings.token_embedding.weight")][0].split("text_model.")[0]
    hf_sd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre + "text_model.")}
    cfg = CLIPTextConfig(vocab_size=49408, hidden_size=768, intermediate_size=3072, num_hidden_layers=12,
                         num_attention_heads=12, max_position_embeddings=77, hidden_act="quick_gelu",
                         projection_dim=768)
    dtype = next(clip.cond_stage_model.parameters()).dtype
    tm = CLIPTextModel(cfg)
    missing, unexpected = tm.load_state_dict(hf_sd, strict=False)
    tm = tm.to("cuda", dtype).eval()
    tok = CLIPTokenizer.from_pretrained(f"{COMFY}/comfy/sd1_tokenizer")
    # textual inversion: NEG_EMBED_STABLE_YOGI_V3.pt → n extra tokens appended to the vocab
    emb = torch.load(f"{COMFY}/models/embeddings/NEG_EMBED_STABLE_YOGI_V3.pt", map_location="cpu", weights_only=False)
    if "string_to_param" in emb:
        vecs = emb["string_to_param"]["*"]
    else:
        vecs = next(v for v in emb.values() if isinstance(v, torch.Tensor))
    vecs = vecs.reshape(-1, 768)
    names = [f"<yogi{i}>" for i in range(vecs.shape[0])]
    tok.add_tokens(names)
    tm.resize_token_embeddings(len(tok))
    with torch.no_grad():
        tm.get_input_embeddings().weight[-len(names):] = vecs.to("cuda", dtype)

    def native(text):
        ids = tok(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.cuda()
        return tm(ids).last_hidden_state.float().cpu()

    for label, comfy_text, native_text in (
            ("empty prompt", "", ""),
            ("negative prompt + TI embedding", TEXT_NEG + ", embedding:NEG_EMBED_STABLE_YOGI_V3",
             TEXT_NEG + ", " + " ".join(names))):
        with torch.inference_mode():
            ref = bench(lambda t=comfy_text: clip.encode_from_tokens(clip.tokenize(t)), warmup=1, iters=5)
            nat = bench(lambda t=native_text: native(t), warmup=1, iters=5)
        rows.append({"component": f"CLIP text ({label})", "impl": "comfy CLIPTextEncode", "dtype": str(dtype),
                     **strip(ref)})
        rows.append({"component": f"CLIP text ({label})", "impl": "transformers CLIPTextModel", **strip(nat),
                     "missing": len(missing), "unexpected": len(unexpected),
                     **close(ref["out"], nat["out"])})
    return rows


def c_clip_vision(ctx: Ctx) -> list[dict]:
    """CLIP-ViT-H image encoder (IP-Adapter input): ComfyUI clip_vision.encode_image penultimate hidden states
    vs transformers CLIPVisionModelWithProjection on the same preprocessed pixels."""
    import comfy.clip_model
    import comfy.clip_vision
    import torch
    from safetensors.torch import load_file
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    path = f"{COMFY}/models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
    cv = comfy.clip_vision.load(path)
    img = torch.rand(6, 1024, 1024, 3, generator=ctx.g)  # six style slots, 1024² like ImageResize+ makes them
    with torch.inference_mode():
        ref = bench(lambda: cv.encode_image(img)["penultimate_hidden_states"], warmup=1, iters=5)
        cfg = CLIPVisionConfig(hidden_size=1280, intermediate_size=5120, num_hidden_layers=32, num_attention_heads=16,
                               image_size=224, patch_size=14, projection_dim=1024, hidden_act="gelu")
        hm = CLIPVisionModelWithProjection(cfg)
        missing, unexpected = hm.load_state_dict(load_file(path), strict=False)
        dtype = cv.dtype if hasattr(cv, "dtype") else next(cv.model.parameters()).dtype
        hm = hm.to("cuda", dtype).eval()

        def native():
            px = comfy.clip_model.clip_preprocess(img.cuda(), size=224).to(dtype)  # 15 lines of plain torch
            return hm(pixel_values=px, output_hidden_states=True).hidden_states[-2].float().cpu()

        nat = bench(native, warmup=1, iters=5)
        hm = hm.float()
        px32 = comfy.clip_model.clip_preprocess(img.cuda(), size=224)
        ref32 = hm(pixel_values=px32, output_hidden_states=True).hidden_states[-2].cpu()
    floor = {"comfy_vs_fp32": close(ref32, ref["out"].float()), "transformers_vs_fp32": close(ref32, nat["out"])}
    return [{"component": "CLIP vision ViT-H (6 images)", "impl": "comfy clip_vision", "dtype": str(dtype),
             **strip(ref), "floor": floor},
            {"component": "CLIP vision ViT-H (6 images)", "impl": "transformers CLIPVisionModelWithProjection",
             **strip(nat), "missing": len(missing), "unexpected": len(unexpected),
             **close(ref["out"].float(), nat["out"])}]


def c_controlnet(ctx: Ctx) -> list[dict]:
    """ControlNet v1.1 (scribble) forward on 2×16 frames: comfy cldm.ControlNet vs diffusers ControlNetModel."""
    import comfy.controlnet
    import torch
    from diffusers import ControlNetModel
    from diffusers.loaders.single_file_utils import convert_controlnet_checkpoint

    path = f"{COMFY}/models/controlnet/control_v11p_sd15_scribble.pth"
    cn = comfy.controlnet.load_controlnet(path)
    ctx.mm.load_models_gpu([cn.control_model_wrapped])
    cm = cn.control_model
    dtype = next(cm.parameters()).dtype
    g = ctx.g
    x = torch.randn(2 * FRAMES, 4, LH, LW, generator=g).to("cuda", dtype)
    t = torch.full((2 * FRAMES,), 799.0, device="cuda")
    c = torch.randn(2 * FRAMES, 77, 768, generator=g).to("cuda", dtype)
    hint = torch.rand(2 * FRAMES, 3, H, W, generator=g).to("cuda", dtype)
    with torch.inference_mode():
        ref = bench(lambda: cm(x=x, hint=hint, timesteps=t, context=c))
        sd = {k: v for k, v in cm.state_dict().items()}
        dcn = ControlNetModel(cross_attention_dim=768)
        conv = convert_controlnet_checkpoint({"control_model." + k: v for k, v in sd.items()}, dcn.config)
        missing, unexpected = dcn.load_state_dict(conv, strict=False)
        dcn = dcn.to("cuda", dtype).eval()
        xformers_on(dcn)
        nat = bench(lambda: dcn(x, t, encoder_hidden_states=c, controlnet_cond=hint, return_dict=False))
    r_flat = list(ref["out"]["output"]) + list(ref["out"]["middle"])  # 12 down residuals + mid, diffusers' order
    n_down, n_mid = nat["out"]
    n_flat = list(n_down) + [n_mid]
    worst = {"max_abs": 0.0, "psnr": float("inf")}
    if len(r_flat) == len(n_flat):
        for a, b in zip(r_flat, n_flat, strict=True):
            cc = close(a, b)
            worst = {"max_abs": max(worst["max_abs"], cc["max_abs"]), "psnr": min(worst["psnr"], cc["psnr"])}
    return [{"component": "ControlNet forward", "impl": "comfy cldm (xformers)", "dtype": str(dtype),
             **strip(ref), "n_residuals": len(r_flat)},
            {"component": "ControlNet forward", "impl": "diffusers ControlNetModel (xformers)", **strip(nat),
             "missing": len(missing), "unexpected": len(unexpected), "n_residuals": len(n_flat),
             "worst_residual": worst}]


def sigma_schedule_native(steps: int):
    """ADE's 'lcm avg(sqrt_linear,linear)' model sampling + ComfyUI's sgm_uniform, in plain torch.
    Returns (sigmas[steps+1], timestep_fn, the 50-entry sigma table)."""
    import torch

    def sigmas_for(beta_schedule):
        if beta_schedule == "linear":
            betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
        else:  # sqrt_linear
            betas = torch.linspace(0.00085, 0.012, 1000, dtype=torch.float64)
        ac = torch.cumprod(1.0 - betas, dim=0)
        s = (((1 - ac) / ac) ** 0.5).float()
        # LCM distilled: 50 of the 1000 sigmas, every 20th from the top
        return torch.stack([s[999 - x * 20] for x in range(50)]).flip(0)

    sig = (sigmas_for("linear") + sigmas_for("sqrt_linear")) / 2
    log_s = sig.log()

    def timestep(sigma):
        d = sigma.log().reshape(-1) - log_s[:, None]
        return (d.abs().argmin(dim=0) * 20 + 19).float().reshape(sigma.shape)

    def sigma_of(t):
        tt = torch.clamp((t.float() - 19) / 20, min=0, max=len(sig) - 1)
        lo, hi, w = tt.floor().long(), tt.ceil().long(), tt.frac()
        return ((1 - w) * log_s[lo] + w * log_s[hi]).exp()

    start, end = timestep(sig[-1:]), timestep(sig[:1])
    ts = torch.linspace(float(start), float(end), steps + 1)[:-1]
    sigmas = torch.cat([sigma_of(t.reshape(1)) for t in ts] + [torch.zeros(1)])
    return sigmas, timestep, sig


def c_sampler(ctx: Ctx) -> list[dict]:
    """The LCM sampling loop: ComfyUI KSampler (lcm / sgm_uniform, cfg 1.5, ADE's LCM sigma schedule, no
    motion / IPA / ControlNet) vs a 30-line native loop over the same UNet module, and vs the native loop
    over the diffusers UNet. Same seed, same initial noise draw (CPU generator, like comfy.sample)."""
    import sys

    import torch

    from tflab import pipeline

    steps, n, seed = 6, 8, 7
    utils_model = next(m for k, m in sys.modules.items() if k.endswith("animatediff.utils_model"))
    BS = utils_model.BetaSchedules
    model = ctx.model.clone()
    ms = BS._to_model_sampling(BS.LCM_AVG_LINEAR_SQRT_LINEAR, model.model.model_type)
    model.add_object_patch("model_sampling", ms)
    pos = pipeline.node("CLIPTextEncode", text="", clip=ctx.clip_lora)[0]
    neg = pipeline.node("CLIPTextEncode", text=TEXT_NEG, clip=ctx.clip_lora)[0]
    latent = {"samples": torch.zeros(n, 4, LH, LW)}
    cfg = pipeline.CFG

    with torch.inference_mode():
        ref = bench(lambda: pipeline.node("KSampler", model=model, seed=seed, steps=steps, cfg=cfg,
                                          sampler_name="lcm", scheduler="sgm_uniform", positive=pos,
                                          negative=neg, latent_image=latent, denoise=1.0)[0]["samples"],
                    warmup=1, iters=3)
        comfy_sigmas = ms.sigmas.cpu()  # the 50 distilled sigmas, averaged
        sigmas, timestep, table = sigma_schedule_native(steps)
        cu, dtype = ctx.comfy_unet(model)
        c_pos = pos[0][0].to("cuda", dtype).expand(n, -1, -1)
        c_neg = neg[0][0].to("cuda", dtype).expand(n, -1, -1)
        ctx_batch = torch.cat([c_pos, c_neg])

        def loop(unet_call):
            noise = torch.randn(latent["samples"].size(), generator=torch.manual_seed(seed), device="cpu")
            sig = sigmas.cuda()
            x = noise.cuda() * torch.sqrt(1.0 + sig[0] ** 2)  # max_denoise noise scaling (latent is zeros)
            gen = torch.Generator(device="cuda").manual_seed(seed)
            for i in range(steps):
                s = sig[i]
                t = timestep(s.cpu().reshape(1)).cuda().expand(2 * n)
                xin = (x / torch.sqrt(s ** 2 + 1)).to(dtype)
                eps = unet_call(torch.cat([xin, xin]), t, ctx_batch).float()
                xx = torch.cat([x, x])
                x0 = xx - eps * s
                ts = timestep(s.cpu().reshape(1)).cuda() * 10.0
                c_skip = 0.25 / (ts ** 2 + 0.25)
                c_out = ts / (ts ** 2 + 0.25) ** 0.5
                den = c_out * x0 + c_skip * xx
                d_pos, d_neg = den[:n], den[n:]
                x = d_neg + (d_pos - d_neg) * cfg
                if sig[i + 1] > 0:
                    x = x + torch.randn(x.size(), generator=gen, device="cuda") * sig[i + 1]
            return (x / 0.18215).cpu()

        nat_comfy_unet = bench(lambda: loop(lambda a, t, c: cu(a, t, context=c)), warmup=1, iters=3)
        du = getattr(ctx, "d_unet", None)
        rows = []
        if du is not None:
            cu_sd = {k: v for k, v in cu.state_dict().items()}
            du, _ = diffusers_unet_from_ldm(cu_sd, dtype, prefix="")
            xformers_on(du)
            nat_diff = bench(lambda: loop(lambda a, t, c: du(a, t, encoder_hidden_states=c).sample),
                             warmup=1, iters=3)
            rows.append({"component": "LCM loop 8×768×448, 6 steps", "impl": "native loop + diffusers UNet (xformers)",
                         **strip(nat_diff), **close(ref["out"], nat_diff["out"])})
    import comfy.samplers

    comfy_steps = comfy.samplers.calculate_sigmas(ms, "sgm_uniform", steps)
    return [{"component": "LCM loop 8×768×448, 6 steps", "impl": "comfy KSampler", **strip(ref),
             "sigma_table_vs_native": close(comfy_sigmas.float(), table.float()),
             "step_sigmas_vs_native": close(comfy_steps.float(), sigmas.float()),
             "sigmas_comfy": [round(float(s), 5) for s in comfy_steps]},
            {"component": "LCM loop 8×768×448, 6 steps", "impl": "native loop + comfy UNet module",
             **strip(nat_comfy_unet), **close(ref["out"], nat_comfy_unet["out"]),
             "sigmas_native": [round(float(s), 5) for s in sigmas]}] + rows


def _per_frame_norm_cls():
    import torch

    class PerFrameNorm(torch.nn.Module):
        """GroupNorm applied per frame to diffusers' (b, c, f, h, w) motion-module input, as AnimateDiff does."""

        def __init__(self, gn):
            super().__init__()
            self.gn = gn

        def forward(self, x):
            b, c, f, h, w = x.shape
            y = self.gn(x.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w))
            return y.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4)

    return PerFrameNorm


def c_motion(ctx: Ctx) -> list[dict]:
    """AnimateLCM motion module: ADE's VanillaTemporalModule vs diffusers AnimateDiffTransformer3D (MotionAdapter
    loaded through diffusers' own AnimateDiff key conversion), first down-block module, 2×16 frames at 1/8 res."""
    import torch
    from diffusers import MotionAdapter
    from diffusers.loaders.single_file_utils import convert_animatediff_checkpoint_to_diffusers

    from tflab import pipeline

    mmp = pipeline.node("ADE_LoadAnimateDiffModel", model_name=pipeline.MOTION_MODEL)[0]
    ade = mmp.model
    ckpt = torch.load(f"{COMFY}/models/animatediff_models/{pipeline.MOTION_MODEL}", map_location="cpu",
                      weights_only=False)
    ckpt = ckpt.get("state_dict", ckpt)
    ad = MotionAdapter()
    missing, unexpected = ad.load_state_dict(convert_animatediff_checkpoint_to_diffusers(ckpt), strict=False)
    rows = []
    for blk, ch, sc in (("down_blocks", 320, 1), ("mid_block", 1280, 8)):
        a_mod = ade.down_blocks[0].motion_modules[0] if blk == "down_blocks" else ade.mid_block.motion_modules[0]
        d_mod = ad.down_blocks[0].motion_modules[0] if blk == "down_blocks" else ad.mid_block.motion_modules[0]
        dtype = torch.float16
        a_mod.set_video_length(FRAMES, FRAMES)
        x = torch.randn(2 * FRAMES, ch, LH // sc, LW // sc, generator=ctx.g).to("cuda", dtype)
        with torch.inference_mode():
            ref32 = a_mod.to("cuda", torch.float32)(x.float())  # fp32 floor first, then the fp16 runs
            a_mod = a_mod.to("cuda", dtype)
            d_mod = d_mod.to("cuda", dtype).eval()
            ref = bench(lambda m=a_mod, x=x: m(x))
            nat = bench(lambda m=d_mod, x=x: m(x, num_frames=FRAMES))
            nat32 = d_mod.to("cuda", torch.float32)(x.float(), num_frames=FRAMES)  # fp32 vs fp32: structure only
            d_mod.to(dtype)
            # diffusers' converter drops the checkpoint's stored `pos_encoder.pe` and recomputes it; copy ADE's
            # (= the checkpoint's) buffer in and re-run in fp32 to see whether that is the whole difference
            a_pe = a_mod.temporal_transformer.transformer_blocks[0].attention_blocks[0].pos_encoder.pe
            d_pe = d_mod.transformer_blocks[0].pos_embed.pe
            pe_diff = close(a_pe[:, :d_pe.shape[1]].float(), d_pe.float())
            d_mod.to(torch.float32)
            for blk_ in d_mod.transformer_blocks:
                blk_.pos_embed.pe = a_pe[:, :blk_.pos_embed.pe.shape[1]].float().clone()
            nat32_pe = d_mod(x.float(), num_frames=FRAMES)
            # hypothesis 2: diffusers GroupNorms the 5-D (b, c, f, h, w) tensor = stats across all frames;
            # ADE (and the original AnimateDiff) norm each frame on its own. Swap in a per-frame norm.
            gn = d_mod.norm
            d_mod.norm = _per_frame_norm_cls()(gn)
            nat32_pf = d_mod(x.float(), num_frames=FRAMES)
            d_mod.norm = gn
            d_mod.to(dtype)
        floor = {"ade_vs_fp32": close(ref32, ref["out"]), "diffusers_vs_ade_fp32": close(ref32, nat["out"]),
                 "diffusers_fp32_vs_ade_fp32": close(ref32, nat32), "pe_ckpt_vs_recomputed": pe_diff,
                 "pe_shapes": [list(a_pe.shape), list(d_pe.shape)],
                 "diffusers_fp32_ckpt_pe_vs_ade_fp32": close(ref32, nat32_pe),
                 "diffusers_fp32_per_frame_norm_vs_ade_fp32": close(ref32, nat32_pf)}
        rows += [{"component": f"motion module ({blk}[0], {ch} ch)", "impl": "ADE VanillaTemporalModule",
                  **strip(ref), "floor": floor},
                 {"component": f"motion module ({blk}[0], {ch} ch)", "impl": "diffusers AnimateDiffTransformer3D",
                  **strip(nat), "missing": len(missing), "unexpected": len(unexpected),
                  "missing_sample": list(missing)[:6], **close(ref["out"], nat["out"])}]
    return rows


def c_rife(ctx: Ctx) -> list[dict]:
    """RIFE ×3 on 25 frames at 768×448: the node vs the same IFNet called in a plain 15-line loop."""
    import sys

    import torch

    from tflab import pipeline

    frames = torch.rand(25, H, W, 3, generator=ctx.g)
    with torch.inference_mode():
        ref = bench(lambda: pipeline.node("RIFE VFI", ckpt_name="rife47.pth", frames=frames,
                                          clear_cache_after_n_frames=36, multiplier=3, fast_mode=True,
                                          ensemble=True, scale_factor=1, **pipeline.RIFE_OPTS)[0],
                    warmup=1, iters=3)
        arch = next(m for k, m in sys.modules.items() if k.endswith("vfi_models.rife.rife_arch"))
        net = arch.IFNet(arch_ver="4.7")
        net.load_state_dict(torch.load(f"{COMFY}/custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife/rife47.pth",
                                       weights_only=False))
        net = net.eval().cuda()

        def native():
            f = frames.movedim(-1, 1).cuda()
            out = [f[:1]]
            for i in range(f.shape[0] - 1):
                a, b = f[i:i + 1], f[i + 1:i + 2]
                for k in (1, 2):  # positional call exactly as the node makes it (fast_mode → `training`)
                    out.append(net(a, b, torch.full((1, 1, 1, 1), k / 3, device="cuda"), [8, 4, 2, 1], True,
                                   True).clamp(0, 1))
                out.append(b)
            return torch.cat(out).movedim(1, -1).cpu()

        nat = bench(native, warmup=1, iters=3)
        again = pipeline.node("RIFE VFI", ckpt_name="rife47.pth", frames=frames, clear_cache_after_n_frames=36,
                              multiplier=3, fast_mode=True, ensemble=True, scale_factor=1, **pipeline.RIFE_OPTS)[0]
        n2 = native()
    floor = {"node_vs_node": close(ref["out"], again, peak=1.0), "native_vs_native": close(nat["out"], n2, peak=1.0)}
    return [{"component": "RIFE ×3, 25 frames 768×448", "impl": "Frame-Interpolation node", **strip(ref),
             "floor": floor},
            {"component": "RIFE ×3, 25 frames 768×448", "impl": "IFNet + plain loop", **strip(nat),
             **close(ref["out"], nat["out"], peak=1.0)}]


def c_preproc(ctx: Ctx) -> list[dict]:
    """Preprocessors: AIO_Preprocessor node vs calling the custom_controlnet_aux detector directly, and the
    DepthAnythingV2 load cost the node pays on every render (it re-reads the 1.3 GB weights each call)."""
    import numpy as np
    import torch
    from PIL import Image

    from tflab import pipeline

    img = Image.open("/root/test_inputs/person.jpg")  # a photo (the old q1 temple photo was removed)
    arr = np.asarray(img.convert("RGB").resize((W, H)), dtype=np.float32) / 255
    frames = torch.from_numpy(arr)[None].repeat(8, 1, 1, 1)
    rows = []
    for pp in ("DepthAnythingV2Preprocessor", "Scribble_XDoG_Preprocessor", "AnyLineArtPreprocessor_aux"):
        with torch.inference_mode():
            ref = bench(lambda pp=pp: pipeline.node("AIO_Preprocessor", preprocessor=pp, resolution=H,
                                                    image=frames)[0], warmup=1, iters=3)
        rows.append({"component": f"preprocessor {pp} (8 frames)", "impl": "AIO_Preprocessor node", **strip(ref)})
    from custom_controlnet_aux.depth_anything_v2 import DepthAnythingV2Detector

    t0 = time.perf_counter()
    det = DepthAnythingV2Detector.from_pretrained(filename="depth_anything_v2_vitl.pth").to("cuda")
    sync()
    t_load = time.perf_counter() - t0

    def native():
        out = [det(np.asarray(f * 255., dtype=np.uint8), output_type="np", detect_resolution=H, max_depth=1)
               for f in frames]
        return torch.from_numpy(np.stack(out).astype(np.float32) / 255)

    with torch.inference_mode():
        nat = bench(native, warmup=1, iters=3)
        ref = pipeline.node("AIO_Preprocessor", preprocessor="DepthAnythingV2Preprocessor", resolution=H,
                            image=frames)[0]
    rows.append({"component": "preprocessor DepthAnythingV2Preprocessor (8 frames)",
                 "impl": "custom_controlnet_aux detector, loaded once", **strip(nat), "load_s": round(t_load, 2),
                 **close(ref, nat["out"], peak=1.0)})
    return rows


def c_encode(ctx: Ctx) -> list[dict]:
    """h264 encode of 72 frames 768×448 (crf 19): VHS_VideoCombine vs piping the same bytes into ffmpeg directly."""
    import subprocess
    import sys

    import numpy as np
    import torch

    from tflab import pipeline
    from tflab.compare import decode_video

    frames = torch.rand(72, H, W, 3, generator=ctx.g)
    settings = {"format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": 19, "save_metadata": False,
                "trim_to_audio": False}
    ref = bench(lambda: pipeline.save_video(frames, 24.000000000000004, "native_probe/enc", settings),
                warmup=1, iters=3)
    vhs_utils = next(m for k, m in sys.modules.items() if k.endswith("videohelpersuite.utils"))
    ffmpeg = vhs_utils.ffmpeg_path
    out = Path("/tmp/native_enc.mp4")

    def native():
        raw = (frames.clamp(0, 1) * 255).to(torch.uint8).numpy().tobytes()  # VHS truncates, it doesn't round
        out.unlink(missing_ok=True)
        subprocess.run([ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                        "-r", "24.000000000000004", "-i", "-", "-n", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "19", "-vf", "colorspace=all=bt709:iall=bt601-6-625:fast=1", "-colorspace", "1",
                        "-color_primaries", "1", "-color_trc", "1", str(out)], input=raw, check=True)
        return out

    nat = bench(native, warmup=1, iters=3)
    a = decode_video(Path(ref["out"]).read_bytes()).astype(np.float32)
    b = decode_video(out.read_bytes()).astype(np.float32)
    return [{"component": "h264 encode 72×768×448", "impl": "VHS_VideoCombine", **strip(ref), "ffmpeg": ffmpeg},
            {"component": "h264 encode 72×768×448", "impl": "ffmpeg subprocess", **strip(nat),
             "frames": [len(a), len(b)], **(close(torch.from_numpy(a), torch.from_numpy(b), peak=255.0)
                                             if a.shape == b.shape else {"shape_mismatch": [a.shape, b.shape]})}]


def c_leaf(ctx: Ctx) -> list[dict]:
    """Phase 1 gate: every `tflab/leaf.py` function vs the node it was copied from, on the test inputs and on
    every branch TextureFlow can take (resize methods, media types, band modes, cluster counts, the five
    preprocessors, both ESRGAN paths, the encode formats). Each row must be `identical` (RIFE: within the
    node's own run-to-run floor)."""
    import shutil

    import numpy as np
    import torch

    from tflab import leaf, pipeline
    from tflab.compare import decode_video

    node = pipeline.node
    ti = Path("/root/test_inputs")
    rows = []

    def row(name, a, b, peak=1.0):
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape:
            r = close(a.float(), b.float(), peak=peak)
        else:
            r = {"identical": False, "shapes": [list(getattr(a, "shape", [])), list(getattr(b, "shape", []))]}
        rows.append({"component": f"leaf {name}", **r})
        print(f"[leaf] {name}: {r}", flush=True)

    with torch.inference_mode():
        # 2. style images: one, three, six (the staged folder the pipeline used to build)
        styles = sorted(str(p) for p in (ti / "style_images").iterdir() if p.suffix in (".jpg", ".jpeg", ".png"))
        for n in (1, 3, 6):
            d = Path(f"/tmp/leaf_styles_{n}")
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir()
            for i, p in enumerate(styles[:n]):
                shutil.copy(p, d / f"{i:06d}_{Path(p).name}")
            ref = node("LoadRandomImage", folder=str(d), n_images=-1, seed=7, sort=True, loop_sequence=False)[0]
            row(f"load_styles n={n}", ref, leaf.load_styles([str(d / f) for f in sorted(p.name for p in d.iterdir())]))
        img = node("LoadRandomImage", folder=str(Path("/tmp/leaf_styles_3")), n_images=-1, seed=0, sort=True,
                   loop_sequence=False)[0]
        wide = leaf.load_media(str(ti / "wide.png"), 0, 8.0, 1280)[0]
        # resize: every method, the multiples the pipeline uses, odd target sizes
        for src_name, src in (("styles", img), ("wide", wide)):
            for method in ("stretch", "keep proportion", "fill / crop", "pad"):
                for (w, h, mult) in ((1024, 1024, 8), (768, 448, 8), (500, 333, 8), (1920, 1920, 2), (333, 517, 0)):
                    ref = node("ImageResize+", image=src, width=w, height=h, interpolation="lanczos", method=method,
                               condition="always", multiple_of=mult)
                    nat = leaf.resize(src, w, h, method, mult)
                    row(f"resize {src_name} {method} {w}x{h}/{mult}", ref[0], nat[0])
                    if tuple(ref[1:]) != tuple(nat[1:]):
                        rows.append({"component": f"leaf resize size {src_name} {method} {w}x{h}", "identical": False,
                                     "sizes": [list(ref[1:]), list(nat[1:])]})
        # 3 / 5. media: gifs, videos, images; the pipeline's caps / rates
        for f in ("animations/color_canny.gif", "animations/scribble.gif", "control.mp4", "mask.mp4", "person.jpg",
                  "mask.png", "regions.png", "shape.png", "wide.png"):
            for cap in (0, 30):
                ref = node("Eden_AllMediaLoader", path=str(ti / f), image_load_cap=cap, force_rate=pipeline.FPS,
                           max_res=1280, sort="None")
                nat = leaf.load_media(str(ti / f), cap, pipeline.FPS, 1280)
                row(f"load_media {f} cap={cap}", ref[0], nat[0])
                if ref[3] != nat[1]:
                    rows.append({"component": f"leaf load_media count {f}", "identical": False,
                                 "counts": [ref[3], nat[1]]})
        # 4. bands: every mode, 1–6 colours, frame counts that do / don't divide by the colour count
        modes = ["concentric_circles_inwards", "concentric_circles_outwards", "concentric_rectangles_inwards",
                 "concentric_rectangles_outwards", "rotating_segments_clockwise", "rotating_segments_counter_clockwise",
                 "pushing_segments_clockwise", "pushing_segments_counter_clockwise", "vertical_stripes_left",
                 "vertical_stripes_right", "horizontal_stripes_up", "horizontal_stripes_down"]
        bands = {}
        for mode in modes:
            for n, frames in ((1, 5), (3, 24), (5, 17), (6, 40)):
                ref = node("Animation_RGB_Mask", total_frames=frames, num_colors=n,
                           bands_visible_per_frame=pipeline.BANDS_VISIBLE, angle=0, mode=mode, width=200, height=120)[0]
                nat = leaf.rgb_bands(frames, n, pipeline.BANDS_VISIBLE, mode, 200, 120)
                row(f"rgb_bands {mode} n={n} f={frames}", ref, nat)
                bands[(mode, n)] = nat
        # k-means masks: on bands (the default mapping) and on GIF frames (map_shape_input_to_ip_masks)
        gif = leaf.resize(leaf.load_media(str(ti / "animations/color_canny.gif"), 40, pipeline.FPS, 1280)[0],
                          384, 256, "fill / crop", 8)[0]
        for name, src, n in (("bands circles n=1", bands[("concentric_circles_inwards", 1)], 1),
                             ("bands circles n=3", bands[("concentric_circles_inwards", 3)], 3),
                             ("bands stripes n=5", bands[("vertical_stripes_left", 5)], 5),
                             ("bands segments n=6", bands[("rotating_segments_clockwise", 6)], 6),
                             ("gif n=2", gif, 2), ("gif n=4", gif, 4), ("gif n=6", gif, 6)):
            ref = node("MaskFromRGB_KMeans", image=src, n_color_clusters=n, softness=pipeline.KMEANS_SOFTNESS,
                       equalize_areas=0)
            nat = leaf.kmeans_masks(src, n, pipeline.KMEANS_SOFTNESS)
            again = node("MaskFromRGB_KMeans", image=src, n_color_clusters=n, softness=pipeline.KMEANS_SOFTNESS,
                         equalize_areas=0)
            for i in range(9):  # leaf's k-means is deterministic on purpose: expect the node's floor, not identity
                row(f"kmeans_masks {name} out{i}", ref[i], nat[i])
            row(f"kmeans_masks {name} node vs node (floor)", torch.stack(ref), torch.stack(again))
            row(f"kmeans_masks {name} leaf vs leaf", torch.stack(nat),
                torch.stack(leaf.kmeans_masks(src, n, pipeline.KMEANS_SOFTNESS)))
            row(f"mask_to_image {name}", node("MaskToImage", mask=ref[8])[0], leaf.mask_to_image(nat[8]))
        # 5. diffusion mask chain
        for f in ("mask.png", "mask.mp4"):
            frames = leaf.resize(leaf.load_media(str(ti / f), 24, pipeline.FPS, 1280)[0], 768, 448, "stretch", 0)[0]
            m_ref = node("ImageToMask", image=frames, channel="red")[0]
            row(f"image_to_mask {f}", m_ref, frames[:, :, :, 0])
            g_ref = node("GrowMask", mask=m_ref, expand=3, tapered_corners=True)[0]
            g_nat = leaf.grow_mask(m_ref, 3, True)
            row(f"grow_mask {f}", g_ref, g_nat)
            row(f"mask_blur {f}", node("MaskBlur+", mask=g_ref, amount=9, device="gpu")[0], leaf.mask_blur(g_nat, 9))
        # 8. preprocessors at the pipeline's resolution = min side of the fitted control input
        person = leaf.resize(leaf.load_media(str(ti / "person.jpg"), 0, pipeline.FPS, 1280)[0].repeat(2, 1, 1, 1),
                             768, 448, "fill / crop", 8)[0]
        for name, frames in (("person", person), ("gif", gif[:3])):
            res = int(min(frames.shape[1], frames.shape[2]))
            for pp in pipeline.CONTROLNETS:
                ref = node("AIO_Preprocessor", preprocessor=pp, resolution=res, image=frames)[0]
                row(f"preprocess {pp} {name}", ref, leaf.preprocess(pp, frames, res, COMFY))
        # 13. ESRGAN: loaders, the graph's tiled fp32 path and the fp16 path
        small = person[:2, :256, :384].contiguous()
        for model in ("RealESRGAN_x2plus.pth", "2xNomosUni_compact_otf_medium.pth"):
            ref_m = node("UpscaleModelLoader", model_name=model)[0]
            nat_m = leaf.load_upscaler(f"{COMFY}/models/upscale_models/{model}")
            sd_r, sd_n = ref_m.model.state_dict(), nat_m.model.state_dict()
            same = sd_r.keys() == sd_n.keys() and all(torch.equal(sd_r[k], sd_n[k]) for k in sd_r)
            rows.append({"component": f"leaf load_upscaler {model}", "identical": bool(same)})
            row(f"esrgan_tiled {model}", node("ImageUpscaleWithModel", upscale_model=ref_m, image=person)[0],
                leaf.esrgan_tiled(nat_m, person))
            row(f"esrgan_fp16 {model}", leaf.esrgan_fp16(ref_m, small), leaf.esrgan_fp16(nat_m, small))
        # 14. RIFE: vs the node and vs the node's own run-to-run floor
        loop = torch.cat((gif[:6], gif[:1]))
        kw = {"clear_cache_after_n_frames": 36, "multiplier": 3, "fast_mode": True, "ensemble": True,
              "scale_factor": 1, **pipeline.RIFE_OPTS}
        ref = node("RIFE VFI", ckpt_name="rife47.pth", frames=loop, **kw)[0]
        again = node("RIFE VFI", ckpt_name="rife47.pth", frames=loop, **kw)[0]
        row("rife node vs node (floor)", ref, again)
        row("rife", ref, leaf.rife(loop, root=COMFY, ckpt_name="rife47.pth", multiplier=3, scale_factor=1,
                                   **pipeline.RIFE_OPTS))
    # 15. encode: decoded pixels of VHS's file vs leaf.encode's, per format the pipeline writes
    frames = torch.cat((person, leaf.resize(gif[:4], 768, 448, "stretch", 0)[0]))
    out = Path("/tmp/leaf_enc")
    shutil.rmtree(out, ignore_errors=True)
    from tflab.contract import OUTPUT_CODECS

    for label, settings, fps in (("h264 hq", {**OUTPUT_CODECS["h264"], "save_metadata": True}, pipeline.OUTPUT_FPS),
                                 ("hevc10 hq", {**OUTPUT_CODECS["hevc10"], "save_metadata": True}, pipeline.FPS),
                                 ("preview", pipeline.VIDEO_PREVIEW, 12)):
        (_s, files), = node("VHS_VideoCombine", images=frames, frame_rate=fps, loop_count=0,
                            filename_prefix=f"leaf_enc/{label.replace(' ', '_')}", pingpong=False, save_output=True,
                            **settings)
        ref_p = Path([f for f in files if f.endswith(".mp4")][-1])
        nat_p = leaf.encode(frames, fps, out, label.replace(" ", "_"), settings)
        a = torch.from_numpy(decode_video(ref_p.read_bytes()).astype(np.float32))
        b = torch.from_numpy(decode_video(nat_p.read_bytes()).astype(np.float32))
        row(f"encode {label} (decoded)", a, b, peak=255.0)
    return rows


def c_explore(ctx: Ctx) -> list[dict]:
    from native.explore import c_explore as run

    return run(ctx)


def c_slices_models(ctx: Ctx) -> list[dict]:
    from native.slices import c_slices_models as run

    return run(ctx)


def c_slices_sampler(ctx: Ctx) -> list[dict]:
    from native.slices import c_slices_sampler as run

    return run(ctx)


def c_slices_trace(ctx: Ctx) -> list[dict]:
    from native.slices import c_slices_trace as run

    return run(ctx)


COMPONENTS = {"explore": c_explore, "slices_trace": c_slices_trace, "leaf": c_leaf, "slices_models": c_slices_models,
              "slices_sampler": c_slices_sampler,
              "load": c_load, "unet": c_unet, "lora": c_lora, "vae": c_vae, "clip_text": c_clip_text,
              "clip_vision": c_clip_vision, "controlnet": c_controlnet, "sampler": c_sampler, "motion": c_motion,
              "rife": c_rife, "preproc": c_preproc, "encode": c_encode}


def run_all(only: str = "") -> dict:
    import torch

    t0 = time.perf_counter()
    ctx = Ctx()
    rows, errors = [], {}
    for name, fn in COMPONENTS.items():
        if only and name not in only.split(","):
            continue
        t1 = time.perf_counter()
        try:
            got = fn(ctx)
            for r in got:
                r["bench"] = name
            rows += got
            print(f"[components] {name} done in {time.perf_counter() - t1:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001 — one failing component must not lose the others
            errors[name] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}"
            print(f"[components] {name} FAILED: {errors[name]}", flush=True)
        torch.cuda.empty_cache()
    return {"gpu": torch.cuda.get_device_name(), "rows": rows, "errors": errors,
            "total_s": round(time.perf_counter() - t0, 1)}

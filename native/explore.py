"""Throwaway facts for the phase-2 port (run via components --only explore)."""


def c_explore(ctx) -> list[dict]:
    import collections

    import torch
    from safetensors.torch import load_file

    from tflab import pipeline

    out = {}
    lora = load_file(f"{ctx.pipeline.COMFY}/models/loras/{pipeline.LCM_LORA}")
    keys = sorted(lora)
    out["lora_n"] = len(keys)
    out["lora_prefixes"] = dict(collections.Counter(k.split(".")[0].split("_")[0] + "_" + k.split(".")[0].split("_")[1]
                                                    for k in keys))
    out["lora_sample"] = keys[:6] + keys[-4:]
    out["lora_suffixes"] = dict(collections.Counter(".".join(k.split(".")[1:]) for k in keys))
    out["lora_dtype"] = str(lora[keys[0]].dtype)
    out["clip_param_dtype"] = str(next(ctx.clip.cond_stage_model.parameters()).dtype)
    out["clip_lora_patches"] = len(ctx.clip_lora.patcher.patches)
    out["unet_lora_patches"] = len(ctx.model.patches)
    out["unet_dtype"] = str(ctx.model.model.get_dtype())
    out["vae_dtype"] = str(ctx.vae.vae_dtype)
    import comfy.model_management as mm
    out["lora_compute_dtype"] = str(mm.lora_compute_dtype(mm.get_torch_device()))
    out["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
    out["tf32_cudnn"] = torch.backends.cudnn.allow_tf32
    out["cudnn_benchmark"] = torch.backends.cudnn.benchmark
    out["fp16_reduced"] = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    import comfy.ldm.modules.attention as attn
    out["attention"] = attn.optimized_attention.__name__
    import sys
    um = next(m for k, m in sys.modules.items() if k.endswith("animatediff.utils_motion"))
    out["attention_mm"] = um.optimized_attention_mm.__name__
    ipa_l = pipeline.cached_node("IPAdapterUnifiedLoader", model=ctx.model, preset=pipeline.IPADAPTER_PRESET)[1]
    cv = ipa_l["clipvision"]["model"]
    out["clipvision_dtype"] = str(cv.dtype) if hasattr(cv, "dtype") else str(next(cv.model.parameters()).dtype)
    out["clipvision_type"] = type(cv.model).__name__
    out["ipa_keys"] = {k: len(v) for k, v in ipa_l["ipadapter"]["model"].items()}
    out["ipa_image_proj_sample"] = sorted(ipa_l["ipadapter"]["model"]["image_proj"])[:8]
    mmp = pipeline.node("ADE_LoadAnimateDiffModel", model_name=pipeline.MOTION_MODEL)[0]
    out["mm_info"] = mmp.model.mm_info.get_string()
    out["mm_pe_shape"] = list(mmp.model.down_blocks[0].motion_modules[0].temporal_transformer.transformer_blocks[0]
                              .attention_blocks[0].pos_encoder.pe.shape)
    out["mm_dtype"] = str(next(mmp.model.parameters()).dtype)
    ck = ctx.ckpt
    out["ckpt_prefixes"] = dict(collections.Counter(k.split(".")[0] for k in ck))
    out["ckpt_dtype"] = dict(collections.Counter(str(v.dtype) for v in ck.values()))
    cn = pipeline.node("ControlNetLoader", control_net_name="control_v11p_sd15_canny.pth")[0]
    out["cn_type"] = type(cn).__name__
    out["cn_dtype"] = str(next(cn.control_model.parameters()).dtype)
    out["cn_upscale_algorithm"] = getattr(cn, "upscale_algorithm", None)
    out["cn_compression"] = getattr(cn, "compression_ratio", None)
    print("[explore]", out, flush=True)
    return [{"component": "explore", **out}]

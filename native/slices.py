"""ComfyUI-exit phase 2 gates: the native denoiser (tflab/native) vs ComfyUI's, at the latent level.

Runs inside `native/probe.py::Probe` like the components (ComfyUI booted in-process, weights linked):

    uv run modal run --env wzrd native/probe.py::components --only slices_models   # weights, conds, VAE, IPA
    uv run modal run --env wzrd native/probe.py::components --only slices_sampler   # the latent ladder (below)

`slices_sampler` renders the same first pass through both stacks with one feature switched on per rung (plain LCM
→ img2img + diffusion mask + DifferentialDiffusion → ControlNet → motion → context windows → IP-Adapter, 1 then
3 masked slots → a q1-like full first pass) and reports max-abs / PSNR / identical of the sampled latents.
Inputs are the quick suite's own (color_canny.gif, mask.mp4, three style images) through `tflab/leaf.py`.
"""

from __future__ import annotations

import time

from native.components import Ctx, close

CN = "control_v11p_sd15_canny.pth"
STYLES = ["297334a82bfaed6d39798350cf9cf2e4.jpeg", "462f97a1c7b798a779345a7274594fcc.jpg",
          "4e53fe9f168d029d71fab6dc70c80ea1.jpg"]
inputs_cache: dict = {}


def _models(ctx: Ctx):
    if not hasattr(ctx, "native"):
        from tflab.native.render import Models

        ctx.native = Models(ctx.pipeline.COMFY)
    return ctx.native


def inputs(ctx: Ctx, n: int, w: int, h: int, n_styles: int = 3) -> dict:
    """Steps 2–5 of texture_flow on the quick suite's inputs (cached per size)."""
    key = (n, w, h, n_styles)
    if key in inputs_cache:
        return inputs_cache[key]
    from tflab import leaf

    P = ctx.pipeline
    ctrl = leaf.load_media("/root/test_inputs/animations/color_canny.gif", image_load_cap=n, force_rate=P.FPS,
                           max_res=1280)[0]
    control_fit = P.loop_to(P.resize(ctrl[:n].clone(), w, h, "fill / crop", 8)[0], n)
    hint = P.loop_to(leaf.preprocess("CannyEdgePreprocessor", control_fit, min(w, h), P.COMFY), n)
    styles = leaf.load_styles([f"/root/test_inputs/style_images/{s}" for s in STYLES[:n_styles]])
    styles = P.resize(styles, 1024, 1024, "fill / crop", 8)[0]
    style_masks = leaf.kmeans_masks(control_fit, n_styles, P.KMEANS_SOFTNESS)
    mask_frames = leaf.load_media("/root/test_inputs/mask.mp4", image_load_cap=n, force_rate=P.FPS, max_res=1280)[0]
    mask_frames = P.loop_to(P.resize(mask_frames, w, h, "stretch", 0)[0], n)
    noise_mask = leaf.mask_blur(leaf.grow_mask(mask_frames[:, :, :, 0], 3, tapered_corners=True), 9)
    out = {"control_fit": control_fit, "hint": hint, "styles": styles, "style_masks": style_masks,
           "noise_mask": noise_mask, "n": n, "w": w, "h": h}
    inputs_cache[key] = out
    return out


# ---------------------------------------------------------------------------
# weights, conditioning, VAE, CLIP vision / IP-Adapter embeds
# ---------------------------------------------------------------------------

def c_slices_models(ctx: Ctx) -> list[dict]:
    import torch
    from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint

    P = ctx.pipeline
    nm = _models(ctx)
    t0 = time.perf_counter()
    st = nm.stack("SD15/juggernaut_reborn.safetensors")
    t_load = time.perf_counter() - t0
    rows = [{"component": "native load (ckpt + LoRA + motion)", "s": round(t_load, 2)}]

    # UNet weights after the LoRA merge, bitwise
    cu, _ = ctx.comfy_unet(ctx.model)
    ref = convert_ldm_unet_checkpoint({"model.diffusion_model." + k: v for k, v in cu.state_dict().items()},
                                      st.sd.unet.config)
    nat = {k.replace(".inner.", "."): v for k, v in st.sd.unet.state_dict().items() if ".motion." not in k}
    n_same = n_diff = 0
    worst, worst_key, missing = 0.0, "", [k for k in ref if k not in nat]
    for k, v in ref.items():
        if k not in nat:
            continue
        if torch.equal(v.to(nat[k].device), nat[k]):
            n_same += 1
        else:
            n_diff += 1
            d = float((v.float().to(nat[k].device) - nat[k].float()).abs().max())
            if d > worst:
                worst, worst_key = d, k
    rows.append({"component": "UNet weights after LoRA", "identical": n_same, "different": n_diff,
                 "worst_max_abs": worst, "worst_key": worst_key, "missing": missing[:5]})

    # text conditioning
    clip = ctx.clip_lora
    for label, text in (("empty", ""), ("negative", P.NEGATIVE_PROMPT),
                        ("negative + yogi", P.NEGATIVE_PROMPT + ", embedding:NEG_EMBED_STABLE_YOGI_V3")):
        with torch.inference_mode():
            r = P.node("CLIPTextEncode", text=text, clip=clip)[0][0][0]
            n = st.sd.text(text)
        rows.append({"component": f"CLIP text ({label})", **close(r, n)})

    # VAE encode / decode (one chunk on both sides)
    inp = inputs(ctx, 8, 512, 384)
    with torch.inference_mode():
        r_enc = P.node("VAEEncode", pixels=inp["control_fit"], vae=ctx.vae)[0]["samples"]
        st.sd.vae.batch = 64
        n_enc = st.sd.vae.encode(inp["control_fit"])
        rows.append({"component": "VAE encode 8×512×384", "dtype": str(st.sd.vae.dtype), **close(r_enc, n_enc)})
        lat = torch.randn(8, 4, 48, 64, generator=torch.Generator().manual_seed(3))
        r_dec = P.node("VAEDecode", samples={"samples": lat}, vae=ctx.vae)[0]
        n_dec = st.sd.vae.decode(lat)
        rows.append({"component": "VAE decode 8×512×384", **close(r_dec, n_dec, peak=1.0)})

    # CLIP vision penultimate + IP-Adapter embeds (the cond / uncond the patch carries)
    ipa = nm.ipadapter()
    with torch.inference_mode():
        model, ipadapter = P.cached_node("IPAdapterUnifiedLoader", model=ctx.model, preset=P.IPADAPTER_PRESET)
        cv = ipadapter["clipvision"]["model"]
        import comfy.clip_model

        img = inp["styles"][0:1]
        px = comfy.clip_model.clip_preprocess(img.to(ctx.dev), size=224).float()
        r_pen = cv.model(pixel_values=px, intermediate_output=-2)[1]
        from tflab.native.ipadapter import clip_preprocess

        n_px = clip_preprocess(img.to(ctx.dev), size=224).float()
        rows.append({"component": "CLIP preprocess", **close(px, n_px)})
        n_pen = ipa.clip_vision(n_px)
        rows.append({"component": "CLIP vision penultimate", **close(r_pen, n_pen)})
        patched = P.node("IPAdapterAdvanced", model=model, ipadapter=ipadapter, image=img, weight=P.IPADAPTER_WEIGHT,
                         weight_type="linear", combine_embeds="concat", start_at=0, end_at=1,
                         embeds_scaling="V only", attn_mask=inp["style_masks"][0])[0]
        rep = patched.model_options["transformer_options"]["patches_replace"]["attn2"][("input", 1)]
        kw = rep.kwargs[0]
        n_cond, n_uncond = ipa.embeds(img)
        rows.append({"component": "IPA cond embeds", "dtype": str(kw["cond"].dtype), **close(kw["cond"], n_cond)})
        rows.append({"component": "IPA uncond embeds", **close(kw["uncond"], n_uncond)})
        rows.append({"component": "IPA mask", **close(kw["mask"], inp["style_masks"][0].to(ctx.dev, torch.float16))})
        for key in ("1_to_k_ip", "31_to_v_ip"):
            r_w = kw["ipadapter"].ip_layers.to_kvs[key].weight
            rows.append({"component": f"IPA {key}", **close(r_w, ipa.to_kvs[key].weight)})
    return rows


# ---------------------------------------------------------------------------
# the latent ladder
# ---------------------------------------------------------------------------

BASE = {"n": 8, "w": 512, "h": 384, "steps": 4, "seed": 7, "cfg": 1.5, "denoise": 1.0, "mask": False,
        "control": False, "motion": False, "ipa": 0, "motion_scale": 1.15, "cn_strength": 0.5, "cn_end": 0.6}
LADDER = [
    ("2a plain LCM, cfg 1.5", {}),
    ("2a plain LCM, cfg 1", {"cfg": 1.0}),
    ("2b img2img 0.6 + mask + DD", {"denoise": 0.6, "mask": True}),
    ("2b full denoise + mask (empty latent inside)", {"mask": True}),
    ("2c + ControlNet 0.5, end 0.6", {"denoise": 0.6, "mask": True, "control": True}),
    ("2d + motion, 16 frames", {"n": 16, "denoise": 0.6, "mask": True, "control": True, "motion": True}),
    ("2e + context windows, 24 frames", {"n": 24, "denoise": 0.6, "mask": True, "control": True, "motion": True}),
    ("2f IPA 1 slot (masked), 8 frames", {"ipa": 1}),
    ("2f IPA 3 slots + windows, 24 frames", {"n": 24, "ipa": 3, "motion": True}),
    ("full q1-like (48 f, 640×480, 8 steps, cfg 1)", {"n": 48, "w": 640, "h": 480, "steps": 8, "cfg": 1.0,
                                                     "denoise": 0.8, "mask": True, "control": True, "motion": True,
                                                     "ipa": 3, "cn_strength": 0.45}),
]


def comfy_latent(ctx: Ctx, inp: dict, c: dict, trace: list | None = None, ip_trace: list | None = None):
    import torch

    P = ctx.pipeline
    node = P.node
    model, clip = ctx.model, ctx.clip_lora
    with torch.inference_mode():
        pos = node("CLIPTextEncode", text="", clip=clip)[0]
        neg = node("CLIPTextEncode", text=P.NEGATIVE_PROMPT, clip=clip)[0]
        if c["ipa"]:
            model, ipadapter = P.cached_node("IPAdapterUnifiedLoader", model=model, preset=P.IPADAPTER_PRESET)
            for i in range(c["ipa"]):
                model = node("IPAdapterAdvanced", model=model, ipadapter=ipadapter, image=inp["styles"][i:i + 1],
                             weight=P.IPADAPTER_WEIGHT, weight_type="linear", combine_embeds="concat", start_at=0,
                             end_at=1, embeds_scaling="V only", attn_mask=inp["style_masks"][i])[0]
            if ip_trace is not None:
                for rep in model.model_options["transformer_options"]["patches_replace"]["attn2"].values():
                    def rec(cb, key):
                        def f(out, q, k, v, extra_options, **kwargs):
                            r = cb(out, q, k, v, extra_options, **kwargs)
                            ip_trace.append((key, q.cpu(), r.cpu() if hasattr(r, "cpu") else r,
                                             list(extra_options["original_shape"]), extra_options["cond_or_uncond"],
                                             extra_options["n_heads"]))
                            return r
                        return f
                    rep.callback = [rec(cb, kw["module_key"]) for cb, kw in zip(rep.callback, rep.kwargs, strict=True)]
        if c["control"]:
            cn = P.cached_node("ControlNetLoader", control_net_name=CN)[0]
            pos, neg = node("ACN_AdvancedControlNetApply_v2", positive=pos, negative=neg, control_net=cn,
                            image=inp["hint"], strength=c["cn_strength"], start_percent=0,
                            end_percent=c["cn_end"])[:2]
        extra = {}
        if c["motion"]:
            mm = P.cached_node("ADE_LoadAnimateDiffModel", model_name=P.MOTION_MODEL)[0]
            extra["m_models"] = node("ADE_ApplyAnimateDiffModel", motion_model=mm, start_percent=0,
                                     end_percent=P.AD_END_PERCENT,
                                     scale_multival=node("ADE_MultivalDynamic", float_val=c["motion_scale"])[0],
                                     effect_multival=node("ADE_MultivalDynamic", float_val=P.MOTION_EFFECT)[0])[0]
        ss = node("ADE_AnimateDiffSamplingSettings", batch_offset=0, noise_type="default", seed_gen="comfy",
                  seed_offset=0, adapt_denoise_steps=False, custom_cfg=node("ADE_CustomCFGSimple", cfg=c["cfg"])[0],
                  sigma_schedule=node("ADE_SigmaSchedule", beta_schedule=P.BETA_SCHEDULE)[0])[0]
        context = node("ADE_LoopedUniformContextOptions", context_length=16, context_stride=1, context_overlap=5,
                       closed_loop=True, fuse_method="flat", use_on_equal_length=False, start_percent=0,
                       guarantee_steps=1)[0]
        m = node("ADE_UseEvolvedSampling", model=model, beta_schedule=P.BETA_SCHEDULE, context_options=context,
                 sample_settings=ss, **extra)[0]
        m = node("DifferentialDiffusion", model=m, strength=1)[0]
        if trace is not None:
            m = m.clone()

            def wrapper(apply_model, args):
                out = apply_model(args["input"], args["timestep"], **args["c"])
                trace.append({"x": args["input"].cpu(), "sigma": args["timestep"].cpu(),
                              "c": args["c"]["c_crossattn"].cpu(), "out": out.cpu()})
                return out

            m.set_model_unet_function_wrapper(wrapper)
        shape = node("VAEEncode", pixels=inp["control_fit"], vae=ctx.vae)[0]
        if c["denoise"] >= P.FULL_DENOISE_AT:
            source = node("EmptyLatentImage", width=inp["w"], height=inp["h"], batch_size=inp["n"])[0]
        else:
            source = shape
        if c["mask"]:
            latent = node("LatentCompositeMasked", destination=shape, source=source, x=0, y=0, resize_source=False,
                          mask=inp["noise_mask"])[0]
            latent = node("SetLatentNoiseMask", samples=latent, mask=inp["noise_mask"])[0]
        else:
            latent = source
        out = node("KSampler", model=m, seed=c["seed"], steps=c["steps"], cfg=c["cfg"], sampler_name="lcm",
                   scheduler="sgm_uniform", positive=pos, negative=neg, latent_image=latent, denoise=c["denoise"])[0]
    return out["samples"]


def native_latent(ctx: Ctx, inp: dict, c: dict, trace: list | None = None):
    import torch

    from tflab.native.render import ControlSpec, first_pass

    P = ctx.pipeline
    nm = _models(ctx)
    nm.stack("SD15/juggernaut_reborn.safetensors").sd.vae.batch = 64
    control = ControlSpec(CN, inp["hint"], c["cn_strength"], c["cn_end"]) if c["control"] else None
    with torch.inference_mode():
        return first_pass(nm, checkpoint="SD15/juggernaut_reborn.safetensors",
                          styles=inp["styles"] if c["ipa"] else None, style_masks=inp["style_masks"],
                          n_styles=c["ipa"], control_fit=inp["control_fit"],
                          noise_mask=inp["noise_mask"] if c["mask"] else None, denoise=c["denoise"],
                          steps=c["steps"], seed=c["seed"], cfg=c["cfg"], motion_scale=c["motion_scale"],
                          motion_effect=P.MOTION_EFFECT, motion_end=P.AD_END_PERCENT, ip_weight=P.IPADAPTER_WEIGHT,
                          negative_text=P.NEGATIVE_PROMPT, control=control, full_denoise_at=P.FULL_DENOISE_AT,
                          use_motion=c["motion"], trace=trace)


def c_slices_sampler(ctx: Ctx) -> list[dict]:
    import torch

    rows = []
    for name, over in LADDER:
        c = {**BASE, **over}
        inp = inputs(ctx, c["n"], c["w"], c["h"], max(3, c["ipa"]))
        t0 = time.perf_counter()
        r = comfy_latent(ctx, inp, c)
        t1 = time.perf_counter()
        n = native_latent(ctx, inp, c)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        row = {"component": name, "comfy_s": round(t1 - t0, 2), "native_s": round(t2 - t1, 2),
               **close(r, n.cpu())}
        print("[slices]", row, flush=True)
        rows.append(row)
    return rows


TRACE_RUNGS = ["2f IPA 1 slot (masked), 8 frames"]  # the ladder rungs `slices_trace` follows call by call


def c_slices_trace(ctx: Ctx) -> list[dict]:
    """The debugging view for a rung that stops being identical: per UNet call (input latent, sigma, text context,
    denoised) and, on the first call, per IP-Adapter layer (q, the slot's added output, matched by module key)
    — finds the first op where the two stacks part. How the mid-block IPA no-op was found."""
    rows = []
    st = _models(ctx).stack("SD15/juggernaut_reborn.safetensors")
    ladder = dict(LADDER)
    for name in TRACE_RUNGS:
        c = {**BASE, **ladder[name]}
        inp = inputs(ctx, c["n"], c["w"], c["h"], max(3, c["ipa"]))
        tr_c, tr_n, ip_c, ip_n = [], [], [], []
        comfy_latent(ctx, inp, c, tr_c, ip_c)
        st.attn.ip_trace = ip_n
        native_latent(ctx, inp, c, tr_n)
        st.attn.ip_trace = None
        n_layers = len({e[0] for e in ip_c}) or 1
        rows.append({"component": f"{name}: IPA call order", "comfy": [(e[0], e[1].shape[1]) for e in ip_c[:n_layers]],
                     "native": [(e[0], e[1].shape[1]) for e in ip_n[:n_layers]]})
        first_n = {}
        for kn, qn, on in ip_n[:n_layers]:
            first_n.setdefault(kn, (qn, on))
        for kc, qc, oc, shape, cu, heads in ip_c[:n_layers]:
            if kc not in first_n:
                rows.append({"component": f"{name}: IPA layer {kc}", "native": "not called"})
                continue
            qn, on = first_n[kc]
            same = qc.shape == qn.shape
            rows.append({"component": f"{name}: IPA layer {kc}", "orig_shape": shape, "cond_or_uncond": cu,
                         "heads": heads, "q": close(qc, qn) if same else f"{list(qc.shape)} vs {list(qn.shape)}",
                         "out_ip": close(oc, on) if same and hasattr(oc, "shape") else str(type(oc))})
        for i, (a, b) in enumerate(zip(tr_c, tr_n, strict=False)):
            row = {"component": f"{name}: call {i}", "n_calls": (len(tr_c), len(tr_n)),
                   "sigma": (round(float(a["sigma"][0]), 6), round(float(b["sigma"][0]), 6))}
            for k in ("x", "c", "out"):
                row[k] = close(a[k], b[k]) if a[k].shape == b[k].shape else f"{list(a[k].shape)} vs {list(b[k].shape)}"
            rows.append(row)
    return rows

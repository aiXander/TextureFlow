"""Experiment batch 1 (docs/reference/lab.md, "Experiment batches"): every render of the batch as data.

`jobs()` → one dict per render: group (experiment id), case, variant, label, args, files, exp, control (the
case whose control render is this job's reference column) and about (what the group tests, shown on the
review page). `lab.py::batch` renders them; `tools/batch_review.py` builds the review page from the folder.

Cases (all from `tflab/cases.py` QUICK): q1 / q2 as is; q1u / q2u = + latent upscale 1280 + ESRGAN; q1seg = q1
with a segmentation ControlNet fed the GIF itself; q2ds / q2pg = q2 on darkSushi / protogen (Q8); hd = the
HD timing case (bench_hd_15s). Controls = today's behaviour at HEAD, rendered once per case and shared.
"""

from __future__ import annotations

from tflab import cases

UPSCALE = {"use_upscale": True, "upscale_resolution": 1280, "upscale_esrgan": True}
CN_PP_CANNY = "controlnetpp_canny_sd15.safetensors"
CN_PP_SEG = "controlnetpp_seg_sd15.safetensors"
CN_V11_SEG = "control_v11p_sd15_seg.pth"
VAE_FT_MSE = "vae-ft-mse-840000-ema-pruned.safetensors"
LIGHTNING = {4: "animatediff_lightning_4step_comfyui.safetensors", 8: "animatediff_lightning_8step_comfyui.safetensors"}
NOMOS = "2xNomosUni_compact_otf_medium.pth"
RIFE426 = "rife426.pth"

# Q5: the five IP-Adapter settings (docs/research/03-style-conditioning.md)
INSTANTSTYLE_SD15 = "7:1,8:1,9:1"  # IPA layers 7–9 = output blocks 3–5 = diffusers up_blocks.1
IPA_VARIANTS = {
    "style_transfer": ({"weight_type": "style transfer"}, "weight_type 'style transfer' (cubiq's SD1.5 style layers)"),
    "instantstyle": ({"layer_weights": INSTANTSTYLE_SD15}, "InstantStyle: IPA only on up_blocks.1 (layers 7–9)"),
    "kmeanv": ({"embeds_scaling": "K+mean(V) w/ C penalty"}, "embeds_scaling K+mean(V) w/ C penalty"),
    "cv_enhancer": ({"enhance_tiles": 2, "enhance_ratio": 0.5}, "ClipVision Enhancer: CLIP sees 2×2 tiles + the whole"),
    "neg_noise": ({"neg_noise": {"type": "dissolve", "strength": 0.6, "blur": 0}},
                  "negative image = IPAdapterNoise (dissolve 0.6) instead of black"),
}

ABOUT = {
    "control": "Today's behaviour at HEAD, one render per case: the reference column of every group.",
    "S1": "CFG schedule: cfg 1.5 only for the first k steps, then 1.0 (exactly 1.0 skips the uncond UNet pass).",
    "S2": "Views-only context: AnimateDiff's 16-frame looped windows only inside the motion module; UNet, "
          "ControlNet and IP-Adapter see all frames at once. Watch the loop seam and VRAM.",
    "S3": "ESRGAN in fp16, channels_last, whole frames, batched (no 512 px tiling). Same weights; speed + pixel diff.",
    "S4": "Latent upscale pass right-sized: resolution × (cfg, steps). ESRGAN ×2 then resize to 1920 as today.",
    "S5": "IP-Adapter slots: today 6 chained slots always (missing styles repeat under empty masks) vs one per style. "
          "Gate: first pass pixel-identical.",
    "S6": "ControlNet stop fraction × strength. Shape score = edge F1 between the control signal and Canny edges "
          "of the first pass (higher = follows the shape more).",
    "L2": "Negative embedding: NEG_EMBED_STABLE_YOGI_V3 (control, Civitai-generator-only licence) vs FastNegativeV2 "
          "vs the plain text negative.",
    "Q3a": "ControlNet++ canny vs today's v1.1 canny.",
    "Q3b": "Segmentation ControlNets fed color_canny.gif directly (no preprocessor); seg nets read colours as ADE20K "
           "class ids, which this GIF's palette isn't — that's the test. Reference column = q1's canny control.",
    "Q5": "Five IP-Adapter settings (style layers, InstantStyle, embeds scaling, ClipVision tiles, noise negative).",
    "Q6": "TCD sampler on the AnimateLCM LoRA: γ 1.0 should ≈ reproduce lcm (sanity), lower γ = more detail.",
    "Q7": "RIFE 4.26 vs today's 4.7. Judge on output_video (RIFE is nondeterministic run to run).",
    "Q8": "VAE: the checkpoint's baked VAE (control) vs vae-ft-mse-840000 loaded explicitly, on 3 checkpoints.",
    "Q9": "Reference ControlNet: the style images as attention / AdaIN reference.",
    "B2": "AnimateDiff-Lightning 4-/8-step motion modules, cfg 1.0, euler + sgm_uniform, no AnimateLCM LoRA.",
    "B4": "2x-NomosUni-compact-otf-medium instead of RealESRGAN_x2plus.",
    "B8": "FlashVSR+ one-step video SR: 4× the control's first pass, downscaled to 1920 (own image, own GPU).",
    "SPEED": "HD timing case: control vs every speed pick stacked (S1 first 3 steps + S2 + S3 + S5 + S4 1024 / "
             "cfg 1.0 / 3 steps).",
}
# which video each group's review tab opens on: the final video everywhere (Xander, 2026-10-21)
FOCUS = {g: "output_video" for g in ABOUT}


def base_cases() -> dict[str, tuple[dict, dict]]:
    q = cases.quick_cases()
    q1, q2 = q["q1_regions_img2img"], q["q2_scribble_5styles"]
    hd = cases.bench_hd_15s()
    return {
        "q1": q1, "q2": q2,
        "q1u": ({**q1[0], **UPSCALE}, q1[1]), "q2u": ({**q2[0], **UPSCALE}, q2[1]),
        "q2ds": ({**q2[0], "base_model": "SD15/darkSushiMixMix_225D.safetensors"}, q2[1]),
        "q2pg": ({**q2[0], "base_model": "SD15/protogenV22Anime_protogenV22.safetensors"}, q2[1]),
        "hd": hd,
    }


def jobs() -> list[dict]:
    """Every render of the batch, controls first. Knobs are relative to the defaults at 8dc0a26 (before the adoptions
    of 2026-10-21; pipeline.REFERENCE_EXP lists what moved), so re-rendering these at a later HEAD changes meaning."""
    bc = base_cases()
    out: list[dict] = []

    def add(group, case, variant, label, exp=None, args=None, control=None, base=None):
        a, f = bc[base or case]
        out.append({"group": group, "case": case, "variant": variant, "label": label,
                    "args": {**a, **(args or {})}, "files": f, "exp": exp or {},
                    "control": control if control is not None else case})

    for c in ("q1", "q2", "q1u", "q2u"):
        add("control", c, "control", "today (HEAD)", control="")
    for c in ("q1", "q2"):
        add("S1", c, "cfg_hi3", "cfg 1.5 × 3 steps, then 1.0", {"cfg_hi_steps": 3})
        add("S1", c, "cfg_hi2", "cfg 1.5 × 2 steps, then 1.0", {"cfg_hi_steps": 2})
        add("S1", c, "cfg1", "cfg 1.0 throughout", {"cfg": 1.0})
    for c in ("q1", "q2", "q1u", "q2u"):
        add("S2", c, "views_only", "views-only context", {"context": "views_only"})
    for c in ("q1u", "q2u"):
        add("S3", c, "esrgan_fp16", "ESRGAN fp16 batched, no tiles", {"esrgan_fast": True})
        for res in (1280, 1152, 1024, 960):
            for cfg, steps in ((1.5, 4), (1.0, 4), (1.0, 3)):
                if (res, cfg, steps) == (1280, 1.5, 4):
                    continue  # = the control
                add("S4", c, f"r{res}_cfg{cfg:g}_s{steps}", f"latent pass {res} px · cfg {cfg:g} · {steps} steps",
                    {"upscale_resolution": res, "upscale_cfg": cfg, "upscale_steps": steps})
        add("B4", c, "nomos", "2x-NomosUni compact", {"esrgan_model": NOMOS})
    for c in ("q1", "q2"):
        add("S5", c, "all_slots", "6 IP-Adapter slots (pre-S5)", {"ip_slots": "all"})
    for c, strengths, base_s in (("q1", (0.3, 0.45, 0.6), 0.45), ("q2", (0.5, 0.7, 0.9), 0.7)):
        for end in (1.0, 0.8, 0.6, 0.4):
            for s in strengths:
                if end == 1.0 and s == base_s:
                    continue
                add("S6", c, f"end{end:g}_s{s:g}", f"CN end {end:g} · strength {s:g}", {"cn_end_percent": end},
                    {"controlnet_strength1": s})
    for c in ("q1", "q2"):
        add("L2", c, "fastneg", "FastNegativeV2 embedding", {"negative": "fastneg"})
        add("L2", c, "plain", "text negative, no embedding", {"negative": "plain"})
    add("Q3a", "q1", "cnpp_045", "ControlNet++ canny @ 0.45", {"controlnet_model": CN_PP_CANNY})
    add("Q3a", "q1", "cnpp_03", "ControlNet++ canny @ 0.3", {"controlnet_model": CN_PP_CANNY},
        {"controlnet_strength1": 0.3})
    add("Q3a", "q1", "v11_03", "v1.1 canny @ 0.3", None, {"controlnet_strength1": 0.3})
    for name, model in (("v11seg", CN_V11_SEG), ("cnppseg", CN_PP_SEG)):
        for s in (0.45, 0.7):
            add("Q3b", "q1seg", f"{name}_{s:g}", f"{'v1.1' if name == 'v11seg' else 'ControlNet++'} seg @ {s:g}",
                {"controlnet_model": model, "hint": "raw"}, {"controlnet_strength1": s}, control="q1", base="q1")
    for c in ("q1", "q2"):
        for v, (ipa, label) in IPA_VARIANTS.items():
            add("Q5", c, v, label, {"ipa": ipa})
    for c in ("q1", "q2"):
        add("Q6", c, "tcd_g1", "TCD γ 1.0 (≈ lcm sanity)", {"sampler": "tcd", "tcd_gamma": 1.0})
        add("Q6", c, "tcd_g05", "TCD γ 0.5", {"sampler": "tcd", "tcd_gamma": 0.5})
        add("Q6", c, "tcd_g03", "TCD γ 0.3", {"sampler": "tcd", "tcd_gamma": 0.3})
        add("Q6", c, "tcd_g03_m2", "TCD γ 0.3, steps − 2", {"sampler": "tcd", "tcd_gamma": 0.3, "steps_delta": -2})
    for c in ("q1", "q2"):
        add("Q7", c, "rife426", "RIFE 4.26 @ scale 1.0", {"rife_ckpt": RIFE426})
        add("Q7", c, "rife426_s05", "RIFE 4.26 @ scale 0.5", {"rife_ckpt": RIFE426, "rife_scale": 0.5})
    add("Q8", "q1", "ftmse", "vae-ft-mse", {"vae": VAE_FT_MSE})
    add("Q8", "q2", "ftmse", "vae-ft-mse", {"vae": VAE_FT_MSE})
    for c, ck in (("q2ds", "darkSushi"), ("q2pg", "protogen")):
        add("Q8", c, "baked", f"{ck} · baked VAE (today)", control="")
        add("Q8", c, "ftmse", f"{ck} · vae-ft-mse", {"vae": VAE_FT_MSE}, control=f"Q8/{c}/baked")
    for c in ("q1", "q2"):
        add("Q9", c, "ref_attn", "reference_attn @ 0.8", {"reference": {"type": "reference_attn", "strength": 0.8}})
        add("Q9", c, "ref_adain_05", "reference_attn+adain @ 0.5",
            {"reference": {"type": "reference_attn+adain", "strength": 0.5}})
        add("Q9", c, "ref_adain_08", "reference_attn+adain @ 0.8",
            {"reference": {"type": "reference_attn+adain", "strength": 0.8}})
    for c in ("q1", "q2"):
        for n in (4, 8):
            add("B2", c, f"lightning{n}", f"AnimateDiff-Lightning {n}-step",
                {"motion_model": LIGHTNING[n], "lcm_lora": False, "sampler": "euler", "scheduler": "sgm_uniform",
                 "cfg": 1.0, "steps": n, "beta_schedule": "sqrt_linear (AnimateDiff)"})
    add("SPEED", "hd", "control", "HD today (HEAD)", control="")
    add("SPEED", "hd", "all_speed", "S1 + S2 + S3 + S5 + S4 (1024 · cfg 1 · 3 steps)",
        {"cfg_hi_steps": 3, "context": "views_only", "esrgan_fast": True, "upscale_resolution": 1024,
         "upscale_cfg": 1.0, "upscale_steps": 3}, control="SPEED/hd/control")
    # After Xander's review (2026-10-21): which pick causes all_speed's jitter on the 15 s clip, and his adopt set
    # (S1 cfg 1.0 throughout, S2, S3, S6 CN end 0.6, B4 Nomos; the latent pass follows cfg → 1.0)
    adopt = {"cfg": 1.0, "upscale_cfg": 1.0, "esrgan_fast": True, "cn_end_percent": 0.6, "esrgan_model": NOMOS}
    add("SPEED", "hd", "s2_only", "S2 views-only alone", {"context": "views_only"}, control="SPEED/hd/control")
    add("SPEED", "hd", "adopt_no_s2", "adopt set without S2: cfg 1 · fast Nomos · CN end 0.6", adopt,
        control="SPEED/hd/control")
    add("SPEED", "hd", "adopt", "adopt set: cfg 1 · S2 · fast Nomos · CN end 0.6", {**adopt, "context": "views_only"},
        control="SPEED/hd/control")
    return out


def control_key(job: dict) -> str:
    """Folder (relative to the batch root) of the job's reference render; '' = the job is a reference itself."""
    c = job["control"]
    if not c:
        return ""
    return c if "/" in c else f"control/{c}/control"


def job_key(job: dict) -> str:
    return f"{job['group']}/{job['case']}/{job['variant']}"


def validation_jobs() -> list[dict]:
    """One tiny render (320², 2 s, 4 steps) per new code path, before the batch: proves each knob runs. Independent
    knobs share a render; TCD γ 1 vs the tiny control is the lcm sanity check (expect pixel-identical)."""
    q = cases.quick_cases()
    tiny = {"output_width": 320, "output_height": 320, "n_seconds": 2, "n_steps": 4}
    t1 = ({**q["q1_regions_img2img"][0], **tiny}, q["q1_regions_img2img"][1])
    t2 = ({**q["q2_scribble_5styles"][0], **tiny}, q["q2_scribble_5styles"][1])
    tu = ({**t2[0], "use_upscale": True, "upscale_resolution": 1024, "upscale_esrgan": True, **cases.UP_320}, t2[1])
    bc = {"t1": t1, "t2": t2, "tu": tu}
    out = []

    def add(case, variant, exp, args=None, control=None):
        a, f = bc[case]
        if case == "tu":  # spec's minimum is 1024: the tiny latent pass goes through exp
            exp = {"upscale_resolution": 640, **exp}
        out.append({"group": "validate", "case": case, "variant": variant, "label": variant,
                    "args": {**a, **(args or {})}, "files": f, "exp": exp,
                    "control": control if control is not None else f"validate/{case}/control"})

    for c in bc:
        add(c, "control", {}, control="")
    add("t2", "s1_s2_l2_s6_q7_q8", {"cfg_hi_steps": 2, "context": "views_only", "negative": "fastneg",
                                    "cn_end_percent": 0.6, "rife_ckpt": RIFE426, "rife_scale": 0.5, "vae": VAE_FT_MSE},
        {"output_height": 352})  # 352: not a multiple of 128 (the RIFE 4.26 @ 0.5 padding fix)
    add("t2", "q5_ipa_mix", {"ipa": {"weight_type": "style transfer", "embeds_scaling": "K+mean(V) w/ C penalty",
                                     "enhance_tiles": 2, "enhance_ratio": 0.5,
                                     "neg_noise": {"type": "dissolve", "strength": 0.6, "blur": 0}}})
    add("t2", "q5_instantstyle_q9_ref", {"ipa": {"layer_weights": INSTANTSTYLE_SD15},
                                         "reference": {"type": "reference_attn+adain", "strength": 0.5}})
    add("t2", "q6_tcd_g1_sanity", {"sampler": "tcd", "tcd_gamma": 1.0})
    add("t2", "q6_tcd_g03_m2_l2plain", {"sampler": "tcd", "tcd_gamma": 0.3, "steps_delta": -1, "negative": "plain"})
    add("t2", "b2_lightning4", {"motion_model": LIGHTNING[4], "lcm_lora": False, "sampler": "euler",
                                "scheduler": "sgm_uniform", "cfg": 1.0, "steps": 4,
                                "beta_schedule": "sqrt_linear (AnimateDiff)"})
    add("t1", "q3a_cnpp_canny", {"controlnet_model": CN_PP_CANNY})
    add("t1", "q3b_cnpp_seg_raw", {"controlnet_model": CN_PP_SEG, "hint": "raw"})
    add("t1", "q3b_v11_seg_raw", {"controlnet_model": CN_V11_SEG, "hint": "raw"})
    add("tu", "s3_s4", {"esrgan_fast": True, "upscale_resolution": 512, "upscale_cfg": 1.0, "upscale_steps": 3})
    add("tu", "b4_nomos", {"esrgan_model": NOMOS})
    return out


def warmup_renders() -> list[tuple[dict, dict]]:
    """Two tiny renders that touch the shared models of the batch (juggernaut + LoRA, IP-Adapter + CLIP vision,
    AnimateLCM, Canny and Scribble ControlNets + detectors, latent pass, ESRGAN, RIFE 4.7): run on each container
    before the timed jobs (lab.py::batch)."""
    q = cases.quick_cases()
    tiny = {"output_width": 320, "output_height": 320, "n_seconds": 2, "n_steps": 4}
    a1, f1 = q["q1_regions_img2img"]
    a2, f2 = q["q2_scribble_5styles"]
    return [({**a1, **tiny, "use_upscale": True, "upscale_resolution": 1024, "upscale_esrgan": True, **cases.UP_320},
             f1),
            ({**a2, **tiny}, f2)]


# ---------------------------------------------------------------------------
# Plain-language explainers for the review page (tools/batch_review.py reads these directly, so editing them
# only needs a page rebuild, no re-render)
# ---------------------------------------------------------------------------

CASES = {
    "q1": "q1 · color_canny.gif's 3 flat colours become 3 style regions (crowd, lava, clover) + Canny ControlNet 0.45 "
          "+ img2img from the GIF (denoise 0.8) · 640×480 · 6 s · 8 steps",
    "q2": "q2 · scribble.gif → Scribble ControlNet 0.7 · 5 styles moving in horizontal stripes · 640² · 4.5 s · "
          "6 steps",
    "q1u": "q1u · q1 + latent upscale pass at 1280 + ESRGAN ×2 → 1920 px",
    "q2u": "q2u · q2 + latent upscale pass at 1280 + ESRGAN ×2 → 1920 px",
    "q1seg": "q1seg · q1, but the ControlNet is a segmentation net fed the GIF's colours directly (no edge detector)",
    "q2ds": "q2ds · q2 on the darkSushi checkpoint",
    "q2pg": "q2pg · q2 on the protogen checkpoint",
    "hd": "hd · the HD timing case: 15 s, 768×448, 8 steps, latent pass 1280 + ESRGAN → 1920, 3 styles, Scribble",
}

# per group: what was changed (how), what to look at, what "better" means
GUIDE = {
    "control": ("Today's pipeline at HEAD. Every other group puts its variants next to these.",
                "Nothing to judge here; use it to get a feel for each case."),
    "S1": ("Classifier-free guidance (cfg) makes every sampling step run the UNet twice (with and without the "
           "prompt/style). At exactly cfg 1.0 the second run is skipped, so later steps cost half. The variants keep "
           "today's 1.5 only for the first 2–3 steps, or drop it entirely.",
           "Speed: the 'sample' stage seconds. Look: does colour/contrast/style strength survive (cfg mostly drives "
           "saturation and how hard the style images push)?"),
    "S2": ("AnimateDiff processes 16-frame windows that overlap and loop. Today the whole UNet (+ ControlNet + "
           "IP-Adapter) runs per window, so overlapping frames are computed several times. 'Views only' runs the "
           "UNet once over all frames and windows only the motion module.",
           "Speed + VRAM (GB chip). Look at the loop seam (the jump from last frame back to first) and whether motion "
           "stays as coherent as today."),
    "S3": ("ESRGAN (the ×2 upscaler before 1920 px) runs today in fp32 on 512 px tiles, one at a time. The variant "
           "runs the same weights in half precision on whole frames, 4 at a time.",
           "Speed: the 'esrgan' stage. Look: the final video should be visually identical (final SSIM near 1)."),
    "S4": ("The latent upscale pass re-renders the frames at 1280 px (4 steps, cfg 1.5) before ESRGAN doubles and "
           "shrinks to 1920 — 1280 ×2 = 2560 overshoots, so part of that work is thrown away. The sweep tries smaller "
           "resolutions and cheaper settings for that pass.",
           "Speed: the 'upscale_pass' stage. Look at the FINAL video at full size (click to enlarge): fine detail, "
           "texture crispness, any mush. This is the 'no free lunch' one — judge carefully."),
    "S5": ("Today 6 IP-Adapter slots always run; with fewer than 6 styles the extra slots repeat a style under an "
           "empty mask (they add exactly nothing). Since commit 2847c01 the pipeline runs one slot per style, so the "
           "control here already has that; the variant is the old 6-slot behaviour.",
           "Only the 'pixel-identical' chip and the seconds: the look must be identical by construction."),
    "S6": ("The ControlNet (the shape-following signal) can stop acting partway through sampling ('end' = fraction "
           "of the schedule) and can push harder or softer ('strength'). Stopping early is cheaper and lets the "
           "model add its own detail late.",
           "The 'shape' chip = how closely the first pass follows the control signal's edges (0–1, higher = tighter). "
           "Look for the sweet spot: shape still readable, textures freer. Note on q1 (img2img, denoise 0.8) 'end' "
           "counts on the full schedule, so end 0.4 ≈ only the first quarter of the actual steps."),
    "L2": ("The negative prompt includes a textual-inversion embedding (NEG_EMBED_STABLE_YOGI_V3) whose licence only "
           "allows use on Civitai's own generator. Swap candidates: FastNegativeV2 (free licence), or no embedding.",
           "If a variant looks just as good, the licence problem goes away for free. At cfg 1.5 negatives act weakly, "
           "so small differences are expected."),
    "Q3a": ("ControlNet++ is a retrained version of the Canny edge ControlNet that follows edges more faithfully.",
            "Shape chip vs the control at the same strength, and whether a lower strength (0.3) gives today's shape "
            "with more freedom."),
    "Q3b": ("A segmentation ControlNet reads flat colour areas as object classes instead of edges. Fed the GIF's "
            "colours directly, it could follow the regions themselves rather than their outlines. The GIF's colours "
            "aren't the classes the net was trained on, which is exactly what this tests.",
            "Do the regions read as distinct shapes/materials? Compare against q1's Canny control."),
    "Q5": ("Five ways to apply the style images (IP-Adapter): only the 'style' layers of the UNet; only one block "
           "(InstantStyle); a different way of scaling the style's influence; letting the image encoder see 2×2 "
           "tiles of each style image instead of one 224 px centre crop; a noisy style image as the 'negative' "
           "instead of black.",
           "Pure look call: style fidelity, detail, how much the composition follows the control vs the style images."),
    "Q6": ("TCD is a sampler for the same LCM-distilled model: a 'gamma' knob controls how much fresh noise each step "
           "adds. γ 1.0 is mathematically today's LCM sampler (sanity check: must be pixel-identical); lower γ keeps "
           "more of the model's own detail between steps.",
           "First check γ 1.0 shows 'pixel-identical'. Then look at detail/sharpness for γ 0.5 / 0.3, and whether 2 "
           "fewer steps at γ 0.3 still holds up (speed)."),
    "Q7": ("RIFE turns the 8 fps render into 24 fps by inventing in-between frames. 4.26 is a newer model than "
           "today's 4.7; scale 0.5 estimates motion at half resolution (better for large motion).",
           "Switch to the FINAL video (default here). Look for warping/ghosting on fast motion. Note: RIFE varies a "
           "little run to run anyway (final SSIM ≈ 0.97 between identical runs)."),
    "Q8": ("Each checkpoint ships its own VAE (the decoder that turns latents into pixels). vae-ft-mse is the "
           "standard, sharper SD1.5 decoder. Checked: none of the three checkpoints' VAEs equals ft-mse "
           "(juggernaut's looks like the older ft-EMA decoder), so this changes every checkpoint's look.",
           "Fine texture, colour, crispness. The q2ds / q2pg rows compare each checkpoint's own VAE vs ft-mse."),
    "Q9": ("A 'reference' ControlNet lets the UNet borrow attention (and/or colour statistics via AdaIN) directly "
           "from the style images, each restricted to its region, on top of IP-Adapter.",
           "Does style fidelity improve (closer to the actual style images)? It's slow (+ seconds), so it has to be "
           "clearly better."),
    "B2": ("AnimateDiff-Lightning is a different distilled motion model: 4 or 8 steps, no LCM LoRA, a different "
           "sampler. A potential big speed win with a high risk of losing the look.",
           "Look first: is it still 'the TextureFlow look'? Then the seconds."),
    "B4": ("Swap the ESRGAN upscaler for a much smaller modern ×2 net (Nomos compact).",
           "FINAL video at full size: sharpness, halos, texture. And the 'esrgan' stage seconds."),
    "B8": ("FlashVSR+ is a one-step video super-resolution diffusion model, run on the control's first pass "
           "(8 fps, no RIFE) straight to 1920 px, in its own container.",
           "Detail vs today's latent pass + ESRGAN; this one is 8 fps, so motion looks choppier than the 24 fps "
           "control."),
    "SPEED": ("Every speed pick stacked on the HD case: S1 (cfg 1.5 for 3 steps), S2 (views-only), S3 (fast ESRGAN), "
              "S5 (already default) and S4 (latent pass 1024, cfg 1.0, 3 steps).",
              "The total seconds, and whether the stacked result still looks like the control (final video)."),
}

_KNOB_TEXT = {
    "cfg_hi_steps": lambda v: f"cfg 1.5 for the first {v} steps, then 1.0",
    "cfg": lambda v: f"cfg {v:g} throughout",
    "context": lambda v: "views-only context windows" if v == "views_only" else f"context {v}",
    "esrgan_fast": lambda v: "ESRGAN fp16, whole frames, batched" if v else "",
    "esrgan_model": lambda v: f"upscaler {v}",
    "upscale_resolution": lambda v: f"latent pass at {v} px",
    "upscale_cfg": lambda v: f"latent pass cfg {v:g}",
    "upscale_steps": lambda v: f"latent pass {v} steps",
    "ip_slots": lambda v: "6 IP-Adapter slots (old)" if v == "all" else f"ip slots {v}",
    "cn_end_percent": lambda v: f"ControlNet stops at {v:.0%} of the schedule",
    "negative": lambda v: {"fastneg": "negative embedding FastNegativeV2",
                           "plain": "no negative embedding (text only)"}.get(v, v),
    "controlnet_model": lambda v: f"ControlNet {v}",
    "hint": lambda v: "GIF colours fed straight to the ControlNet" if v == "raw" else f"hint {v}",
    "ipa": lambda v: "IP-Adapter " + ", ".join(f"{k}={w}" for k, w in v.items()),
    "sampler": lambda v: f"sampler {v}",
    "tcd_gamma": lambda v: f"γ {v:g}",
    "steps_delta": lambda v: f"{v:+d} steps",
    "steps": lambda v: f"{v} steps",
    "scheduler": lambda v: f"scheduler {v}",
    "lcm_lora": lambda v: "" if v else "no AnimateLCM LoRA",
    "motion_model": lambda v: f"motion model {v}",
    "beta_schedule": lambda v: f"beta schedule {v}",
    "vae": lambda v: f"VAE {v}",
    "reference": lambda v: f"reference ControlNet {v.get('type')} @ {v.get('strength')}",
    "rife_ckpt": lambda v: f"RIFE {v}",
    "rife_scale": lambda v: f"RIFE scale {v:g}",
}


def describe(exp: dict, args: dict | None = None, control_args: dict | None = None) -> str:
    """What a variant changes vs its control, in words: the exp knobs + any arg that differs."""
    parts = [_KNOB_TEXT.get(k, lambda v, k=k: f"{k}={v}")(v) for k, v in (exp or {}).items()]
    if args and control_args:
        for k, v in args.items():
            if k in ("images", "seed") or control_args.get(k) == v:
                continue
            parts.append("ControlNet strength " + str(v) if k == "controlnet_strength1" else f"{k} {v}")
    return " · ".join(p for p in parts if p) or "no change (reference render)"

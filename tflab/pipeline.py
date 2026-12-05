"""TextureFlow as plain Python: the ComfyUI graph, de-graphified.

`texture_flow()` below is the 159-node `reference/workflow_api.json` rewritten
as one top-to-bottom function. Every step that does real work calls the
vendored node-pack code (`vendor/ComfyUI/...`) through `node()`, which uses
ComfyUI's own node-call path, so with the same args + seed it renders what
the production ComfyUI endpoint renders (checked by `lab.py::parity`). All
graph plumbing — Eden_Math / Eden_Float constants, switches, DataMonitor
formulas, pass-throughs, preview/debug saves, the always-off second
ControlNet — is plain Python here.

This is the file experiments change. The diffusion steps 6–12 run `tflab/native/` by default: plain PyTorch,
bit-identical latents to the ComfyUI nodes (ComfyUI-exit phase 3, docs/reference/native.md), so production
never boots ComfyUI. The ComfyUI nodes stay as the lab's second path (`exp={"native": False}`, or any exp knob
outside NATIVE_KNOBS), loaded in-process as a library (`boot_comfy`, `Renderer(comfy=True)`); no server, no
JSON graph. The leaf steps (2–5 media + masks, 8's preprocessor, 13 ESRGAN, 14 RIFE, 15 encode) run
`tflab/leaf.py`: the same node code copied out of `vendor/` without ComfyUI's node API (phase 1, bit-identical).

Where each diffusion node's code lives (all under vendor/ComfyUI/):
  core (comfy/, nodes.py, comfy_extras/)
                         CheckpointLoaderSimple, LoraLoader, CLIPTextEncode, KSampler, VAE*, EmptyLatentImage,
                         SetLatentNoiseMask, LatentCompositeMasked, DifferentialDiffusion, ControlNetLoader
  custom_nodes/ComfyUI_IPAdapter_plus      IPAdapterUnifiedLoader, IPAdapterAdvanced
  custom_nodes/ComfyUI-AnimateDiff-Evolved ADE_*
  custom_nodes/ComfyUI-Advanced-ControlNet ACN_AdvancedControlNetApply_v2
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from tflab import leaf
from tflab.contract import OUTPUT_CODECS, first_pass_size, snap_size

COMFY = "/root/ComfyUI"  # the vendored tree's runtime copy, weights linked in (Modal's path; Renderer sets another)

# ---------------------------------------------------------------------------
# Graph constants (node ids in brackets). Odd floats like 8.000000000000002 are
# the graph's literal values (UI float noise), kept so frame timing and step
# boundaries match the ComfyUI render bit for bit.
# ---------------------------------------------------------------------------

FPS = 8.000000000000002            # [11] diffusion frame rate
OUTPUT_FPS = 24.000000000000004    # [12] after RIFE
CFG = 1.5000000000000002           # [14] both passes; production: NAG instead (arg nag_scale, spec 2.0.0)
CFG_SCHEDULE = (1.6, 0.7, 1.0)     # lab exp guidance "cfg": production's (cfg, cfg_fraction, upscale_cfg) before NAG
IPADAPTER_WEIGHT = 1.25            # [61→62] Eden_RandomNumberSampler with min == max == 1.25
IPADAPTER_PRESET = "PLUS (high strength)"  # [63]
MAX_STYLE_SLOTS = 6                # [84..106] six chained IPAdapterAdvanced nodes (the pipeline runs one per style)
NEGATIVE_PROMPT = ("nsfw, nude, naked, text, watermark, low resolution, ugly, blurry, low quality, NSFW, boobs, "
                   "face, man, woman, person")  # [5] minus its Yogi embedding (batch 1, L2); positive [4] is ""
LCM_LORA = "AnimateLCM_sd15_t2v_lora.safetensors"   # [3]
MOTION_MODEL = "AnimateLCM_sd15_t2v.ckpt"           # [198]
BETA_SCHEDULE = "lcm avg(sqrt_linear,linear)"       # [203], [211]
MOTION_EFFECT = 1.1000000000000003  # [195]
AD_END_PERCENT = 0.9500000000000002  # [200]
BANDS_VISIBLE = 0.8000000000000002  # [6]
KMEANS_SOFTNESS = 5                 # [384]
FULL_DENOISE_AT = 0.999             # [122] denoise >= this → fresh render from an empty latent, else img2img
UPSCALE_STEPS = 6                   # [232] the graph: 4; batches 2/2b/2c: 6–8 at 1024 px beat 4 at 1280 (Xander: 6)
UPSCALE_DENOISE = 0.38000000000000006  # [232]
ESRGAN_MODEL = "2xNomosUni_compact_otf_medium.pth"  # [234] was RealESRGAN_x2plus.pth (batch 1, B4); fp16, batched
CN_END_PERCENT = 0.6               # [134] was 1 (batch 1, S6)
# [203] context windows: today's count (⌈n / 11⌉), spaced evenly round the loop (sampling.even_windows); the graph's
# ADE looped uniform windows hop 11 frames and the last lands on the first (Xander 2026-10-22, window tiling A1)
WINDOWS = {"mode": "even", "min_overlap": 5}
FUSE = "gauss-sigma"               # [202] context-window fusion; the graph: flat (window blending, 2026-10-22)
ADE_FUSE = {"flat": "flat", "pyramid": "pyramid", "gauss-sigma": "🔬gauss-sigma"}  # → ADE's fuse_method names
# Auto levels (step 11b, not in the graph): at strength 1 the loop's brightness percentiles LEVELS_CLIP map to
# black / white (≈ 5 % of pixels end at black, 0.2 % at white), gain capped at LEVELS_MAX_GAIN for flat, foggy loops.
LEVELS_CLIP = (0.05, 0.998)
LEVELS_MAX_GAIN = 3.0
# Where production deliberately left the original graph (experiment batch 1, Xander's review 2026-10-21): the exp
# knobs that put the graph's values back. `lab.py::parity` renders the lab side with these, so the frozen-reference
# gate keeps proving the code paths themselves pixel-identical. Batch 1 numbers: docs/reference/benchmarks.md.
REFERENCE_EXP = {"guidance": "cfg", "cfg": CFG, "cfg_fraction": 1.0, "upscale_cfg": CFG, "negative": "yogi",
                 "esrgan_model": "RealESRGAN_x2plus.pth", "esrgan_fast": False, "cn_end_percent": 1,
                 "auto_levels": 0, "upscale_steps": 4, "rife_multiplier": 3, "fuse": "flat",
                 "windows": {"mode": "ade"}, "style_softness": 0.1, "style_blend": "attention"}
BLACK_VIDEO = "a_black_video.mp4"   # [37] fallback control input (ComfyUI/input/)
WHITE_IMAGE = "a_white_image.jpg"   # [410] fallback diffusion mask
# preprocessor1 → ControlNet weights (api.yaml remap onto node 134; checked against api.yaml at boot)
CONTROLNETS = {
    "Scribble_XDoG_Preprocessor": "control_v11p_sd15_scribble.pth",
    "CannyEdgePreprocessor": "control_v11p_sd15_canny.pth",
    "DepthAnythingV2Preprocessor": "control_v11f1p_sd15_depth.pth",
    "AnyLineArtPreprocessor_aux": "control_v11p_sd15_lineart.pth",
    "OpenposePreprocessor": "control_v11p_sd15_openpose.pth",
    "none": "controlnetQRPatternQR_v2Sd15.safetensors",
}
VIDEO_PREVIEW = {"format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": 25, "save_metadata": False,
                 "trim_to_audio": False}  # [131], [69]
# [245] RIFE inputs the graph always sent but the pre-2026 node ignored (fp32, unbatched, eager either way).
# The lab overrides them per container (lab.py `Lab(rife=...)`) to sweep precision / batching / compile.
RIFE_OPTS = {"dtype": "float32", "torch_compile": False, "batch_size": 1}


# ---------------------------------------------------------------------------
# ComfyUI as a library
# ---------------------------------------------------------------------------

_LOOP: asyncio.AbstractEventLoop | None = None  # set by boot_comfy; None = ComfyUI not loaded in this process
_CACHE: dict = {}  # loader outputs kept across renders (ComfyUI's output cache does the same)
_RUNNING = ""  # class_type of the node `node()` is running (names progress-bar ticks)
_INTERRUPT = threading.Event()  # interrupt(): checked between steps and at every sampler / RIFE / ESRGAN tick


class Interrupted(RuntimeError):
    """`interrupt()` stopped the render (the ComfyUI path raises ComfyUI's InterruptProcessingException instead)."""


def interrupt() -> None:
    """Ask the running render to stop (safe from another thread); the next render clears the flag."""
    _INTERRUPT.set()
    if _LOOP is not None:
        import comfy.model_management

        comfy.model_management.interrupt_current_processing(True)


def _check_interrupt() -> None:
    if _INTERRUPT.is_set():
        raise Interrupted("render interrupted")


def boot_comfy(*cli_args: str, root: str | None = None) -> None:
    """Load ComfyUI + the vendored node packs in-process the way `main.py`
    does before it starts serving (CLI args, logging, custom paths, prestartup
    scripts, node registration) — minus the HTTP server and prompt worker.
    `root`: the ComfyUI tree to run (default COMFY). Once per process.
    Pattern from pydn/ComfyUI-to-Python-Extension's generated scripts."""
    global _LOOP, COMFY
    COMFY = root or COMFY
    os.chdir(COMFY)
    sys.path.insert(0, COMFY)
    argv, sys.argv = sys.argv, ["main.py", "--disable-auto-launch", *cli_args]
    try:
        import main  # noqa: F401 — import side effects are the point
    finally:
        sys.argv = argv
    import execution
    import hook_breaker_ac10a0
    import nodes
    import server
    from comfy.cli_args import args

    _LOOP = asyncio.new_event_loop()
    asyncio.set_event_loop(_LOOP)
    srv = server.PromptServer(_LOOP)  # some packs register routes on PromptServer.instance at import
    execution.PromptQueue(srv)
    hook_breaker_ac10a0.save_functions()
    _LOOP.run_until_complete(nodes.init_extra_nodes(init_custom_nodes=True,
                                                    init_api_nodes=not args.disable_api_nodes))
    hook_breaker_ac10a0.restore_functions()


def node(class_type: str, **inputs):
    """Run one ComfyUI node by its graph name, exactly as the executor would
    (V1 and V3 nodes, list mapping, {"result": …} / NodeOutput unwrapping).
    Returns the node's output tuple."""
    import execution
    from nodes import NODE_CLASS_MAPPINGS

    global _RUNNING
    _RUNNING = class_type
    obj = NODE_CLASS_MAPPINGS[class_type]()

    async def call():
        res = await execution._async_map_node_over_list(
            "textureflow", class_type, obj, {k: [v] for k, v in inputs.items()}, obj.FUNCTION)
        return await execution.resolve_map_node_over_list_results(res)

    outputs, _ui, _ = execution.get_output_from_returns(_LOOP.run_until_complete(call()), obj)
    is_list = getattr(obj, "OUTPUT_IS_LIST", None) or [False] * len(outputs)
    return tuple(v if lst else v[0] for v, lst in zip(outputs, is_list, strict=False))


def cached_node(class_type: str, **inputs):
    """`node()` memoised on its inputs — for loaders, whose outputs ComfyUI also
    keeps between prompts (a warm container doesn't reload weights)."""
    key = (class_type, tuple(sorted((k, v if isinstance(v, (str, int, float, bool)) else id(v))
                                    for k, v in inputs.items())))
    if key not in _CACHE:
        _CACHE[key] = node(class_type, **inputs)
    return _CACHE[key]


def cached(key: tuple, load):
    """`load()` memoised under `key` in the same cache as `cached_node` (lab.py's `_free_lab` clears it)."""
    if key not in _CACHE:
        _CACHE[key] = load()
    return _CACHE[key]


# exp knobs the native steps 6–12 honour (`exp={"native": True}`); any other knob with it raises
NATIVE_KNOBS = {"native", "base_model",
                "width", "height", "steps", "steps_delta", "cfg", "cfg_fraction", "cfg_hi_steps",
                "negative", "ip_slots", "controlnet_model", "cn_end_percent", "hint", "auto_levels",
                "upscale_resolution", "upscale_cfg", "upscale_steps", "upscale_denoise", "esrgan_fast",
                "esrgan_model", "rife_ckpt", "rife_scale", "rife_multiplier", "fuse", "loop_noise", "nag",
                "guidance", "windows", "cn_once", "style_softness", "style_blend", "style_paths", "style_path_blend",
                "style_hold", "style_field"}


def native_models():
    """tflab/native's weights (`Models`, in `_CACHE`), held by the process's model manager."""
    from tflab.native.render import Models

    return cached(("native",), lambda: Models(COMFY, motion_model=MOTION_MODEL, lora=LCM_LORA,
                                              manager=model_manager()))


# ---------------------------------------------------------------------------
# Which models a render needs (tflab/manager.py loads, keeps and evicts them)
# ---------------------------------------------------------------------------

_MODELS = None  # the process's ModelManager (lab.py's `_free_lab` clears it)
# exp knobs of the model manager (both paths; the ComfyUI path's own loaders ignore them)
MODEL_KNOBS = {"prefetch", "model_budget_gb", "model_headroom_gb"}


def model_manager():
    """The process's `tflab.manager.ModelManager` (budget: TEXTUREFLOW_MODEL_BUDGET_GB / _HEADROOM_GB, or the card)."""
    global _MODELS
    if _MODELS is None:
        from tflab.manager import ModelManager

        _MODELS = ModelManager()
    return _MODELS


def detector_need(preprocessor: str):
    """Step 8's detector as a model-manager Need; None for the preprocessors without weights (Scribble XDoG, Canny,
    none)."""
    from tflab.manager import Need

    if preprocessor not in leaf.DETECTORS:
        return None
    root = COMFY
    return Need(f"detector:{preprocessor}", lambda: leaf.detector(preprocessor, root),
                files=leaf.detector_files(preprocessor, root), pre=lambda: leaf.detector_class(preprocessor, root),
                drop=lambda _m: leaf._DETECTORS.pop(preprocessor, None))


def esrgan_need(name: str, fast: bool = True):
    """Step 13's upscaler (core UpscaleModelLoader); `fast` also makes `esrgan_fp16`'s GPU copy (the tiled path
    moves the CPU net to the GPU per call instead)."""
    from tflab.manager import Need

    def load():
        model = leaf.load_upscaler(f"{COMFY}/models/upscale_models/{name}")
        if fast:
            leaf.esrgan_fp16_net(model)
        return model

    def pre():
        import spandrel  # noqa: F401

    return Need(f"esrgan:{name}", load, files=(f"{COMFY}/models/upscale_models/{name}",), pre=pre,
                drop=lambda m: leaf._FP16_NETS.pop(id(m), None), measure=lambda m: leaf._FP16_NETS.get(id(m)))


def rife_need(ckpt: str, strip: bool = False):
    """Step 14's IFNet for `ckpt` + RIFE_OPTS (`strip`: through `exp.preload_rife`, minus training-only keys)."""
    from tflab import exp as exp_mod
    from tflab.manager import Need

    key = (ckpt, RIFE_OPTS["dtype"], RIFE_OPTS["torch_compile"])

    def load():
        if strip:
            exp_mod.preload_rife(ckpt, RIFE_OPTS)
            return leaf._RIFE_NETS[key]
        return leaf.rife_net(COMFY, ckpt, RIFE_OPTS["dtype"], RIFE_OPTS["torch_compile"])

    return Need(f"rife:{ckpt}:{key[1]}:{'compiled' if key[2] else 'eager'}", load,
                files=(str(leaf.rife_path(COMFY, ckpt)),), pre=lambda: leaf._rife_arch(COMFY),
                drop=lambda _n: leaf._RIFE_NETS.pop(key, None))


def job_needs(*, base_model: str, use_controlnet1: bool, preprocessor1: str, upscale_esrgan: bool, X: dict,
              first_pass: bool = True) -> list:
    """Every weight a native render with these (resolved) args reads, in the order it first uses them. Mirrors
    texture_flow's own conditions; keep the two in step (an unplanned load still works: `info.models.unplanned`).
    `first_pass` False: a finish (`texture_flow(resume=...)`), which runs no preprocessor and no ControlNet;
    a draft passes `upscale_esrgan` False (it stops before step 13)."""
    nm = native_models()
    needs = [nm.need_stack(base_model)]                       # 6 base model, 9 AnimateLCM, 10–12 VAE + both passes
    if first_pass and X.get("hint") != "raw" and (d := detector_need(preprocessor1)):
        needs.append(d)                                       # 8: the preprocessor always runs (control preview)
    needs.append(nm.need_ipadapter())                         # 7: every render has 1–6 styles
    if first_pass and use_controlnet1:                        # 8: the ControlNet only when it's on
        needs.append(nm.need_controlnet(X.get("controlnet_model", CONTROLNETS[preprocessor1])))
    if upscale_esrgan:                                        # 13: even with use_upscale off (graph behaviour)
        needs.append(esrgan_need(X.get("esrgan_model", ESRGAN_MODEL), X.get("esrgan_fast", True)))
    needs.append(rife_need(X.get("rife_ckpt", "rife47.pth"), strip="rife_ckpt" in X))  # 14: always
    return needs


def preprocess(preprocessor: str, frames, resolution: int):
    """Step 8's AIO_Preprocessor (`leaf.preprocess`), its detector from the model manager (waits for a prefetch:
    a detector is never loaded twice)."""
    if (need := detector_need(preprocessor)) is not None:
        model_manager().get(need)
    return leaf.preprocess(preprocessor, frames, resolution, COMFY)


def loop_to(frames, n: int):
    """Eden `Extend_Sequence` (wrap_around): repeat the batch cyclically to n frames."""
    import torch

    return frames[torch.arange(n) % frames.shape[0]]


resize = leaf.resize  # essentials `ImageResize+` (lanczos, condition always) → (image, width, height)

# Sizes (spec 2.0.0; the graph took the first pass's width / height instead): every stage renders at the output's
# shape on a 16-px grid (`contract.first_pass_size` / `snap_size`) and step 13 stretches to the exact output size.


def save_video(images, fps: float, prefix: str, settings: dict) -> Path:
    """VHS `VHS_VideoCombine` (`leaf.encode`) → the mp4 it wrote under ComfyUI/output/<prefix>_00001.mp4.
    A module attribute on purpose: lab.py's parity wraps it to also encode the reference's way."""
    p = Path(COMFY) / "output" / prefix
    return leaf.encode(images, fps, p.parent, p.name, settings)


class Laps:
    """Per-step wall time with a CUDA sync at each boundary (GPU work is async,
    so an unsynced timer would charge a step's kernels to the next step).
    `progress(name, None, None)` is called as each step finishes."""

    def __init__(self, progress=None):
        import torch

        self._sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        self._progress = progress
        self._sync()
        self._t = time.perf_counter()
        self.s: dict[str, float] = {}

    def __call__(self, name: str) -> None:
        self._sync()
        now = time.perf_counter()
        self.s[name] = round(now - self._t, 3)
        self._t = now
        if self._progress:
            self._progress(name, None, None)
        _check_interrupt()


@contextlib.contextmanager
def progress_ticks(progress):
    """While active, ComfyUI progress-bar ticks (the diffusion nodes' steps, e.g. KSampler) call
    `progress(class_type, value, total)` of the running node. No-op when `progress` is None. Restores
    the previous hook (in-process ComfyUI has none: only its server's `start_comfyui` installs one)."""
    if progress is None:
        yield
        return
    import comfy.utils

    prev = comfy.utils.PROGRESS_BAR_HOOK
    comfy.utils.set_progress_bar_global_hook(
        lambda value, total, _preview, node_id=None: progress(_RUNNING, value, total))
    try:
        yield
    finally:
        comfy.utils.set_progress_bar_global_hook(prev)


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------

esrgan_fp16 = leaf.esrgan_fp16  # step 13's default fp16 path (batch 1, S3)


def stretch_levels(frames, strength: float):
    """Stretch the whole loop's levels toward full range: one linear curve, the same on R, G, B (no hue shift),
    from the brightness (max channel = the light a pixel throws on the wall) percentiles LEVELS_CLIP of every
    frame together — per-frame curves would pump and break the loop seam. strength 0 = untouched, 1 = those
    percentiles land on black / white, in between moves both points proportionally. Runs on the GPU on the
    first-pass frames (≈ 10 ms); frames (N, H, W, 3) float in [0, 1] → same shape, device and dtype."""
    import torch

    if strength <= 0:
        return frames
    x = frames.to(leaf._device())
    v = x[:, ::2, ::2].amax(-1).flatten().float()
    v = v[::max(1, v.numel() // 4_000_000)]  # torch.quantile takes ≤ 16M values; 4M is plenty
    lo, hi = torch.quantile(v, torch.tensor(LEVELS_CLIP, device=v.device)).tolist()
    if hi - lo < 1 / LEVELS_MAX_GAIN:  # a flat loop: stretch around its middle, at most LEVELS_MAX_GAIN×
        mid = (lo + hi) / 2
        lo, hi = mid - 0.5 / LEVELS_MAX_GAIN, mid + 0.5 / LEVELS_MAX_GAIN
    black, white = strength * max(lo, 0.0), 1 - strength * (1 - min(hi, 1.0))
    return ((x - black) / (white - black)).clamp_(0, 1).to(frames.device, frames.dtype)


def texture_flow(
    *,
    images: list[str],               # 1–6 local style image paths, in order
    n_seconds: float,
    output_width: int,               # exact output_video size; the first pass: contract.first_pass_size
    output_height: int,
    base_model: str,                 # checkpoint name, e.g. "SD15/juggernaut_reborn.safetensors"
    use_controlnet1: bool,
    control_input: str | None,       # local image/gif/mp4 path; None → black video
    preprocessor1: str,
    controlnet_strength1: float,
    denoise: float,
    control_input_fit_strategy: str,  # "stretch" | "fill / crop" | "pad"
    map_shape_input_to_ip_masks: bool,
    mapping_mode: str,
    n_steps: int,
    motion_scale: float,
    use_upscale: bool,
    upscale_resolution: int,
    upscale_esrgan: bool,
    diffusion_mask: str | None,      # local image/mp4 path; None → white (diffuse everywhere)
    seed: int,
    auto_levels: float = 0.0,        # 0–1 levels stretch after the first pass (step 11b); 0 = the graph's output
    nag_scale: float = 5.0,          # NAG φ on every step of both passes (the graph: cfg 1.5 instead, REFERENCE_EXP)
    density: float = 0.33,           # first-pass megapixels, only with use_upscale
    prompt: str = "",                # positive text prompt of both passes (the graph: "")
    ip_adapter_weight_type: str = "linear",  # IPAdapterAdvanced weight_type of every style (native.attention)
    style_softness: float = 0.1,     # step 4: mask blur σ / short side (the graph: 0.1 = KMEANS_SOFTNESS 5)
    style_blend: str = "attention",  # tokens = one softmax over all styles' tokens (native only); graph: attention
    style_paths: str = "",           # step 4: per-region style paths "1>2, 3" (native only; tflab/fields.py)
    style_hold: float = 0.0,         # step 4: share of a crossfade / path segment held pure (0 = always fading)
    output_codec: str = "h264",      # "h264" | "hevc10" (the two diffusion outputs)
    rife_multiplier: int = 4,        # step 14: output_video at 8 fps × this (the graph: 3 → 24 fps)
    loop_noise: float = 0.0,         # step 11: share of loop-periodic start noise (native only); 0 = the graph's
    draft: bool = False,             # first-pass stage only: stop after 11b (no 12, 13, stretch), output at its size
    resume: dict | None = None,      # finish stage only: {"latent", "previews"} of a draft (native only)
    keep_latent: bool = False,       # also return the first-pass latent (CPU, fp32) as result["latent"]
    out_prefix: str = "textureflow",  # subfolder of ComfyUI/output/ for this render's files
    progress=None,                   # optional progress(stage, step, total) callback; never changes pixels
    exp: dict | None = None,         # lab-only experiment knobs (tflab/exp.py); None = production behaviour
) -> dict:
    """Render one TextureFlow video. Args = api.yaml's parameters (resolved:
    no defaults applied here, media as local paths). Returns
    {"outputs": {name: Path}, "info": {...}} with the four mp4s
    output_video / first_pass_video / control_signal_preview / mapping_motion_preview;
    info["stage_s"] is the wall time per step.

    Two stages (draft → pick → finish, docs/reference/pipeline.md "Draft and finish"): the **first-pass stage**
    (steps 1–11: setup, conditioning, sampling) and the **finish stage** (decode, 11b auto levels, 12–15).
    `draft=True` runs the first-pass stage plus 11b, 14 and 15 at the first pass's own size (a preview that
    *is* the final's first pass); `resume={"latent": <that latent>, "previews": {name: mp4 path}}` skips the
    first-pass sampling (steps 5, 8 and 10–11; steps 2–4 rerun, they build the latent pass's conditioning) and
    finishes from the latent, copying the draft's two preview videos. Same args + seed → the full render's
    pixels, up to VAE-chunking noise (trap in pipeline.md). `keep_latent` returns the latent so a caller can
    save it (`tflab/drafts.py`).

    `progress` gets two kinds of calls: (step_name, None, None) as each step of
    info["stage_s"] finishes, and (class_type, i, n) on the running node's
    progress-bar ticks, e.g. ("KSampler", 3, 6).

    `exp`: lab-only overrides (tflab/exp.py `KNOBS`); every `X.get(knob, default)` below falls back to the
    production value, so exp=None renders exactly what production renders."""
    import torch

    from tflab import exp as exp_mod
    from tflab import fields

    X = exp_mod.check(exp)
    base_model = X.get("base_model", base_model)  # lab: any SD1.5 checkpoint under models/checkpoints/
    # Steps 6–12: tflab/native unless asked otherwise; a knob only the ComfyUI nodes implement picks them
    comfy_only = sorted(set(X) - NATIVE_KNOBS - MODEL_KNOBS)
    native = X.get("native", not comfy_only)
    if native and comfy_only:
        raise ValueError(f"exp knob(s) {comfy_only} have no native path yet")
    if not native and loop_noise > 0:
        raise ValueError("loop_noise has no ComfyUI path (tflab/native only)")
    style_blend = X.get("style_blend", style_blend)
    if style_blend not in ("attention", "tokens"):
        raise ValueError(f"style_blend must be attention | tokens, not {style_blend!r}")
    crossfade = mapping_mode == "crossfade" and not map_shape_input_to_ip_masks
    style_paths = X.get("style_paths", "crossfade" if crossfade else style_paths) or None
    style_field = X.get("style_field", "flow_noise" if mapping_mode == "flow_noise" else None)
    if map_shape_input_to_ip_masks:
        style_field = None
    if not native and (style_blend == "tokens" or style_paths):
        raise ValueError("style_blend tokens / mapping_mode crossfade / style_paths have no ComfyUI path (tflab/native "
                         "only): pass exp {'style_blend': 'attention'}")
    if X.get("style_path_blend", "attention") not in fields.PATH_BLENDS:
        raise ValueError(f"style_path_blend must be one of {fields.PATH_BLENDS}, not {X['style_path_blend']!r}")
    if not native and _LOOP is None:
        raise RuntimeError("the ComfyUI path needs ComfyUI loaded in-process (Renderer(comfy=True), the lab)")
    if resume is not None and (not native or draft):
        raise ValueError("a finish (resume) runs the native path only, and is never itself a draft")

    def ticker(stage):
        """progress(stage, i, n) for a step's own ticks, and the interrupt check at each tick."""
        def tick(i, n):
            _check_interrupt()
            if progress:
                progress(stage, i, n)
        return tick

    _INTERRUPT.clear()
    if not native:
        import comfy.model_management
        import nodes

        nodes.interrupt_processing(False)
        comfy.model_management.cleanup_models_gc()
    input_dir = Path(COMFY) / "input"
    codec = OUTPUT_CODECS[output_codec]
    video_hq = {**codec, "save_metadata": True}
    lap = Laps(progress)
    gpu_s = None

    with torch.inference_mode(), progress_ticks(progress if not native else None):
        if native:  # every weight this job reads starts loading now, in parallel, overlapping steps 1–5
            model_manager().begin(job_needs(base_model=base_model, use_controlnet1=use_controlnet1,
                                            preprocessor1=preprocessor1, upscale_esrgan=upscale_esrgan and not draft,
                                            X=X, first_pass=resume is None),
                                  prefetch=X.get("prefetch", True), budget_gb=X.get("model_budget_gb"),
                                  headroom_gb=X.get("model_headroom_gb"))
        # -- 1. Frame budget [7, 18, 9] and sampling steps [8] -----------------
        n_target = int(round(float(n_seconds) * FPS))            # frames wanted at 8 fps
        max_frames = int(round(n_target * 1.25))
        steps = int(round(max(4, n_steps * denoise ** 0.75)))    # img2img needs fewer effective steps
        steps = X.get("steps", steps + X.get("steps_delta", 0))
        # Guidance [14] (spec 2.0.0): NAG, Normalized Attention Guidance in the cross-attentions, φ = nag_scale, on
        # every step of both passes at cfg 1.0 (one UNet pass per step; Xander chose it over cfg 1.6 on the first
        # 70 % of first-pass steps, 2026-10-22; docs/reference/native.md "Guidance: NAG"). cfg 1.0 without guidance
        # costs the HD look (bisect: rated 2 vs 4). Lab: exp guidance "cfg" = that old cfg schedule (knobs cfg /
        # cfg_fraction / upscale_cfg; the graph's 1.5 throughout is REFERENCE_EXP); exp nag {} = no guidance at all.
        if X.get("guidance", "nag") == "nag":
            cfg, cfg_fraction, upscale_cfg = 1.0, 1.0, 1.0
            nag = X.get("nag", {"scale": nag_scale, "fraction": 1.0, "latent_pass": True}) or None
        else:
            (cfg, cfg_fraction, upscale_cfg), nag = CFG_SCHEDULE, X.get("nag")
        cfg, upscale_cfg = X.get("cfg", cfg), X.get("upscale_cfg", upscale_cfg)
        cfg_steps = X.get("cfg_hi_steps", math.floor(X.get("cfg_fraction", cfg_fraction) * steps + 0.5))
        if cfg_steps <= 0:
            cfg = 1.0
        cfg_switch = cfg_steps if (cfg != 1.0 and cfg_steps < steps) else None  # the step cfg drops to 1.0 at
        rife_multiplier = X.get("rife_multiplier", rife_multiplier)  # 4: 8 fps → 32 fps (the graph: 3 → 24)
        out_fps = OUTPUT_FPS if rife_multiplier == 3 else FPS * rife_multiplier  # ×3 keeps the graph's literal
        out_wh = (output_width, output_height)
        width, height = first_pass_size(output_width=output_width, output_height=output_height, density=density,
                                        use_upscale=use_upscale, upscale_esrgan=upscale_esrgan)
        w = int(round(X.get("width", width) / 16) * 16)          # [27] WidthHeightPicker
        h = int(round(X.get("height", height) / 16) * 16)

        def latent_input(frames):
            """Step 12's input: the first pass resized to the latent pass's size, the output's shape at the pixel
            count of a 16:9 frame upscale_resolution wide, never fewer than the first pass."""
            res = X.get("upscale_resolution", upscale_resolution)
            return resize(frames, *snap_size(output_width / output_height, max(res * res * 9 / 16, w * h)),
                          "stretch", 8)[0]

        # -- 2. Style images [16, 114] ------------------------------------------
        # The graph's LoadRandomImage on a folder of the images, sorted = the given order
        styles = leaf.load_styles(images)                            # (n, H, W, 3), uniformly cropped
        n_styles = styles.shape[0]
        styles = resize(styles, 1024, 1024, "fill / crop", 8)[0]
        lap("styles")

        # -- 3. Control input ("shape input") [37, 9, 43, 44] -------------------
        control_path = control_input or str(input_dir / BLACK_VIDEO)
        control_frames, n_control = leaf.load_media(control_path, image_load_cap=max_frames, force_rate=FPS,
                                                    max_res=1280)
        # Eden_DetermineFrameCount, policy "round up": a whole number of control-clip loops, capped
        if n_control <= 1:
            n_frames = max(1, min(n_target, max_frames))
        else:
            n_frames = max(1, min(math.ceil(n_target / n_control) * n_control, max_frames))
        control_fit = resize(control_frames[:n_frames].clone(), w, h, control_input_fit_strategy, 8)[0]
        lap("control_input")

        # -- 4. Style mapping: which style image goes where, per frame [6, 53, 113, 58, 384] --
        # Style fields (docs/reference/native.md "Style fields"): style_softness = the masks' blur σ as a fraction of
        # the short side (the graph's KMEANS_SOFTNESS 5 = 0.1); mapping_mode crossfade = one region (the whole frame)
        # cycling through every style and back; lab exp style_paths = regions that each cycle through styles
        # (one k-means cluster per region; tflab/fields.py), blended by exp style_path_blend
        softness = X.get("style_softness", style_softness) * 50  # kmeans_masks: σ = softness · 0.02 · short side
        paths = fields.parse_style_paths(style_paths, n_styles) if style_paths else None
        n_regions = len(paths) if paths else n_styles
        if map_shape_input_to_ip_masks:
            motion_source = control_fit
        else:  # crossfade: any band mode (only its size is used)
            motion_source = leaf.rgb_bands(n_frames, n_regions, BANDS_VISIBLE, "concentric_circles_outwards"
                                           if crossfade or mapping_mode == "flow_noise" else mapping_mode, w, h)
        motion_map, gen_w, gen_h = resize(motion_source, w, h, "fill / crop", 8)
        motion_map = loop_to(motion_map, n_frames)
        if style_field and n_regions > 1:  # procedural fields instead of bands + k-means (edge_grow: lab only)
            edge = None
            if style_field == "edge_grow" and diffusion_mask:
                edge = leaf.load_media(diffusion_mask, image_load_cap=n_frames, force_rate=FPS, max_res=1280)[0]
                edge = loop_to(resize(edge, w, h, "stretch", 0)[0], n_frames)[:, :, :, 0]
            style_masks = fields.procedural_masks(style_field, n_frames, n_regions, w, h,
                                                  X.get("style_softness", style_softness), seed, edge)
        elif not paths or n_regions > 1:
            style_masks = leaf.kmeans_masks(motion_map, n_regions, softness)  # 8 per-style masks + combined
        else:  # style paths with one region: the whole frame
            ones = torch.ones(motion_map.shape[:3], device=motion_map.device)
            style_masks = (ones,) + (torch.zeros_like(ones),) * 7 + (ones,)
        style_fields = None
        if paths:
            weights = [fields.envelopes(pth, n_frames, n_styles, X.get("style_hold", style_hold)) for pth in paths]
            style_fields = {"regions": list(style_masks[:n_regions]), "weights": weights,
                            "blend": X.get("style_path_blend", "attention")}
            shade = torch.arange(n_styles, dtype=torch.float32) / max(n_styles - 1, 1)  # preview: style 1 black
            style_masks = style_masks[:8] + (sum(r * (wt @ shade).to(r.device).reshape(-1, 1, 1)
                                                 for r, wt in zip(style_fields["regions"], weights, strict=True)),)
        mapping_preview = leaf.mask_to_image(style_masks[8])           # [70]
        del motion_source, motion_map  # host RAM: the texture_flow locals are otherwise alive until it returns
        lap("style_mapping")

        # -- 5. Diffusion mask: where the sampler may change pixels [410, 405, 393, 407, 398, 399] --
        if resume is None:  # a finish doesn't sample the first pass: no mask
            mask_path = diffusion_mask or str(input_dir / WHITE_IMAGE)
            mask_frames = leaf.load_media(mask_path, image_load_cap=n_frames, force_rate=FPS, max_res=1280)[0]
            mask_frames = loop_to(resize(mask_frames, w, h, "stretch", 0)[0], n_frames)
            noise_mask = mask_frames[:, :, :, 0]                            # ImageToMask, red
            noise_mask = leaf.grow_mask(noise_mask, 3, tapered_corners=True)
            noise_mask = leaf.mask_blur(noise_mask, 9)
            del mask_frames  # only its red channel was used
            lap("diffusion_mask")

        first_latent = None  # the sampled first-pass latent (keep_latent / a draft's bundle)
        if native:  # steps 6–12 through tflab/native: the same latents as the ComfyUI branch below, bit for bit
            from tflab.native import render as nr

            nm = native_models()
            nm.stack(base_model)
            negative_prompt = {"yogi": NEGATIVE_PROMPT + ", embedding:NEG_EMBED_STABLE_YOGI_V3",
                               "fastneg": NEGATIVE_PROMPT + ", embedding:FastNegativeV2",
                               }.get(X.get("negative"), NEGATIVE_PROMPT)
            lap("base_model")
            # loop noise: the arg mixes the first re-noise only (`per_step` 1 = the effective start noise, see
            # sampling.sample); the exp knob takes the full dict (every step, harmonics, latent pass)
            noise_cfg = X.get("loop_noise", {"rho": loop_noise, "per_step": 1} if loop_noise > 0 else None)
            common = {"checkpoint": base_model, "styles": styles, "style_masks": style_masks, "n_styles": n_styles,
                      "motion_scale": motion_scale, "motion_effect": MOTION_EFFECT, "motion_end": AD_END_PERCENT,
                      "ip_weight": IPADAPTER_WEIGHT, "ip_weight_type": ip_adapter_weight_type,
                      "prompt": prompt, "negative_text": negative_prompt, "fuse": X.get("fuse", FUSE),
                      "windows": X.get("windows", WINDOWS), "style_blend": style_blend,
                      "style_fields": style_fields}
            if resume is None:  # ---- first-pass stage: steps 8, 10–11 ----
                if X.get("hint") == "raw":
                    hint = control_fit
                else:
                    hint = preprocess(preprocessor1, control_fit, int(round(min(gen_w, gen_h))))
                lap("controlnet")  # `hint` stays unlooped (often one frame): looped only for the sampler and preview
                control = nr.ControlSpec(X.get("controlnet_model", CONTROLNETS[preprocessor1]), loop_to(hint, n_frames),
                                         controlnet_strength1, X.get("cn_end_percent", CN_END_PERCENT)) \
                    if use_controlnet1 else None
                # no load may still run while the sampler draws its noise: loaders' random init uses torch's global
                # generators, the noise `torch.manual_seed(seed)` (ESRGAN / RIFE are the only ones that can be left)
                model_manager().wait_all()
                timers = {} if "cn_once" in X else None  # exp cn_once set: ControlNet vs UNet GPU s → info
                latent = nr.first_pass(nm, **common, control_fit=loop_to(control_fit, n_frames),
                                       noise_mask=noise_mask, denoise=denoise, steps=steps, seed=seed, cfg=cfg,
                                       cfg_steps=cfg_switch, control=control, loop_noise=noise_cfg, nag=nag,
                                       cn_once=bool(X.get("cn_once", True)), timers=timers,
                                       full_denoise_at=FULL_DENOISE_AT, callback=ticker("KSampler"))
                del control
                if timers is not None:
                    from tflab.native.sampling import timing_s

                    gpu_s = timing_s(timers)
                lap("sample")
                first_latent = latent
            else:  # ---- finish stage from a draft's latent ----
                latent = resume["latent"]
                # the latent pass draws noise from torch's global generator too: no load may still be running
                model_manager().wait_all()
                lap("resume")
            # ---- finish stage: decode, 11b, 12 ----
            frames = nr.decode(nm, base_model, latent)
            lap("vae_decode")
            frames = stretch_levels(frames, X.get("auto_levels", auto_levels))
            first_pass = frames
            lap("auto_levels")
            if use_upscale and not draft:
                # no local name: latent_pass drops the frames once it has encoded them
                latent = nr.latent_pass(nm, **common, frames=latent_input(frames),
                                        steps=X.get("upscale_steps", UPSCALE_STEPS),
                                        denoise=X.get("upscale_denoise", UPSCALE_DENOISE), seed=seed,
                                        cfg=upscale_cfg, nag=nag, callback=ticker("KSampler"),
                                        loop_noise=noise_cfg if (noise_cfg or {}).get("latent_pass") else None)
                frames = nr.decode(nm, base_model, latent)
                lap("upscale_pass")
        else:
            if nag:
                raise ValueError("NAG runs on the native path only: with ComfyUI-only knobs pass exp "
                                 "{'guidance': 'cfg'} (or {'nag': {}} for no guidance)")
            # -- 6. Base model + LCM LoRA + prompts [1, 3, 4, 5] ---------------------
            sd_model, clip, vae = cached_node("CheckpointLoaderSimple", ckpt_name=base_model)
            if "vae" in X:
                vae = cached_node("VAELoader", vae_name=X["vae"])[0]
            if X.get("lcm_lora", True):
                model, clip = cached_node("LoraLoader", model=sd_model, clip=clip, lora_name=LCM_LORA,
                                          strength_model=1, strength_clip=1)
            else:
                model = sd_model
            negative_prompt = {"yogi": NEGATIVE_PROMPT + ", embedding:NEG_EMBED_STABLE_YOGI_V3",
                               "fastneg": NEGATIVE_PROMPT + ", embedding:FastNegativeV2",
                               }.get(X.get("negative"), NEGATIVE_PROMPT)
            positive = cached_node("CLIPTextEncode", text=prompt, clip=clip)[0]
            negative = cached_node("CLIPTextEncode", text=negative_prompt, clip=clip)[0]
            lap("base_model")

            # -- 7. IP-Adapter: style image i conditions the region of mask i [63, 84..106] --
            model, ipadapter = cached_node("IPAdapterUnifiedLoader", model=model, preset=IPADAPTER_PRESET)
            ipa = dict(X.get("ipa", {}))  # extra IPAdapterAdvanced inputs (apply_ipadapter takes them all)
            neg_noise = ipa.pop("neg_noise", None)  # {"type", "strength", "blur"}: IPAdapterNoise as image_negative
            # One slot per style. The graph always chains six, missing styles repeating the last one under an empty
            # mask, which adds exactly zero to the attention output: skipping them is pixel-identical (S5, 2026-10-21).
            n_slots = MAX_STYLE_SLOTS if X.get("ip_slots") == "all" else n_styles
            for i in range(n_slots):
                start = min(i, n_styles - 1)                                    # essentials ImageFromBatch+
                extra = dict(ipa)
                if neg_noise:
                    extra["image_negative"] = node("IPAdapterNoise", **neg_noise,
                                                   image_optional=styles[start:start + 1])[0]
                model = node("IPAdapterAdvanced", model=model, ipadapter=ipadapter, image=styles[start:start + 1],
                             weight=IPADAPTER_WEIGHT, **{"weight_type": ip_adapter_weight_type,
                                                         "combine_embeds": "concat",
                                                         "start_at": 0, "end_at": 1, "embeds_scaling": "V only",
                                                         **extra},
                             attn_mask=style_masks[i])[0]
            lap("ipadapter")

            # -- 8. ControlNet [129, 359, 134, 133] ---------------------------------
            # The preprocessor always runs: its output is the control_signal_preview video.
            if X.get("hint") == "raw":  # the control input itself (seg ControlNets read colours as class ids)
                hint = control_fit
            else:
                hint = preprocess(preprocessor1, control_fit, int(round(min(gen_w, gen_h))))
            hint = loop_to(hint, n_frames)
            cond_pos, cond_neg = positive, negative
            if use_controlnet1:
                controlnet = cached_node("ControlNetLoader",
                                         control_net_name=X.get("controlnet_model", CONTROLNETS[preprocessor1]))[0]
                cond_pos, cond_neg = node("ACN_AdvancedControlNetApply_v2", positive=positive, negative=negative,
                                          control_net=controlnet, image=hint, strength=controlnet_strength1,
                                          start_percent=0, end_percent=X.get("cn_end_percent", CN_END_PERCENT))[:2]
            lap("controlnet")

            # -- 9. AnimateDiff-LCM with looped context windows [194..204] -----------
            motion_model = cached_node("ADE_LoadAnimateDiffModel", model_name=X.get("motion_model", MOTION_MODEL))[0]
            m_models = node("ADE_ApplyAnimateDiffModel", motion_model=motion_model, start_percent=0,
                            end_percent=AD_END_PERCENT,
                            scale_multival=node("ADE_MultivalDynamic", float_val=motion_scale)[0],
                            effect_multival=node("ADE_MultivalDynamic", float_val=MOTION_EFFECT)[0])[0]
            beta_schedule = X.get("beta_schedule", BETA_SCHEDULE)
            sampler_name, scheduler = X.get("sampler", "lcm"), X.get("scheduler", "sgm_uniform")
            if sampler_name == "tcd":
                exp_mod.register_sampler("tcd", exp_mod.make_sample_tcd(X.get("tcd_gamma", 0.3)))

            def evolved(base, custom_cfg):
                """`base` + AnimateDiff, looped context windows, `custom_cfg` [194..204] + DifferentialDiffusion."""
                sample_settings = node("ADE_AnimateDiffSamplingSettings", batch_offset=0, noise_type="default",
                                       seed_gen="comfy", seed_offset=0, adapt_denoise_steps=False,
                                       custom_cfg=custom_cfg,
                                       sigma_schedule=node("ADE_SigmaSchedule", beta_schedule=beta_schedule)[0])[0]
                if X.get("context") == "views_only":  # S2: windows only inside the motion module
                    view = node("ADE_LoopedUniformViewOptions", view_length=16, view_stride=1, view_overlap=5,
                                closed_loop=True, fuse_method="flat", use_on_equal_length=False)[0]
                    context = node("ADE_ViewsOnlyContextOptions", view_opts_req=view, start_percent=0,
                                   guarantee_steps=1)[0]
                else:
                    fuse = ADE_FUSE.get(X.get("fuse", FUSE))
                    if fuse is None:  # ADE's overlap-linear skips the ramps on looped windows touching frame 0
                        raise ValueError(f"exp fuse {X['fuse']!r} has no ComfyUI path")
                    context = node("ADE_LoopedUniformContextOptions", context_length=16, context_stride=1,
                                   context_overlap=5, closed_loop=True, fuse_method=fuse, use_on_equal_length=False,
                                   start_percent=0, guarantee_steps=1)[0]
                m = node("ADE_UseEvolvedSampling", model=base, beta_schedule=beta_schedule, m_models=m_models,
                         context_options=context, sample_settings=sample_settings)[0]
                return node("DifferentialDiffusion", model=m, strength=1)[0]

            if cfg_switch is not None:  # cfg for the first cfg_switch steps, then 1.0 (ADE cfg keyframes)
                ms = node("ADE_SigmaSchedule", beta_schedule=beta_schedule)[0].model_sampling
                pct = exp_mod.cfg_switch_percent(ms, scheduler, steps, denoise, cfg_switch)
                hi = node("ADE_CustomCFGKeyframeSimple", cfg=cfg, start_percent=0.0, guarantee_steps=1)[0]
                custom_cfg = node("ADE_CustomCFGKeyframeSimple", cfg=1.0, start_percent=pct, guarantee_steps=1,
                                  prev_custom_cfg=hi)[0]
            else:
                custom_cfg = node("ADE_CustomCFGSimple", cfg=cfg)[0]
            ip_model = model
            model = evolved(ip_model, custom_cfg)
            lap("animatediff_setup")

            # -- 10. Starting latent [121, 123, 120, 126, 409, 206] ------------------
            # Shape input encoded = img2img base. Inside the diffusion mask it is replaced by an empty
            # latent (denoise ≈ 1) or kept (denoise < 1); the noise mask confines sampling to the mask.
            shape_latent = node("VAEEncode", pixels=loop_to(control_fit, n_frames), vae=vae)[0]
            if denoise >= FULL_DENOISE_AT:
                source = node("EmptyLatentImage", width=gen_w, height=gen_h, batch_size=n_frames)[0]
            else:
                source = shape_latent
            latent = node("LatentCompositeMasked", destination=shape_latent, source=source, x=0, y=0,
                          resize_source=False, mask=noise_mask)[0]
            latent = node("SetLatentNoiseMask", samples=latent, mask=noise_mask)[0]
            if "reference" in X:  # Q9: needs the latent's size, so it joins the conditioning here
                cond_pos, cond_neg = exp_mod.apply_reference(X["reference"], cond_pos, cond_neg, styles, style_masks,
                                                             n_styles, latent, vae, node)
            lap("start_latent")

            # -- 11. First pass [205, 207] -----------------------------------------
            latent = node("KSampler", model=model, seed=seed, steps=steps, cfg=cfg, sampler_name=sampler_name,
                          scheduler=scheduler, positive=cond_pos, negative=cond_neg, latent_image=latent,
                          denoise=denoise)[0]
            lap("sample")
            frames = node("VAEDecode", samples=latent, vae=vae)[0]
            lap("vae_decode")

            # -- 11b. Auto levels (not in the graph): cfg 1.0 lifts the black floor --
            # On the small first-pass frames, so the latent pass, ESRGAN and RIFE all start from the corrected loop.
            frames = stretch_levels(frames, X.get("auto_levels", auto_levels))
            first_pass = frames
            lap("auto_levels")

            # -- 12. Optional latent upscale second pass [224, 225, 232, 233] ------
            if use_upscale and not draft:
                big = latent_input(frames)
                # the pass reuses the first pass's model unless its cfg differs from what that model carries
                up_model = model if (upscale_cfg == cfg and cfg_switch is None) else evolved(
                    ip_model, node("ADE_CustomCFGSimple", cfg=upscale_cfg)[0])
                latent = node("KSampler", model=up_model, seed=seed, steps=X.get("upscale_steps", UPSCALE_STEPS),
                              cfg=upscale_cfg, sampler_name="lcm" if sampler_name == "tcd" else sampler_name,
                              scheduler=scheduler, positive=positive, negative=negative,
                              latent_image=node("VAEEncode", pixels=big, vae=vae)[0],
                              denoise=X.get("upscale_denoise", UPSCALE_DENOISE))[0]
                del big
                frames = node("VAEDecode", samples=latent, vae=vae)[0]
                lap("upscale_pass")

        # -- 13. Optional ESRGAN ×2, then a stretch to the exact output size [234, 235, 238]
        # Runs whenever upscale_esrgan is set, even with use_upscale off (graph behaviour). A draft stops before it, at
        # the first pass's own size (no stretch either).
        if upscale_esrgan and not draft:
            name = X.get("esrgan_model", ESRGAN_MODEL)
            esrgan = model_manager().get(esrgan_need(name, X.get("esrgan_fast", True)))
            if X.get("esrgan_fast", True):  # with the stretch below per batch, kept as uint8 (exact)
                frames = esrgan_fp16(esrgan, frames, tick=ticker("esrgan"), size=out_wh)
            else:
                frames = leaf.esrgan_tiled(esrgan, frames)
            lap("esrgan")
        if not draft and frames.dtype != torch.uint8 and (frames.shape[2], frames.shape[1]) != out_wh:
            frames = resize(frames, *out_wh, "stretch", 2)[0]  # one stretch to the exact size absorbs any snap

        # -- 14. Seamless loop + RIFE ×rife_multiplier (graph: ×3 to 24 fps) [243, 244, 245, 248]
        # Append frame 0, interpolate, drop the final (duplicate) frame.
        looped = torch.cat((frames, frames[0:1].clone()), dim=0)                  # core ImageBatch
        model_manager().get(rife_need(X.get("rife_ckpt", "rife47.pth"), strip="rife_ckpt" in X))
        rife_in = exp_mod.pad_frames(leaf.dequantize(looped), 128) if X.get("rife_scale", 1) < 1 else looped
        # quantize: RIFE writes the encode's uint8 bytes straight into one tensor (host RAM; same bytes encoded)
        smooth = leaf.rife(rife_in, root=COMFY, ckpt_name=X.get("rife_ckpt", "rife47.pth"), multiplier=rife_multiplier,
                           scale_factor=X.get("rife_scale", 1), clear_cache_after_n_frames=36, fast_mode=True,
                           ensemble=True, tick=ticker("rife"), quantize=True,
                           **RIFE_OPTS)[:, :looped.shape[1], :looped.shape[2]]
        del frames, looped, rife_in
        final = smooth[0:smooth.shape[0] - 1]  # a view: the clip is never copied
        lap("rife")

        # -- 15. Encode [249, 226, 131, 69] ------------------------------------
        outputs = {
            "output_video": save_video(final, out_fps, f"{out_prefix}/TextureFlow", video_hq),
            "first_pass_video": save_video(first_pass, FPS, f"{out_prefix}/TextureFlow_LD", video_hq),
        }
        if resume is None:
            outputs["control_signal_preview"] = save_video(loop_to(hint, n_frames), FPS,
                                                           f"{out_prefix}/control_signal_1", VIDEO_PREVIEW)
            outputs["mapping_motion_preview"] = save_video(mapping_preview, 12, f"{out_prefix}/Content_Map",
                                                           VIDEO_PREVIEW)
        else:  # a finish returns its draft's previews (the preprocessor doesn't run again)
            for name in ("control_signal_preview", "mapping_motion_preview"):
                src = Path(resume["previews"][name])
                outputs[name] = Path(shutil.copy(src, Path(COMFY) / "output" / out_prefix / src.name))
        lap("encode")
    if native:
        from tflab.native.attention import attention_xformers as attention
    else:
        from comfy.ldm.modules.attention import optimized_attention as attention
    info = {"n_frames": n_frames, "n_output_frames": int(final.shape[0]), "steps": steps,
            "cfg_steps": 0 if cfg == 1.0 else steps if cfg_switch is None else cfg_switch,  # first-pass steps above 1
            "guidance": "nag" if nag else "cfg",
            "size": [int(gen_w), int(gen_h)], "final_size": [int(final.shape[2]), int(final.shape[1])],
            "n_styles": int(n_styles), "denoiser": "native" if native else "comfy",
            "attention": attention.__name__, "stage": "draft" if draft else "finish" if resume else "full",
            "stage_s": lap.s}
    info["models"] = model_manager().finish() if native else {}  # loads, evictions, resident GB (tflab/manager.py)
    if gpu_s is not None:
        info["first_pass_gpu_s"] = gpu_s  # only with exp cn_once set (True or False)
    res = {"outputs": outputs, "info": info}
    if keep_latent:  # native only (the ComfyUI path's latent is never resumed): None there and on a finish
        res["latent"] = None if first_latent is None else first_latent.detach().to("cpu", torch.float32)
    return res

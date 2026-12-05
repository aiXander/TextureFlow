# The native denoiser (`tflab/native/`)

TextureFlow's diffusion steps 6–12 in plain PyTorch, no `comfy` import: ComfyUI-exit phase 2, built 2026-10-22
(plan and what's left: [comfyui-exit.md](../TODO/comfyui-exit.md)). **Bit-identical to the ComfyUI path at the
latent level**, rung by rung, up to a full q1-like first pass with every feature on, and first passes are
pixel-identical through `texture_flow()` (quick suite + both HD cases at today's defaults, upscale on). The point
is trainability (phase 4: [trainable-graph.md](../TODO/trainable-graph.md)), not speed.

**The production default since phase 3** (2026-10-22): `pipeline.texture_flow` takes the `if native:` branch
before step 6 unless `exp` says `{"native": False}` or sets a knob outside `pipeline.NATIVE_KNOBS` (those pick the
ComfyUI nodes; `native: True` plus one of them raises). Production's `Renderer(comfy=False)` never loads ComfyUI;
the lab's `Renderer(comfy=True)` keeps it for those knobs. What still comes from the vendored tree (files, not
ComfyUI): the tokenizer (`comfy/sd1_tokenizer`), `custom_controlnet_aux`, `rife_arch.py` (its `comfy` import made
conditional, `vendor/VENDOR.md`), the fallback media and weights under the ComfyUI-relative paths.
Interrupt: `pipeline.interrupt()` → `pipeline.Interrupted` at the next sampler step, RIFE / ESRGAN batch or step
boundary. Progress ticks come from the sampler's callback (`("KSampler", i, n)`, as before).

## Files

| File | What it reproduces | Built on |
|---|---|---|
| `models.py` | CheckpointLoaderSimple + LoraLoader (ComfyUI's fp16 merge: `w16 += fp16(α/r · up@down)`, up@down fp32 on GPU), CLIPTextEncode (+ `embedding:<name>` TI as added tokens), ControlNetLoader | diffusers `UNet2DConditionModel` / `ControlNetModel` (`cross_attention_dim=768`), transformers `CLIPTextModel` + ComfyUI's own tokenizer files |
| `vae.py` | ComfyUI's SD VAE (Encoder / Decoder / quant convs, xformers single-head attention), its encode / decode wrappers incl. the free-VRAM chunk rule | ported op for op, the checkpoint's own `first_stage_model.*` names |
| `attention.py` | ComfyUI's `attention_xformers` / `attention_pytorch`; `UNetAttnProcessor` = CrossAttention + IPAdapter_plus `Attn2Replace` / `ipadapter_attention` (V only, per-slot masks, window slicing, the SD1.5 weight types `IP_WEIGHT_TYPES` via `ip_layer_weight`); `AttnState` = the per-call `extra_options`; NAG in `_nag_attention` (below) | diffusers attention processors |
| `ipadapter.py` | CLIP-ViT-H penultimate states, `clip_preprocess`, the "plus" Resampler, `to_k_ip` / `to_v_ip` | ported |
| `motion.py` | ADE's AnimateLCM motion module (`VanillaTemporalModule` …), injected after each UNet attention / resnet like ADE's `_inject` | ported, ckpt's own names |
| `sampling.py` | ADE's "lcm avg(sqrt_linear,linear)" sigma table, KSampler sigmas (sgm_uniform, denoise tail), comfy's noise, ADE's looped windows (production: the same count spaced evenly, `even_windows` / `pipeline.WINDOWS` since 2026-10-22) + their fuse weights (`fuse_weights`: flat = the graph's, production `pipeline.FUSE` = gauss-sigma since 2026-10-22), ACN ControlNet (strength on cond and uncond, range; since 2026-10-22 run once per frame per step in 16-frame chunks and sliced per window, `Denoiser._control_all`: ControlNet is 2-D, so pixel-identical to ACN's once per window, ≈ 1 s faster at HD; exp `cn_once=False` = per window; when the all-frames residual store won't fit in free VRAM, `_store_fits` falls back to per window for that sampler, [local-gpu.md](local-gpu.md)), CFG / cfg-1 skip, KSamplerX0Inpaint + DifferentialDiffusion, the LCM loop | ported |
| `render.py` | `Models` (each weight a `Need` the model manager holds, below), `first_pass` (steps 6–11), `latent_pass` (step 12), `decode` | — |

## Guidance: NAG (production since spec 2.0.0)

Production guides with **NAG** (Normalized Attention Guidance, arXiv 2505.21179; formula = ChenDarYen/ComfyUI-NAG
`utils.nag`) instead of cfg: φ = arg `nag_scale` (default 5), τ 2.5, α 0.375, on every step of the first pass and
the latent pass, at cfg 1.0, so one UNet pass per step. It replaced cfg 1.6 on the first 70 % of first-pass steps
(Xander, 2026-10-22, batch `20261022-nag-guidance`; numbers in [benchmarks.md](benchmarks.md) "NAG guidance").

- **Mechanism** (`attention.UNetAttnProcessor._nag_attention`, every cross-attention incl. the middle block's): Z⁺ =
  what the layer computes anyway (text attention + Σ IP slots), Z⁻ = the same from the same queries with the
  negative text (`pipeline.NEGATIVE_PROMPT`) and each slot's zero-image embeds; Z̃ = φZ⁺ − (φ−1)Z⁻, scaled down where
  its per-token L1 norm exceeds τ·‖Z⁺‖, blended α·Z̃ + (1−α)·Z⁺. So cfg's two contrasts (style images vs black
  image, empty prompt vs negative prompt) are kept, but applied to attention features with a capped step size.
- **Wiring**: `pipeline.texture_flow` builds the settings dict, `render.nag_settings` validates it / fills defaults,
  `sampling.Denoiser` sets `AttnState.nag` per step (`nag_steps`), off = `None` and the processor runs the exact
  pre-NAG code (pixel-identical: proven against the pre-change baseline with exp `guidance: cfg`).
- **Native only.** The ComfyUI path has no NAG and raises unless exp `guidance: cfg` (or `nag: {}`).
  `pipeline.REFERENCE_EXP` sets `guidance: cfg`, so parity still renders the graph's cfg 1.5.
- **What was learned** (ratings 1–5 on two HD cases): the look lives in the IP-Adapter contrast; text-only NAG ≈
  no guidance (the positive prompt is empty). Past φ ≈ 4 the τ cap saturates (φ 4 ≈ φ 5). Look vs the old cfg:
  smoother, more saturated, more depth-of-field; less fine ridged surface texture. Cost ≈ +5 % sampling over plain
  cfg 1.0 (an extra 77-token text attention + 16 tokens per style per cross-attention).
- **Open**: never compared with cfg 1.5 on every step of both passes (the graph's look); τ, α and `mid` untuned;
  on small renders without the latent pass (the quick suite, 640×480) NAG looks hazier than the old cfg.
- **Lab knobs**: `guidance: cfg` = the old schedule (`pipeline.CFG_SCHEDULE`, with knobs `cfg` / `cfg_fraction` /
  `upscale_cfg`); `nag` = a dict replacing the settings (`scale`, `tau`, `alpha`, `where` all | ip | text,
  `fraction`, `mid`, `latent_pass`; `{}` = no guidance); `cfg` > 1 with NAG = both.

## Style fields (spec 2.1.0 args + lab knobs, branch `exp/style-fields`, 2026-10-22)

Xander's ask: smooth transitions *in IP-Adapter conditioning space* between style regions, and whole-frame A → B → A
over the loop (plan + open phases: [style-fields.md](../TODO/style-fields.md)). After his ratings of batch
`20261022-style-fields` ("soft borders … make it default, hard borders an option"; tokens at 0.3 "more like a faded
transition") spec 2.1.0 ships args **`style_softness`** (default 0.2; rated at 0.3, lowered by Xander 2026-10-22), **`style_blend`** (default `tokens`) and
**`mapping_mode: crossfade`** (= `style_paths "crossfade"`, blended by `style_blend`; ignored with
`map_shape_input_to_ip_masks`). `pipeline.REFERENCE_EXP` pins the graph's 0.1 / `attention`; tokens and crossfade are
native only (the ComfyUI path raises; `lab.py::trace` passes `style_blend: attention`). **Spec 2.3.0** (after
batch `20261022-fields`) adds args **`style_paths`** (per-region paths; native only; `contract.resolve_args` checks the
style numbers), **`style_hold`** (default 0.5: rated 3/5 vs 2 for 0 and 1 for 0.8 on the crossfade) and
**`mapping_mode: flow_noise`** (= exp `style_field` flow_noise; rated 3/5 at softness 0.1, an option, not a default).
Gate: each arg pixel-identical to its knob render. The exp knobs of the same names override the args;
`style_path_blend` (lerp / slerp / clip: no visible difference so far) and `style_field: edge_grow` (rated 1–2/5)
stay lab-only (`tflab/exp.py`, all in `pipeline.NATIVE_KNOBS`).

- **`style_softness`** (step 4, works on both paths): the k-means masks' blur σ as a fraction of the short side;
  the graph's `pipeline.KMEANS_SOFTNESS` 5 = 0.1 (σ = softness · 0.02 · short side, so the knob is × 50). Short side, not
  mean(w, h): today's default stays exact and portrait = landscape. 0 = hard borders (`_separable_blur` skips σ < 0.5).
- **`style_blend: "tokens"`** (production default; `attention.UNetAttnProcessor._joint`): one SDPA over every slot's 16 tokens with a
  per-pixel float bias log(m_i / Σm), output × Σm, each slot's layer weight folded into its V. Where one mask is 1
  it equals that slot's own masked attention (CPU-proven: tokens = today on hard masks and on one style); at a border
  a pixel mixes the styles' tokens in one softmax instead of summing one attention output per style. Also inside
  NAG's Z⁺ / Z⁻. `"attention"` keeps the per-slot loop (sequential `out + slot` adds: reordering them would
  change bits).
- **`style_paths`** (`tflab/fields.py`): `"crossfade"` = one region (the whole frame, no k-means) cycling through
  every style and back; `"1>2, 3"` = regions (k-means clusters = regions, not styles) each cycling through its
  styles. `fields.envelopes`: one cosine fade per path segment, rows sum to 1, frame n ≡ frame 0 so the loop closes;
  `style_hold` = share of a segment held at 100 %. Blended by **`style_path_blend`** (`render.path_slots`):
  `attention` = one slot per style, mask = Σ regions × envelope; `lerp` / `slerp` = one slot per region whose cond is
  (frames, 16, 768) (`fields.blend_embeds` at the Resampler output; slerp = direction on the great circle, norm
  linear, so 50/50 keeps the tokens' length — a lerp of random tokens drops to ≈ 0.7×). `_slot_kv` slices a per-frame
  cond by the window's `sub_idxs`; the zero-image uncond stays one embedding. The mapping preview shades each pixel
  by its style index (style 1 black). `style_path_blend: "clip"` (lab, `path_slots`) mixes the styles' CLIP hidden
  states per frame (`IPAdapterPlus.hidden`, (frames, 257, 1280)) and runs each frame's mix through the Resampler
  (`IPAdapterPlus.project`): an in-between image feature rather than a mix of finished tokens.
- **`style_field`** (`mapping_mode: flow_noise`; `edge_grow` lab only; phase 4, `fields.procedural_masks`): style regions generated as looping fields in step 4,
  replacing band animation + k-means (`mapping_mode` ignored). `flow_noise` = per-region sums of travelling waves
  (1.2–2.6 cycles per short side, each wave travelling a whole number of wavelengths per loop) over a domain-warped
  plane, seeded by the render `seed`, region = argmax. `edge_grow` = bands of the distance to the diffusion mask's
  edge (both sides; the frame border without a mask), 0.06 short side wide, plus a little looping wobble, shifting k
  bands per loop (they creep inward). Both then take kmeans_masks' border rule (one-hot → blur σ = `style_softness`
  × short side → renormalise), so `style_softness` keeps its meaning. On the GPU when there is one; scipy for the
  distance transform. Batch `20261022-fields` (`experiments/plan_fields.py`).
- **Refactor**: `_slot` = `_slot_kv` + `_slot_mask` (same ops); CPU proof against the pre-change `attention.py`:
  default path bit-identical, plain and NAG, 24 layer / window / chunk configs.

## The model manager (`tflab/manager.py`)

One registry for every GPU model a render keeps between jobs: the stack (checkpoint + LCM LoRA + VAE + CLIP
text + motion module), CLIP vision + IP-Adapter, ControlNets, the detectors with weights (DepthAnythingV2,
OpenPose, AnyLine's TEED), ESRGAN, RIFE. Built 2026-10-22 at Xander's request ("parallel loading, clever about
what to load from the args, unload when the next job needs different models").

- **What a job needs** = `pipeline.job_needs(args, exp)`, which mirrors `texture_flow`'s own conditions; keep the
  two in step. Stack always; detector unless the preprocessor has no weights (Scribble XDoG, Canny, `none`:
  free) or `hint == "raw"` (the preprocessor runs even with `use_controlnet1` off, its output is the control
  preview); IP-Adapter always (every render has styles); ControlNet only with `use_controlnet1`
  (`exp.controlnet_model` or `CONTROLNETS[preprocessor1]`); ESRGAN with `upscale_esrgan` (even without
  `use_upscale`); RIFE always (`exp.rife_ckpt`, `RIFE_OPTS`). A load `job_needs` missed still works and shows
  in `info.models.unplanned`.
- **Flow** (native path only; the ComfyUI path's own loaders are untouched, its leaf models load at first use):
  `texture_flow` calls `begin(needs)` at the top of the inference block → evict if needed, start every missing
  load on an 8-thread pool. Each step fetches its model with `get(need)` (waits on that key's single future).
  `wait_all()` runs before `first_pass`, and `finish()` closes the pool, so no idle threads end up in production's
  GPU snapshot, and fills `info["models"]`: `needed`, `loaded` (key, s, gb, background), `evicted` (key, gb,
  why), `load_wall_s`, `load_sum_s`, `waited_s`, `resident_gb`, `budget_gb`, `headroom_gb`. One log line per
  load / eviction (`[models] …`).
- **Budget / eviction**: projected = resident + new models + headroom. Over budget → evict models this job
  doesn't need, LRU first, then `empty_cache()`; a needed model is never evicted (the job runs over budget with a
  warning). Sizes are measured after a load (CUDA parameters + buffers, `manager.gpu_bytes`) and remembered by key;
  before the first load the estimate is the files' size on disk (≈ 2× for fp32 `.pth` files). Defaults: budget
  95 % of the card, headroom max(8 GB, 25 %), i.e. ≈ 67 GB of models on the 96 GB RTX PRO 6000, so production
  evicts nothing in practice. Caps per kind regardless of the budget: one stack at a time (as `Models.stack`
  always did; `TEXTUREFLOW_MAX_CHECKPOINTS`). Overrides: `ModelManager(budget_gb=, headroom_gb=)`, env
  `TEXTUREFLOW_MODEL_BUDGET_GB` / `TEXTUREFLOW_MODEL_HEADROOM_GB`, lab exp knobs `model_budget_gb`,
  `model_headroom_gb`, `prefetch` (False = serial loads at first use, the pre-manager behaviour).
- **Where the caches went**: `Models` keeps no dicts. It hands out `Need`s, and without a manager
  (`native/slices.py`) it gets a private one. The leaf caches (`leaf._DETECTORS` by preprocessor, `_RIFE_NETS`,
  `_FP16_NETS` = ESRGAN's fp16 GPU copy) stay so `native/components.py` can call leaf functions standalone; the
  manager adopts their entries and pops them on eviction (`Need.drop`). ESRGAN left `pipeline._CACHE`.
  `lab.py::_free_lab` calls `model_manager().clear()`.
- **Thread-safety, verified**: `with torch.device(...)` and `inference_mode` are per thread (`lab.py::models_check`
  checks it in the container: another thread's tensor lands on the CPU, outside inference mode). Pool threads take
  the inference / grad mode of the thread that called `begin`, so prefetched weights are inference tensors as
  before. First imports (diffusers, transformers, controlnet_aux, spandrel, rife_arch) run in the calling thread
  (`Need.pre`). The motion module (its own 1.8 GB file) loads in a side thread beside the checkpoint. That is a
  plain thread, not the pool, so it can't starve the pool. Its positional table is still computed on the CPU.
  **RNG trap**: loaders' random init draws from torch's global generators, and `sample`'s noise is
  `torch.manual_seed(seed)` + randn on the global CPU generator. A load still running while the noise is drawn
  would change pixels. Hence the `wait_all()` before `first_pass` (only ESRGAN / RIFE can still be loading there,
  both small).
- **Free-VRAM side effect** (the VAE chunk rule above): prefetching makes ESRGAN (≈ 0 GB) and RIFE (0.02 GB)
  resident before the first pass's VAE calls instead of after. A cold container already differs from a warm one by
  that much, and it can only move a chunk split on long HD decodes.

**Verified** (`lab.py::models_check`, one RTX PRO 6000 container, 2026-10-22). A = Scribble ControlNet, no
upscale; B = Depth detector + Depth ControlNet + latent pass at 640 + ESRGAN; both 320², 2 s, 4 steps. B ran under
a forced budget of 8.36 GB with 0 headroom.

| render | loaded (s, background) | evicted | resident / peak VRAM | first pass vs manager off |
|---|---|---|---|---|
| A | stack 3.29 GB 2.3 s, IP-Adapter 2.63 GB 2.3 s, CN scribble 0.72 GB 1.5 s, RIFE 0.02 GB 0.2 s | — | 6.66 / 10.4 GB | pixel-identical |
| B | detector depth 1.34 GB 2.5 s, CN depth 0.72 GB 0.4 s, ESRGAN 0.00 GB | CN scribble (0.72 GB, budget) | 8.00 / 22.4 GB | pixel-identical |

The control and mapping previews are byte-identical too. The first-pass mp4 bytes differ only by the
`creation_time=now` metadata; the final videos differ by RIFE noise (SSIM 0.98).

**Speed: parallel loading buys ≈ nothing today.** A's four models, cold volume, two fresh containers side by
side: serial 3.74 s vs parallel 3.68 s (again with 8 reserved cores, 24 visible: 3.80 vs 3.53 s). Warm page cache:
1.79 vs 1.57 s. Every model slows down in step under concurrency (RIFE 0.03 s serial vs 1.6 s in parallel), so the
loaders share a serial bottleneck that isn't CPU cores or disk. Suspected: GIL-held Python in construction /
state-dict conversion, or CUDA copies serialising on the default stream (not profiled). The overlap with steps 2–5
is worth ≤ their length (≈ 0.15 s at 320²) and slows them (A's `style_mapping` 0.04 → 0.7 s). Render A was 3.75 /
3.88 s with prefetch vs 3.92 / 3.28 s without (two runs: noise). In production the GPU snapshot already holds the
warm-up's models, so prefetch only matters on a container's first Depth / OpenPose / other-checkpoint render. The
manager's real value is the args-driven plan and the eviction. Prefetch stays on (neutral, pixel-identical);
`exp={"prefetch": False}` is the A/B switch.

## The gate: `native/slices.py`

Run in the probe container (ComfyUI booted next to the native stack, same weights, same inputs from
`test_inputs/`, the quick suite's own leaf steps):

```bash
uv run modal run --env wzrd native/probe.py::components --only slices_models,slices_sampler   # ≈ 5 min, ≈ $0.3
uv run modal run --env wzrd native/probe.py::components --only slices_trace   # debugging a rung that breaks
uv run modal run --env wzrd lab.py::ab --baseline <b> --exp '{"native": true}'   # through texture_flow()
```

`slices_models`: weights after LoRA (686 tensors), text conds (incl. Yogi TI), VAE encode / decode, CLIP vision,
IPA embeds / mask / projections. `slices_sampler`: the ladder — plain LCM (cfg 1.5, 1) → img2img 0.6 + mask + DD →
full denoise + mask → + ControlNet → + motion (16 f) → + windows (24 f) → IPA 1 slot → IPA 3 slots + windows →
q1-like (48 f, 640×480, 8 steps, cfg 1, everything). All identical on 2026-10-22 (RTX PRO 6000; q1-like ComfyUI
9.05 s vs native 8.11 s). `slices_trace` compares per UNet call (input, sigma, context, denoised) and, on the
first call, per IP-Adapter layer by module key — the tool that found the traps below. Any change under
`tflab/native/` re-runs `slices_models,slices_sampler`; a rung that stops being identical is a regression.

## Traps (each one is part of today's look)

- **The sigma table lives on the CPU.** ComfyUI's model_sampling buffers are CPU tensors; `exp` / `log` on the
  GPU differ in the last bit, which moved the first step's sigma 19.880379 → 19.880377 and every latent by
  PSNR ≈ 35 after 4 steps (`LcmSchedule(device="cpu")`).
- **The middle block's IP-Adapter never runs.** IPAdapter_plus patches `("middle", 1)`; ComfyUI's UNet labels
  its middle block `("middle", 0)`, so key "31" is never called and the graph's IPA conditions 15 of 16
  cross-attentions. The native processor skips the mid block too (`set_unet_processors`). "Fixing" it changes
  every render with styles. It still counts in the layer index the weight types read (ComfyUI's
  `transformer_index`: inputs 0–5, middle 6, outputs 7–15), so `ip_layer_weight` maps key 2n+1 to n, or n + 1 for
  the outputs. Checked against IPAdapter_plus's own code (exec'd on the vendored source) for all 10 types × 15
  layers: identical weights; no render yet. "weak middle" / "strong middle" and the "precise" / "style and
  composition" variants aren't ported (see the comment at `_IP_LAYERS`).
- **The text encoder takes one 77-token chunk** (`models.TextEncoder`): a longer `prompt` is truncated, where
  ComfyUI would add chunks, and `(word:1.2)` weighting is plain text. Equal to ComfyUI only for short plain prompts.
- **CLIP vision is mixed precision**: fp16-rounded weights except `pre_layrnorm`, `post_layernorm` and
  `visual_projection` (kept fp32), fp32 compute, SDPA (`CLIPVisionH.KEEP_FP32`). Rounding all of them is
  rel 2e-3 off; fp32 weights 4e-3.
- **AnimateLCM ships no `pos_encoder.pe`**: ADE builds the sinusoid table, 64 long; stored tables win.
- **ComfyUI's VAE, not diffusers'**: diffusers' bf16 encode is 4× further from fp32 (Linear vs 1×1 conv q/k/v,
  SDPA vs xformers). Chunking also matters: a different chunk size changes a frame's last bits, so `VAE` sizes
  chunks with ComfyUI's rule (`int(free VRAM / (2178·h·w·64·2))` decode, `1767·H·W·2` encode).
- **Order of the cond batch**: uncond first (`[1, 0]`), as ComfyUI batches it; at cfg exactly 1.0 the uncond
  pass is skipped and its prediction is 0 (ComfyUI's `0 / 1e-37`), so the CFG line stays `0 + (c − 0)·1`.
- **Step 0 is thrown away without a diffusion mask** (found 2026-10-22, branch `exp/loop-noise`). The default
  white mask goes through `mask_blur` and comes out 0.9999998, not 1.0; at step 0 DifferentialDiffusion's
  threshold is exactly 1.0, so `m = mask >= 1` is all 0 and `sample` replaces step 0's denoised result with the
  input latent. So the start noise (`comfy_noise`) has no effect on the pixels (a ρ 0.5 change of it rendered
  q1 pixel-identical), and step 0's UNet call is wasted (≈ 1/n_steps of `sample`). The first LCM re-noise
  (GPU generator, after step 0) is the noise the render really starts from. ComfyUI does the same, so it's part
  of today's look; skipping that call (or making the mask exactly 1) is a separate speed / look decision.
- Other ComfyUI-vs-diffusers pitfalls (`cross_attention_dim`, offline configs, xformers fp32 self-test on
  Blackwell): [comfyui-exit.md](../TODO/comfyui-exit.md) "Dependencies", [benchmarks.md](benchmarks.md).

## Speed

Modules are built straight on the GPU (`models.on_device()`; random init there is milliseconds) and then filled
from the files; only the motion module's positional table is computed on the CPU (GPU sin / exp round
differently). Native weight load (checkpoint + LoRA + motion) 2.2 s. `ab` quick suite, cold containers, RTX PRO
6000, 2026-10-22 (`09e7854` + GPU init): q1 18.0 s native vs 25.8 s ComfyUI path (most of that gap is the
baseline's slow hevc encode, not the denoiser), q2 17.7 vs 19.2 s; `base_model` +1.0 / +1.6 s, `sample`
+1.6 / +1.1 s (first-call CLIP-vision / ControlNet loads land there; the lab warm-up only warms the ComfyUI path).
Per call, `slices_sampler` has native at or below ComfyUI (q1-like first pass 8.3 vs 9.4 s).
HD sign-off (`lab.py::batch --plan native_vs_comfy`, stamp `20261022-native`, warm containers, both paths warmed,
today's defaults, final 1920×1080): first passes pixel-identical; render hd_regions 62.9 s native vs 65.2 s ComfyUI,
hd_scribble 69.7 vs 73.7 s (per stage equal ± 1 s; `sample` 23.4 / 30.5 s either way). Final-video SSIM 0.988 /
0.978; RIFE's pass-through source frames differ by mean 1.5 LSB, below the 2.0 of the no-upscale q1 / q2 pair whose
RIFE inputs are identical, so the latent pass + ESRGAN sit inside the RIFE + encode noise (not checked bit for bit:
no output carries the pre-RIFE frames).

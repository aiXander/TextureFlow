# ComfyUI exit — port plan

Answer to N2 in [`next-steps.md`](next-steps.md) ("do we still need ComfyUI?"). Measured 2026-10-21 on the
RTX PRO 6000 with the `native/` probes ([evidence](#evidence) below).

**Verdict: a full exit is feasible.** Renders execute only **8.5 %** of the vendored statements. Every
heavy model has been checked: run natively on the same weights, it is **bit-identical or at the precision
floor** of what ComfyUI computes, with one real difference (the motion module's GroupNorm axis, fixed by a
5-line wrapper). That includes a native LCM loop + sigma schedule driving the diffusers UNet, which matches
ComfyUI's KSampler bit for bit. What has no native equivalent is a small, well-defined set of
TextureFlow/ADE behaviours (≈ 400–600 lines to write, listed under the plan). The ComfyUI runtime itself
(model management, ModelPatcher, node registry, server) is not needed at all.

## The plan (open work)

Order = smallest independent slice first. Each slice keeps `texture_flow()` runnable and is checked against
the current lab pipeline on the `ab` quick suite (`lab.py::ab`). Where the slice runs the same code (phase 1),
the check is pixel parity (`lab.py::parity`; ComfyUI's VAE decode chunks frames by free VRAM, so a native
decode with fixed chunking only matches it while ComfyUI decodes in one chunk — ≤ ≈ 26 frames at 768×448
on L40S; `docs/reference/pipeline.md` traps). Phase 2 turned out bit-identical too, so phase 3's check is
first-pass pixel parity where the VAE chunks agree, else first-pass SSIM in the run-to-run band + the sheets
by eye. A port that changes the look is a regression. Effort =
normal-path agent time (≈ 2× AI speedup over solo).

| Phase | What | Check | Effort |
|---|---|---|---|
| **0** | Cheap wins inside today's pipeline (below). Behaviour-neutral. | `parity` | **done**; 1 optional item open |
| **1** | **Leaf I/O off the node API** — done 2026-10-21 (`9d7295b`): `tflab/leaf.py`. See [pipeline.md](../reference/pipeline.md). | `c_leaf` | done |
| **2** | **The native denoiser** — done 2026-10-22 (`20f6a11`): `tflab/native/`, bit-identical at the latent level. See [native.md](../reference/native.md). | `native/slices.py` | done |
| **3** | **Native is the default, production never loads ComfyUI** — done 2026-10-22: `Renderer(comfy=False)` in production, the lab keeps the ComfyUI nodes (`comfy=True`) for `exp={"native": False}` and knobs outside `NATIVE_KNOBS`; `rife_arch`'s `comfy` import made conditional (VENDOR.md); interrupt via `pipeline.interrupt()`. Both HD cases at today's defaults: first passes pixel-identical, final video at RIFE's floor; Xander: full suite skipped, two renders side by side instead (stamp `20261022-native`). See [native.md](../reference/native.md). Ships with the next push of `main`. | HD batch, `vs_deployed` | done |
| **4** | **Training-ready graph** — a sprint of its own, Xander builds it next: [trainable-graph.md](trainable-graph.md). | a gradient step on one window | 1 day |

**What stays vendored for now:** `custom_controlnet_aux` (its `src/` is already a standalone package;
proven bit-identical when called directly), `rife_arch.py` (plain torch), and the frozen reference tree +
`reference/` forever (the parity baseline and the fallback app `comfyui_app/`). Production moves only
with the next push of `main` (= deploy; ask Xander).

**Dependencies:** `diffusers==0.31.0`, `peft==0.14.0`, `transformers==4.49.0` are already in
`requirements.lock` (no image rebuild needed). Offline traps found on the way: diffusers' default
`UNet2DConditionModel()` / `ControlNetModel()` configs need `cross_attention_dim=768` (default 1280) and
`sample_size=64`; `load_lora_weights` must get a state dict, not a path (`HF_HUB_OFFLINE=1`); configs are
written inline, never fetched.

## Phase 0 (cheap wins): done, ships with the pending release

Detector cache (`comfyui_controlnet_aux/utils.py::cached_detector`) + `--disable-api-nodes`
(`tflab/service.py::COMFY_FLAGS`); no depth preload in the warm-up (Xander). Done — see
[benchmarks.md](../reference/benchmarks.md) ("phase 0") and `vendor/VENDOR.md` (local patches).

Open (optional): **frame batching of preprocessors** (`common_annotator_call` loops per frame): only video
control inputs have more than one frame (depth ≈ 0.08 s/frame warm). Not tried; ship only if pixel-identical.

## Facts for later phases (no action now)

- **ComfyUI's VAE decode peaks at 18.1 GB** for 24 frames at 768×448 (`--highvram` decodes huge batches);
  diffusers in batches of 8: 5.6 GB, same speed. Irrelevant on 96 GB, relevant for the 24 GB RTX 3090 plan
  (`local-gpu.md`) and the 1280 upscale pass.
- A native pipeline boots **≈ 4.5 s faster** per cold container (ComfyUI import + node registration on top
  of torch). Production hides most of that behind its GPU snapshot, so this matters for the lab and the
  local backend more than for WZRD.

## Risks — above all the look

- **Phase 2's behaviours are reproduced and gated** ([native.md](../reference/native.md): the sigma table,
  effect 1.1, motion off after 95 %, per-frame GroupNorm, shifting windows, IPA 1.25 V-only, the precision
  picks, ADE's noise). Anything that edits `tflab/native/` re-runs `native/slices.py`; a "cleanup" that moves a
  rung off identical is a look change.
- **Precision picks depend on the GPU** (ComfyUI's VAE is bf16 on Blackwell, maybe fp32 elsewhere): the gate
  has only run on the RTX PRO 6000 (production's GPU); re-run it before production moves to another GPU type.
- **Phase 4 will move pixels on purpose** (unfused LoRA, autograd-friendly ops): measure it against the frozen
  native path, not ComfyUI.
- RIFE is nondeterministic on GPU: on random frames the node differs from *itself* at PSNR 57 (max 0.14),
  so judge RIFE ports against that floor, never pixel-exact (`pipeline.md` traps measured ≤ 1 LSB on real
  frames).

## Evidence

Measured 2026-10-21 (`native/` probes; numbers and tables in [benchmarks.md](../reference/benchmarks.md), "ComfyUI vs native"; re-running: [lab.md](../reference/lab.md), "`native/`"). Renders run 8.5 % of the 110k vendored statements (125 of 660 files); ≈ 2.8k of the 9.3k render statements are runtime plumbing a native pipeline drops, 1.3k SD1.5 model code diffusers/transformers replace bit-identically, 1.7k preprocessors (kept as a library) and ≈ 2.2k (ADE + ACN + IPA) the behaviours phase 2 ports. Per component native is the same speed or slightly faster; speed is not the reason to exit, trainability is.


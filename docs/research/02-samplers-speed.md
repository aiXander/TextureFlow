# 02 — Samplers, schedulers, few-step distillation, guidance tricks, inference speedups (SD1.5 / AnimateDiff)

Research pass, 2026-10-21. Agents-facing, self-contained. Scope: everything that changes **how many UNet
calls a render makes, what each call costs, or how the sampler walks the noise schedule**, for today's
stack (SD1.5 checkpoint + `AnimateLCM_sd15_t2v_lora` + AnimateLCM motion module, sampler `lcm`,
scheduler `sgm_uniform`, ADE beta schedule `lcm avg(sqrt_linear,linear)`, cfg 1.5, 8 steps; latent-upscale
2nd pass 4 steps @ denoise 0.38).

## 0. Where the time is, and what's already been measured (read first)

- HD bench (`bench_hd_15s`, RTX PRO 6000): first pass **39 s**, upscale pass **63 s**, ESRGAN 36 s, RIFE ≈ 7 s,
  encode 8 s ([docs/reference/benchmarks.md](../reference/benchmarks.md), GPU sweep). The two diffusion passes are ≈ half the render.
- **Each sampling step = 2 × (UNet + ControlNet + 6 IP-Adapter attention slots)** because cfg 1.5 runs a cond
  *and* an uncond pass. ComfyUI already batches cond+uncond into one forward (`comfy.samplers.calc_cond_batch`),
  so "fusing" them buys nothing; skipping the uncond is what saves time.
- **Already measured, no win — don't re-research:** sageattention (1.0.6 only takes head dims 64/96/128; SD1.5
  has 40/80/160 → falls back), SDPA vs xformers (≈ 2 %, breaks pixel identity), `--fast fp16_accumulation`
  (0 %, drift), `--fast autotune` (+4 s per shape per cold container) — all in benchmarks.md "attention backend".
  Conclusion there: **kernel tricks are not where SD1.5 time goes at these sizes; step count and CFG are.**
  Everything below is ranked with that in mind.
- Facts verified in this repo's vendored code (`vendor/ComfyUI`, ComfyUI 0.16.4):
  - `comfy/samplers.py:370` and ADE `animatediff/sampling.py:621-628` **skip the uncond pass entirely when the
    current cfg is exactly 1.0** — including per-keyframe cfg from ADE's Custom CFG nodes.
  - ADE ships `ADE_CustomCFGKeyframe` / `ADE_CustomCFGKeyframeInterpolation` (cfg schedules by `start_percent`);
    the pipeline today uses `ADE_CustomCFGSimple(cfg=1.5)` (`tflab/pipeline.py` step 9).
  - Built-in nodes already in the tree: `FreeU`, `FreeU_V2`, `NAGuidance`, `APG`, `CFGZeroStar`, `CFGNorm`,
    `PerturbedAttentionGuidance`, `SelfAttentionGuidance`, `TCFG`, `Mahiro`, `FreSca`, `AlignYourStepsScheduler`
    (has an `SD1` table), `GITSScheduler`, `OptimalStepsScheduler`, `EasyCache`/`LazyCache`, `TomePatchModel`,
    `TorchCompileModel`, `SamplerLCMUpscale`; samplers incl. `res_multistep`, `gradient_estimation`, `*_cfg_pp`,
    `er_sde`, `sa_solver`. **No TCD sampler** in core.

## 1. Ranked shortlist

| # | Name | What it is | Why it might help TextureFlow | SD1.5? | Speed/quality claim (source) | Maturity | License | Risk to look | Effort | Links |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **CFG schedule: cfg 1.5 early → 1.0 late; cfg 1.0 in the upscale pass** | Keyframed cfg so the uncond pass is skipped on late / low-noise steps | Zero new weights, already in vendored ADE; attacks the 2× directly | yes | AnimateLCM author: "CFG=1 can reduce the sampling cost by half" ([AnimateLCM README](https://github.com/G-U-N/AnimateLCM)); guidance is "largely unnecessary near the end" ([Kynkäänniemi+ NeurIPS'24, arXiv 2404.07724](https://arxiv.org/abs/2404.07724)). Estimate here: first pass −31 % (cfg on 3/8 steps), upscale pass ≈ −40 % → ≈ −38 s on the ≈ 165 s HD render | ADE nodes in tree (ADE repo active, pushed 2026-07) | Apache-2.0 (ADE) | **low–medium** (late steps set fine detail; the negative embedding + IP-Adapter amplification weaken there) | **S** | [ADE](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) |
| 2 | **TCD sampler (γ / eta) on the existing AnimateLCM LoRA** | Trajectory Consistency Distillation's "strategic stochastic sampling": step part-way deterministically, re-noise only a γ fraction. γ=1 ≡ today's `lcm` sampler | Sharper/more detailed at the same or fewer steps (8 → 6?), less fresh noise per step (→ maybe less shimmer); γ=1 gives a free parity check | yes (sampler is model-agnostic; an SD1.5 TCD LoRA also exists) | "TCD significantly surpasses … LCM in image quality"; LCM degrades at high NFE ([arXiv 2402.19159](https://arxiv.org/abs/2402.19159)); one user on AnimateLCM-SVD: TCD "much cleaner and more consistent, fewer motion artifacts", same speed ([HF discussion](https://huggingface.co/spaces/wangfuyun/AnimateLCM-SVD/discussions/3)) | Paper Feb 2024; [ComfyUI-TCD](https://github.com/JettHu/ComfyUI-TCD) 140★ (pushed 2026-01); diffusers `TCDScheduler`; [TCD-SD15-LoRA](https://huggingface.co/h1t/TCD-SD15-LoRA) | sampler: Apache-2.0 node / ~20 lines native; LoRA MIT | **medium** (γ is literally a "how LCM-mushy" knob — γ near 1 keeps today's look) | **S** | see left |
| 3 | **AnimateDiff-Lightning (4-step, cfg 1)** | ByteDance's adversarially distilled SD1.5 motion module (from AnimateDiff v2), 1/2/4/8-step checkpoints, no CFG needed, used *without* an LCM LoRA | 4 steps × no uncond ≈ **¼ of today's first-pass UNet calls**; cross-model distilled so stays closer to the base checkpoint's style | yes | Beats AnimateLCM at 1/2/4 steps on FVD; AnimateLCM "over-exposes and drifts from the base style even at 8 steps"; 4 steps = best trade-off ([arXiv 2403.12706](https://arxiv.org/html/2403.12706v1)). "> 10× faster than AnimateDiff" (card). Estimate: first pass 39 → ≈ 10 s, upscale pass 63 → ≈ 25 s | Mar 2024, 30k dl/mo, ComfyUI + diffusers files, ADE-loadable | CreativeML OpenRAIL-M (commercial OK with use restrictions) | **high** — replaces the motion prior *and* drops the AnimateLCM LoRA, which is part of today's dreamy/over-exposed look (that "drift" may *be* the look) | **M** | [HF](https://huggingface.co/ByteDance/AnimateDiff-Lightning) |
| 4 | **torch.compile on the UNet (+ CUDA graphs), cache persisted** | Inductor fuses GroupNorm/SiLU/elementwise, CUDA graphs kill launch overhead. ADE context windows give **one fixed shape per pass** (16 frames × 2 batch) — the ideal case for graphs | Only kernel lever left that wasn't measured; orthogonal to all others | yes | SD1.5 batch-1 512²: eager 1897 ms → torch.compile 1510 ms → stable-fast/TensorRT ≈ 995 ms ([stable-fast README](https://github.com/chengzeyi/stable-fast)); SDXL A100: −23 % with compile+SDPA ([PyTorch blog](https://pytorch.org/blog/accelerating-generative-ai-3)). Expect less at our large batch: **≈ 1.1–1.3×** (my estimate) | `TorchCompileModel` node in tree; torch 2.10 | BSD (PyTorch) | **low** (tiny numeric drift; first pass won't be pixel-identical) | **M** (cold-compile cost per container → persist the inductor cache, see §2.4) | [PyTorch compile caching](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html) |
| 5 | **Guidance distillation into a LoRA (teacher = today's cfg-1.5 pipeline)** | Train a small LoRA so the cfg-1.0 student matches the teacher's CFG'd output (incl. negative embedding and IP-Adapter amplification) | Removes the uncond pass on *every* step while targeting today's exact look (the teacher defines it) — the look-safe version of #1/#3 | yes | Guided-diffusion distillation matches CFG quality at 1× cost ([Meng+ CVPR'23, arXiv 2210.03142](https://arxiv.org/abs/2210.03142)); AnimateLCM itself offers a teacher-free adaptation script ([repo](https://github.com/G-U-N/AnimateLCM)) | research; fits roadmap track 3 | own weights | **low by construction** (measured against the teacher) | **L** (training run → ask Xander, > $5) | see left |
| 6 | **FreeU / FreeU_V2** | Re-weights UNet skip vs backbone features; zero extra compute | Cheapest *quality/character* knob there is; built in; can push the painterly/saturated look either way | yes (SD1.5 values b1 1.5 b2 1.6 s1 0.9 s2 0.2; node defaults 1.3/1.4/0.9/0.2) | "no increase in memory or sampling time" ([FreeU repo](https://github.com/ChenyangSi/FreeU), CVPR'24 oral, [arXiv 2309.11497](https://arxiv.org/abs/2309.11497)) | core node | GPL-3.0 (ComfyUI core; method is a few lines, trivially re-implemented natively) | **medium** — it is a look change by design; often more contrast/saturation | **S** | see left |
| 7 | **Swap the spatial distillation LoRA: Hyper-SD15 (4/8-step, TCD scheduler) or PCM-SD15 smallcfg** | Newer few-step SD1.5 LoRAs, in place of `AnimateLCM_sd15_t2v_lora` | Possibly crisper frames at 4–6 steps | yes | Hyper-SD: SOTA 1–8 step ([arXiv 2404.13686](https://arxiv.org/abs/2404.13686)); PCM beats LCM over 1–16 steps ([arXiv 2405.18407](https://arxiv.org/abs/2405.18407), NeurIPS'24) | Hyper-SD Apr 2024 (71k dl); PCM SD15 files in [`PCM_Weights/sd15/`](https://huggingface.co/wangfuyun/PCM_Weights) | Hyper-SD SD1.5 files: **no explicit license** (repo LICENSE.md is the FLUX.1-dev NC text for Flux files) — flag; PCM Apache-2.0 | **high**: AnimateLCM's motion module was distilled *on top of* its own LCM LoRA (decoupled distillation), so a different spatial LoRA is off-distribution for the motion module | **S** to try | [Hyper-SD](https://huggingface.co/ByteDance/Hyper-SD), [PCM](https://github.com/G-U-N/Phased-Consistency-Model) |
| 8 | **`SamplerLCMUpscale` (latent upscale inside the LCM loop)** | Core sampler: LCM steps that bislerp-upscale the latent between steps | Could replace decode→resize→encode→4-step second pass with the last 2–3 first-pass steps at 1280 | yes | none published; my estimate ≈ −30–40 % of the two passes combined | core node | GPL-3.0 (ComfyUI) | **high** (second-pass "refine at 0.38" character goes away; masks/hints must follow the resize) | **M** | `comfy_extras/nodes_advanced_samplers.py` |
| 9 | **NAG (Normalized Attention Guidance)** | Negative guidance applied in attention space, works at cfg 1 | Companion to #1/#3: keeps the negative's "no people/no text" push when the uncond pass is gone | "SD" listed; SD1.5 settings unpublished | "restores effective negative guidance where CFG collapses", "minimal overhead" ([arXiv 2505.21179](https://arxiv.org/abs/2505.21179)) | [ComfyUI-NAG](https://github.com/ChenDarYen/ComfyUI-NAG) 319★ (2025-11); core `NAGuidance` | MIT | low–medium | **S–M** | see left — **caveat:** the *core* `NAGuidance` only acts when cond and uncond are both in the batch (no cfg-1 saving); the ChenDarYen node pack has its own guider |

## 2. Top candidates in detail

### 2.1 CFG schedule (rank 1) — the cheapest real speedup

**What.** Keep cfg 1.5 where guidance shapes composition (high noise), drop to exactly 1.0 for the low-noise
steps and for the whole upscale pass (denoise 0.38 is all low-noise). At cfg 1.0 ComfyUI/ADE skip the uncond
forward (verified in vendored code, see §0).

**Evidence.** AnimateLCM's author documents the 2× cost of cfg > 1 and himself prefers 1.5 "with negative
prompts" ([README](https://github.com/G-U-N/AnimateLCM)) — so the negative is what 1.5 buys. Interval-guidance
work finds guidance is harmful at the highest noise and largely unnecessary at the lowest
([arXiv 2404.07724](https://arxiv.org/abs/2404.07724)), so cfg-1.0 on the last steps is the principled cut.

**Arithmetic (per step: 2 units with CFG, 1 without).** First pass 8 steps: 16 → 11 units if cfg 1.5 only on
the first 3 steps (−31 %; 39 → ≈ 27 s). Upscale pass at cfg 1.0: UNet part ≈ halves (63 → ≈ 37 s, assuming
≈ 12 s of that stage is VAE encode/decode — not measured separately). ≈ −38 s on the ≈ 165 s HD render (209 s before the RIFE bump), ≈ 23 %.

**Where it slots.** `tflab/pipeline.py` step 9: replace `ADE_CustomCFGSimple(cfg=CFG)` with an
`ADE_CustomCFGKeyframe` chain (1.5 @ 0.0, 1.0 @ ~0.4). The upscale pass (step 12) reuses the same patched
`model`, so it needs its own sample settings with cfg 1.0 (clone the model with a second
`ADE_UseEvolvedSampling`, or set `cfg=1.0` there and a cfg-1 keyframe). Expose as a spec arg only after the A/B.

**A/B.** `lab.py::ab --label cfg-sched` on the quick suite (this changes sampling → rule 9 says quick suite,
not `--only q1`). Variants: (a) upscale pass cfg 1.0 only; (b) + first pass 1.5→1.0 at 40 %; (c) cfg 1.0
throughout (the lower bound on speed, and the "is the negative even visible?" test). Watch for: people/text
creeping in (negative weaker), style regions weaker (IP-Adapter's effect is amplified by CFG; compensate with
IP-Adapter weight if needed).

**Caveats.** cfg must be *exactly* 1.0 for the skip (`math.isclose`); 1.05 still costs 2×. The `*_cfg_pp`
samplers set `disable_cfg1_optimization` and would undo the saving.

### 2.2 TCD sampler on AnimateLCM (rank 2)

**What.** TCD's sampler generalises LCM's: at each step predict x0, move *deterministically* to an intermediate
time s = (1−γ)·t_next, then add only the noise needed to reach t_next. γ = 1 (s = 0) is exactly the `lcm`
sampler (`comfy/k_diffusion/sampling.py::sample_lcm`); γ = 0 is DDIM-like. The paper recommends γ ≈ 0.3 and
higher γ with more steps ([TCD-SD15-LoRA card](https://huggingface.co/h1t/TCD-SD15-LoRA), [arXiv 2402.19159](https://arxiv.org/abs/2402.19159)).
Hyper-SD's unified LoRA also uses TCD with "lower eta → more detail" ([Hyper-SD card](https://huggingface.co/ByteDance/Hyper-SD)).

**Why here.** The LCM sampler re-injects fresh i.i.d. noise at every step; for video that is a source of
per-frame texture that context windows must re-agree on. Less re-noising may mean steadier texture and more
detail, or allow 6 steps instead of 8 (−25 % per pass). Unknown: whether the AnimateLCM LoRA (trained for LCM
multistep) likes γ < 1 — the only AnimateLCM-family evidence is one user report on AnimateLCM-SVD
([HF discussion](https://huggingface.co/spaces/wangfuyun/AnimateLCM-SVD/discussions/3)).

**Where it slots.** Step 11/12 `sampler_name="lcm"` → a custom sampler. Native: ~20 lines in sigma space
(`denoised = model(x, σ_i)`; `ε̂ = (x − denoised)/σ_i`; `σ_s = σ(timestep((1−γ)·t(σ_{i+1})))`;
`x = denoised + σ_s·ε̂ + sqrt(σ_{i+1}² − σ_s²)·z`). ComfyUI: register it as a KSAMPLER, or vendor
[ComfyUI-TCD](https://github.com/JettHu/ComfyUI-TCD) (Apache-2.0; its node wraps model sampling, keeps only
`simple`/`sgm_uniform`, default eta 0.3).

**A/B.** First γ = 1.0 → must be pixel-identical to today (proves the implementation). Then γ ∈ {0.7, 0.5, 0.3}
× steps ∈ {8, 6} on the quick suite. Judge the sheet for detail and shimmer; RIFE noise rule applies (judge
`first_pass_video`).

### 2.3 AnimateDiff-Lightning (rank 3) — the big speed swing

**What.** SD1.5 motion module distilled from AnimateDiff v2 with progressive adversarial distillation,
cross-model (several realistic + anime bases at once). Files: `animatediff_lightning_{1,2,4,8}step_comfyui.safetensors`.
Recommended: Euler, `timestep_spacing="trailing"`, `beta_schedule="linear"`, cfg 1.0; "3 inference steps on the
2-step model produces great results" ([card](https://huggingface.co/ByteDance/AnimateDiff-Lightning)).
CFG was used only in the first distillation stage, so the model is guidance-free by training.

**Evidence.** Paper: lower FVD than AnimateLCM at every model/step setting; AnimateLCM "fails to generate sharp
details" at 1–2 steps and "sometimes over-exposes and drifts from the base model's style, even at 8 steps"; the
2-step model has more brightness flicker; quality drops away from square aspect ratios
([arXiv 2403.12706](https://arxiv.org/html/2403.12706v1)). Works with ControlNet (their v2v OpenPose workflow).

**Where it slots.** Step 9 `MOTION_MODEL` → Lightning 4-step; remove the AnimateLCM LoRA load; sampler `euler`,
scheduler `sgm_uniform` (≈ trailing) and ADE beta schedule `sqrt_linear (AnimateDiff)`/`linear` (to be tested);
cfg 1.0 (uncond skipped); steps 4; upscale pass 2–3 steps.

**A/B.** One render first (`--only q1`) to catch a broken config, then the quick suite. Put the sheet in front
of Xander — the risk is purely aesthetic: AnimateLCM's "over-exposure / style drift" that the paper calls a
flaw may be part of the look he likes. Also check loop seams (context windows with a v2-derived module behave
like AnimateLCM's, but verify) and the 768×448 non-square aspect (paper notes degradation off-square).

**Caveats.** OpenRAIL-M use restrictions (no harmful use; fine for VJ work). Negative embedding has no effect
at cfg 1 → pair with NAG (rank 9) if people/text creep in.

### 2.4 torch.compile + CUDA graphs (rank 4)

**What / why.** Benchmarks.md shows attention and matmul precision are not the bottleneck; what's left in an
SD1.5 UNet at batch 32 is conv + GroupNorm + elementwise memory traffic and kernel-launch overhead, which is
exactly what Inductor fusion + CUDA graphs target. stable-fast/TensorRT reached ≈ 1.9× over eager on SD1.5 at
batch 1 ([stable-fast](https://github.com/chengzeyi/stable-fast)), torch.compile alone 1.26×; at large batch the
launch-overhead share shrinks, so expect 1.1–1.3× (unmeasured — that's the experiment).

**Where.** Wrap the ComfyUI `diffusion_model` (core `TorchCompileModel`, `comfy_extras/nodes_torch_compile.py`)
or, after the native port, `torch.compile(unet, mode="max-autotune-no-cudagraphs")` first, then
`"reduce-overhead"`. ADE injects motion modules and IP-Adapter/ControlNet patch the UNet through
`transformer_options` — expect graph breaks; count them with `TORCH_LOGS=graph_breaks` before judging speed.

**Cold start.** Compile costs tens of seconds per new shape per container (RIFE compile measured 34 s cold in
benchmarks.md). Persist with `TORCHINDUCTOR_FX_GRAPH_CACHE` / `TORCHINDUCTOR_CACHE_DIR` on a lab volume or
`torch.compiler.save_cache_artifacts()` / `load_cache_artifacts()` ([PyTorch caching tutorial](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html));
check whether deploy.py's GPU memory snapshot captures compiled graphs. Shapes: 768×448 first pass and
1280×~746 upscale pass are two shapes; other resolutions recompile (use `dynamic=False` + a small shape set).

**A/B.** `lab.py::bench` warm runs (compile cost excluded and reported separately), `stage_s` sample /
upscale_pass; first-pass SSIM should be ≥ 0.99 (drift, not a look change).

### 2.5 Guidance distillation (rank 5)

The look-safe way to get #1's full 2×: freeze the stack, add a small LoRA on the UNet (optionally the motion
module), train the cfg-1.0 student to match the teacher's cfg-1.5 x0 prediction per step (same conds, same
negative embedding, same IP-Adapter/ControlNet inputs, sampled from real TextureFlow arg distributions).
That's the simplest member of the roadmap's "today's pipeline as teacher" track
([Meng+ arXiv 2210.03142](https://arxiv.org/abs/2210.03142); DMD2's recipe, [arXiv 2405.14867](https://arxiv.org/abs/2405.14867),
is the heavier option if fewer steps are also wanted). Cost: a training run → ask Xander (> $5). Do #1 first:
if cfg 1.0 everywhere already looks fine, this isn't needed.

### 2.6 FreeU_V2 (rank 6)

Not a speedup — a free character knob. `FreeU_V2` is core; apply after the LoRA, before ADE. Sweep b1 ∈ {1.1,
1.3}, b2 ∈ {1.2, 1.4}, s1 0.9, s2 0.2 on q1; video community values are milder than the image ones (diffusers
uses b1 1.2 / b2 1.4 for Zeroscope video; [diffusers image-quality doc](https://huggingface.co/docs/diffusers/using-diffusers/image_quality) — not fetched, unverified).
Known clash: Comfy-WaveSpeed's FBCache is incompatible with the FreeU Advanced pack (irrelevant unless both used).

## 3. Sampler / scheduler notes (for a cheap sweep, not top picks)

- **Distilled models want the timesteps they were distilled on.** LCM/AnimateLCM were trained on skipping-step
  DDIM targets; ADE's `lcm avg(sqrt_linear,linear)` beta table + `sgm_uniform` reproduce that. Schedulers tuned
  for multi-step solvers on the *base* model — **Align Your Steps** (SD1 table built in; [arXiv 2404.14507](https://arxiv.org/abs/2404.14507)),
  **GITS**, **OptimalSteps**, **beta**, **karras/exponential** — are unlikely to help a consistency sampler and
  may blur it. Worth at most one `ab` sweep of `{sgm_uniform, simple, beta, AYS-SD1}` × `lcm`.
- `euler_ancestral` / `res_multistep` / `gradient_estimation` / `er_sde` with an LCM-distilled LoRA at 4–8 steps
  typically give softer, under-denoised output (they assume an ε-model ODE, not a consistency map). Low
  expected value; include `euler_ancestral` in the same sweep since it's free.
- `SamplerLCMAlternative` / `SamplerLCMCycle` / `SamplerLCMDualNoise`
  ([jojkaart](https://github.com/jojkaart/ComfyUI-sampler-lcm-alternative), 145★, GPL-3.0, 2025-07): LCM variants
  with euler sub-steps / partial noise; the author reports good SD1.5 + LCM-LoRA results at cfg 1. Image-only
  testing; same idea space as TCD (rank 2) which is better grounded — try TCD first.
- **LCM-LoRA vs AnimateLCM LoRA:** today's pipeline uses AnimateLCM's *own* spatial LoRA, the one its motion
  module was distilled against. Don't stack the generic `lcm-lora-sdv1-5` on top (double distillation →
  over-saturation); swapping it in instead is the same risk class as rank 7.

## 4. Checked and rejected (don't re-research)

| Item | Why rejected |
|---|---|
| **DMD2 for SD1.5** ([repo](https://github.com/tianweiy/DMD2)) | Only full-UNet checkpoints on *base* SD1.5 (FID 8.35), authors say SD1.5 "image quality is low" at their guidance 1.75; **CC BY-NC-SA 4.0**; not a LoRA, so drops juggernaut/darkSushi/protogen. Recipe still relevant to roadmap track 3. |
| SDXL-Lightning, DMD2-SDXL, Hyper-SDXL, TCD-SDXL | SDXL — whole-model swap, out of scope for drop-ins. |
| **Hyper-SD15 CFG-preserved LoRAs** (8/12-step) | Need cfg 5–8 → still 2× per step and more steps than today; no speed win. |
| **PCM video / AnimateDiff variant** | Project page shows 2-step T2V vs AnimateLCM, but **no released video weights found** (only `PCM_Weights/{sd15,sdxl,sd3}` image LoRAs). Recheck only if weights appear. |
| PeRFlow ([repo](https://github.com/magic-research/piecewise-rectified-flow)) | Archived 2026-01-21; delta weights; SD1.5 example uses cfg 7.5; no AnimateDiff. |
| Flash Diffusion SD1.5 ([jasperai/flash-sd](https://huggingface.co/jasperai/flash-sd)) | CC-BY-NC-4.0. |
| InstaFlow, SD-Turbo, LCM-SDXL | Old (2023) / SD2.1 / SDXL; superseded by TCD/Hyper/Lightning. |
| **APG** ([2410.02416](https://arxiv.org/abs/2410.02416)), **Rescale CFG**, **CFG-Zero\*** ([2503.18886](https://arxiv.org/abs/2503.18886)), **CFGNorm**, **TCFG**, **Mahiro**, **FreSca** | Fix artefacts of *high* cfg or of flow-matching/v-pred models; at cfg 1.5 the guidance delta is small, so they barely act. All built in — a 1-render curiosity at most. |
| **CFG++ samplers** (`*_cfg_pp`, [2406.08070](https://arxiv.org/abs/2406.08070)) | No LCM/consistency variant; they force the uncond pass even at cfg 1 (`disable_cfg1_optimization`) → no speed, and the Euler-family base doesn't suit the LCM LoRA. |
| **PAG** ([2403.17377](https://arxiv.org/abs/2403.17377)), **SEG** ([2408.00760](https://arxiv.org/abs/2408.00760)), **SAG** | Add a *third* UNet pass per step (≈ +50 % time) and push toward cleaner structure — opposite of both goals. Park as pure-quality knobs if ever needed ([sd-perturbed-attention](https://github.com/pamparamm/sd-perturbed-attention) is the maintained pack, 2026-03). |
| **DeepCache** ([2312.00858](https://arxiv.org/abs/2312.00858)) | 2.3× claim is at 50 PLMS steps; at 4–8 consistency steps, reusing deep features across steps means skipping a large share of a few big denoising jumps → visible quality loss; repo dormant since 2024-06; no AnimateDiff support/testing. |
| **TeaCache / First-Block-Cache (Comfy-WaveSpeed)** | Built for DiTs (FLUX, HunyuanVideo, LTXV, SDXL listed; **SD1.5 not listed**); thresholds tuned for 25–30 steps. Core `EasyCache`/`LazyCache` hook any model, but (a) 8 steps leave ≈ 1–2 skippable steps, (b) the cache is keyed per cond, not per ADE context window, so windows would share stale residuals — would need a per-window rewrite. |
| **T-GATE** ([2404.02747](https://arxiv.org/abs/2404.02747)) | Caches cross-attention after a gate step; its own LCM number is 3.81 → 3.53 s (−7 %); and cross-attention here *is* the IP-Adapter style injection — freezing it is a look risk for 7 %. |
| **ToMe (tomesd)**, **ToDo** ([2402.13573](https://arxiv.org/abs/2402.13573)), **HiDiffusion MSW-MSA** ([2311.17528](https://arxiv.org/abs/2311.17528)) | Speed up self-attention at high res; attention isn't the bottleneck at 768×448 (benchmarks.md). Only conceivable for the 1280 upscale pass; ToMe (2023, dormant) visibly blurs. Revisit only if profiling shows attention dominating the upscale pass. |
| stable-fast | Development paused (author's README); tested on torch ≤ 2.1; we run 2.10. torch.compile is the successor path. |
| OneDiff | OneFlow backend, no ADE/AnimateDiff path; torch.compile covers it without a second compiler. |
| **ComfyUI_TensorRT** / TensorRT engines | Last push 2024-10; static UNet engines can't take ADE's motion-module injection, 6 masked IP-Adapter patches and ControlNet residuals without a custom export. A TensorRT export of the *native* port (UNet+motion+IPA as one graph) is a later L-effort option once the port lands. |
| **Nunchaku / SVDQuant** | Supports FLUX, SANA, Qwen-Image, Z-Image only ([repo](https://github.com/nunchaku-ai/nunchaku)); no SD1.5/SDXL UNet. |
| FP8 weights / `--fast fp8_matrix_mult` / torchao float8 | fp16 accumulation already showed SD1.5 matmuls aren't the bottleneck; FP8 adds quantisation drift for little gain at 860 M params. |
| SageAttention 2/3 | Measured: head dims 40/80/160 unsupported (benchmarks.md). |
| **TAESD / TAESDV** ([taesdv](https://github.com/madebyollin/taesdv)) | TAESDV (SD1/2 video decoder, 37★, last commit 2024-10) "tends to fudge fine details"; VAE decode is < 1 s per quick render. Only use: previews/progress frames. Not before the upscale pass either — its artefacts would be re-encoded and refined into the final. |
| OpenAI Consistency Decoder | A diffusion decoder: slower than the VAE and changes texture (sharper); not a speed tool. |
| VAE tiling | Memory tool; slower, not faster (96 GB GPU doesn't need it). |
| Batch cond/uncond fusing | Already done by ComfyUI `calc_cond_batch`. |

## 5. Suggested order of work

1. **CFG schedule** (rank 1): quick-suite `ab`, three variants; ≈ $0.5. If cfg 1.0 in the upscale pass is
   invisible, ship that alone first (biggest stage, lowest risk).
2. **TCD sampler** (rank 2): γ=1 parity on q1, then γ/steps sweep on the quick suite; ≈ $1.
3. **AnimateDiff-Lightning** (rank 3): one config render, then quick suite; sheet to Xander for a taste call.
4. **torch.compile** (rank 4) once the native port has a single UNet call site (fewer graph breaks).
5. FreeU_V2 and the scheduler sweep (§3) can ride along as extra `ab` labels.
6. Guidance distillation only if 1–3 can't hold the look at cfg 1.

Other speed levers outside this topic, already in `docs/TODO/research-roadmap.md`: context-window overlap 5 →
3–4, skipping empty IP-Adapter slots, ControlNet `end_percent` < 1.

## Link verification

Fetched / resolved (2026-10-21): AnimateLCM repo, ADE repo (API), AnimateDiff-Lightning card + arXiv HTML,
Hyper-SD card + file list, PCM repo + `PCM_Weights` file list, TCD-SD15-LoRA card, ComfyUI-TCD, DMD2 repo +
SD1.5 README, FreeU repo, DeepCache repo, ComfyUI-NAG README, NAG arXiv, interval-guidance arXiv, stable-fast
README, Comfy-WaveSpeed README, Nunchaku README, TAESD/TAESDV READMEs, PeRFlow repo, PyTorch caching tutorial
(HTTP 200), and every arXiv abs link above (HTTP 200). Not fetched (from search snippets only): the AnimateLCM-SVD
HF discussion, the diffusers image-quality doc (FreeU video values), PyTorch "accelerating generative AI 3" blog.
`wangfuyun/PCM_SD15_LoRAs` (linked from the PCM README) returns 401 — the SD1.5 files live in `PCM_Weights/sd15/`.

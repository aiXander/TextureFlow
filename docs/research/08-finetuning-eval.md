# 08 — Finetuning / distillation methods, tooling and eval metrics for the joint-finetuning idea

Research date 2026-10-21. Scope: the methods, code and metrics that turn `docs/TODO/research-roadmap.md`
§3 into something concrete. That section proposes distilling today's whole TextureFlow pipeline (the
teacher) into a few-step, CFG-free student with LoRAs on the UNet and the motion module, trained on curated
*conditioning inputs*, with preference finetuning on Xander's 0–9 ratings later. It also covers the E0 eval
harness that has to exist first. This file proposes methods, not drop-in components. Nothing here was run.

## 0. Findings that change the plan

1. **The look lives in the *output* of the AnimateLCM sampler, so the student should match the teacher's
   outputs, not its score.** Score-based methods (consistency distillation as AnimateLCM did it, DMD/DMD2,
   rCM) need a teacher that is a real diffusion model, one that predicts noise at any timestep. TextureFlow's
   "teacher" is already a consistency model (AnimateLCM LoRA + motion module, `lcm` sampler, cfg 1.5).
   Its score at an arbitrary t is not meaningful. The only true diffusion teacher in the family is
   base SD1.5 + AnimateDiff v2/v3 at 25+ steps with high CFG, which has a *different* (sharper, less dreamy)
   look. So the look-preserving first step is **output distillation**: regression, then adversarial, on
   (noise, conditioning) → teacher-render pairs. That is AnimateDiff-Lightning's recipe, applied with today's
   8-step LCM pipeline as the teacher. Score-based objectives come later, as optional extras (§2.3).
2. **No mainstream trainer supports AnimateDiff motion modules in 2026.** kohya sd-scripts, OneTrainer,
   ai-toolkit and SimpleTuner all train SD1.5 *image* LoRAs. musubi-tuner has no SD1.5 at all. None of them
   train AnimateDiff. The only AnimateDiff training code is small research or community repos (MCM,
   MotionDirector, kijai's ADMotionDirector, AD-Evo-Tuner). **Plan on a custom loop**: diffusers
   `UNetMotionModel` + peft + accelerate, inside the native port (comfyui-exit phase 4, "the trainable
   graph"). Use MCM's AnimateDiff distillation script as the reference implementation to read and borrow from.
3. **The preference dataset does not exist yet.** WZRD's `library.db` (read 2026-10-21) has **9
   `texture_flow` renders, 0 of them rated**. The only rated items are 20 *style input images*, scored
   1/3/5/7/9. Every preference method below therefore starts with a rating campaign. Plan on ≈ 200–400
   rated small renders plus pairwise votes before any reward model is trustworthy (§3.1).
4. **Data cost is small; training cost is moderate and above the $5 ask-first line** (see §4).
   A LoRA-level, narrow-domain distillation is ≈ $50–150 of RTX PRO 6000 time. The published general-domain
   runs cost 64 A100-h (AnimateLCM) to ≈ 1,600 A100-h (DMD2 SD1.5). Every training run needs Xander's go-ahead.

## 1. Ranked shortlist

| # | Name | What it is (1 line) | Why it might help TextureFlow | SD1.5? | Speed/quality claim (source) | Maturity | License | Risk to the look | Effort | Links |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Progressive adversarial output distillation** (AnimateDiff-Lightning recipe, teacher = today's 8-step LCM pipeline) | MSE stage, then adversarial stages, 8→4→2 steps, motion module (+ UNet LoRA) trained on teacher samples | Removes CFG (2× UNet calls) and 2–4× steps **with the teacher's renders as ground truth**, so the look is preserved by construction; the conditioning (masked IP-Adapter, ControlNet) is active during training | yes (SD1.5 AnimateDiff) | Lightning: 2/4/8-step quality "great", cfg 1; beats AnimateLCM at 2–4 steps visually ([paper](https://arxiv.org/abs/2403.12706)); MCM's table shows Lightning's FVD *worse* than MCM ([MCM](https://arxiv.org/html/2406.06890)) | paper 2024-03; weights 30k downloads/month ([HF](https://huggingface.co/ByteDance/AnimateDiff-Lightning)); **no training code** | weights OpenRAIL-M; the recipe itself is ours to implement | low (student matches the teacher's outputs) | L | [arXiv 2403.12706](https://arxiv.org/abs/2403.12706) |
| 2 | **MCM — Motion Consistency Model** (code base to fork) | Single-stage video consistency distillation + a frame-level adversarial loss (frozen DINOv2 discriminator) against an *image set of your choice* | The only open, Apache-licensed **AnimateDiff (SD1.5) distillation training code** (accelerate + diffusers + PEFT, LoRA rank 64). Its "frame appearance from a separate image set" idea maps to "frame appearance from teacher frames" | yes (AnimateDiff on SD1.5) | AnimateDiff teacher, WebVid FVD at 1/2/4 steps: MCM 1025/948/827 vs AnimateLCM 1575/1333/998 vs Lightning 1288/1289/1283 ([paper](https://arxiv.org/html/2406.06890)) | CVPR'25-era, 71★, last push 2024-10; needs ≥ 70 GB for 1 AnimateDiff batch | Apache-2.0 | medium (its CD target is the base diffusion teacher, see §0.1); low if run with teacher frames as the image set | M (fork) | [GitHub](https://github.com/yhZhai/mcm) · [arXiv 2406.06890](https://arxiv.org/abs/2406.06890) · [HF](https://huggingface.co/yhzhai/mcm) |
| 3 | **Personal reward model** (frozen CSD + SigLIP2/DINOv2 features + linear/Bradley–Terry head) | A few-thousand-parameter head on frozen embeddings, trained on Xander's 0–9 scores + pairwise votes | E0's preference signal; enables best-of-N reranking with no training, labels for KTO/DPO, and a reward for stage 3. Generic aesthetic models (LAION, HPS) likely penalise the weird look | n/a (eval) | linear probes on frozen VLM/CLIP features suffice for personalised aesthetics ([ACL'26 Findings](https://aclanthology.org/2026.findings-acl.1706/), [LAION-aesthetics](https://laion.ai/blog/laion-aesthetics/)); 4 examples → 76 % win rate with VLM embeddings ([PPD](https://arxiv.org/abs/2501.06655)) | trivial code; **data = 0 rated renders today** | CSD MIT, SigLIP2 Apache-2.0, DINOv2 Apache-2.0 | none (measurement); reward hacking once optimised against | S (+ rating campaign) | [CSD](https://github.com/learn2phoenix/CSD) · [CSD-ViT-L](https://huggingface.co/tomg-group-umd/CSD-ViT-L) · [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch14-384) |
| 4 | **Diffusion-KTO** / **Diffusion-DPO** (with DenseDPO-style pairs) | Preference finetuning from per-sample good/bad labels (KTO) or pairs (DPO), LoRA | Turns 0–9 scores (≥ 7 = win, ≤ 3 = lose) straight into a LoRA on the student; DenseDPO's pair construction avoids the known "raters prefer static clips" bias | yes (both have SD1.5 scripts) | KTO beats DPO on SD1.5 in human evals ([arXiv 2404.04465](https://arxiv.org/abs/2404.04465)); DenseDPO: better motion with ⅓ of the labels vs vanilla DPO ([arXiv 2506.03517](https://arxiv.org/abs/2506.03517)) | DPO: diffusers research script + 715★ Salesforce repo (Apache-2.0); KTO: 67★, **no license file** | DPO Apache-2.0; KTO unlicensed (reimplement) | medium (shifts toward what he rates high, which *is* the goal); over-optimisation | M | [diffusers DPO](https://github.com/huggingface/diffusers/tree/main/examples/research_projects/diffusion_dpo) · [Diffusion-KTO](https://github.com/jacklishufan/diffusion-kto) · [DenseDPO](https://arxiv.org/abs/2506.03517) |
| 5 | **Reward-gradient finetuning of the few-step student** (T2V-Turbo / VADER / DRaFT-K, reward-weighted DMD) | Backprop differentiable rewards (temporal stability, style fidelity, personal reward) through the 1–2-step student | Once the student takes 1–2 steps, full backprop through sampling is cheap (T2V-Turbo's key trick); directly optimises flicker, the loop seam and per-region style fidelity | yes in principle (VADER/T2V-Turbo target VideoCrafter/ModelScope, both are SD-like UNets) | T2V-Turbo 4-step beats Gen-2/Pika on VBench; trained 8×A100, 10k steps, LoRA ([arXiv 2405.18750](https://arxiv.org/abs/2405.18750)) | T2V-Turbo 310★, VADER 318★, **neither has a license file**; no AnimateDiff port | unlicensed: read, reimplement | **high** (reward hacking); needs LoRA-scale / KL / DMD anchor | M | [T2V-Turbo](https://github.com/Ji4chenLi/t2v-turbo) · [VADER](https://github.com/mihirp1998/vader) · [DRaFT](https://arxiv.org/abs/2309.17400) |
| 6 | **DMD2 with shared-backbone LoRAs** (later, optional) | Distribution matching (student, "fake score" and teacher score) + GAN; generator and fake-score as two LoRAs on one frozen backbone | Strongest 1–4-step SD1.5 image results; the shared-backbone trick fits 3 "models" in memory | yes (SD1.5 config: FID 8.35 at 1 step) | 64 GPUs × ≈ 25 h for SD1.5 from scratch ([README](https://github.com/tianweiy/DMD2/blob/main/experiments/sdv1.5/README.md)); shared-backbone generator/fake-score LoRAs reported in [LongCat-Video-Avatar 1.5](https://arxiv.org/abs/2605.26486) (snippet, unverified) | 1.5k★, last push 2025-03 | **code CC BY-NC-SA 4.0** (non-commercial: reimplement, don't fork) | medium–high (needs a true diffusion "real score", §0.1) | L | [arXiv 2405.14867](https://arxiv.org/abs/2405.14867) · [GitHub](https://github.com/tianweiy/DMD2) |

Ranking logic: #1 is the core of roadmap §3 in its lowest-risk form. #2 is the code to start from. #3 is the
prerequisite for anything preference-based, and useful on day one as an eval. #4 and #5 are stage 2/3. #6
is a fallback if the adversarial student plateaus.

## 2. Distillation: the per-candidate details

### 2.1 Progressive adversarial output distillation (pick #1)

**What AnimateDiff-Lightning did** ([paper HTML](https://arxiv.org/html/2403.12706)). It trains only the
motion module (initialised from AnimateDiff v2); the image UNet is frozen. **Cross-model**: six SD1.5
checkpoints (SD1.5, RealisticVision, epiCRealism, ToonYou, IMP, Counterfeit), one per GPU rank, share one
motion module, so the result stays compatible with many styles. **Synthetic data**: ≈ 1.75 M 16-frame
512² clips generated by the teacher itself (DPM++ 32 steps, CFG 7.5), because WebVid's realistic stock
footage is out of distribution for stylised checkpoints. This is exactly the look-preservation argument.
**Schedule**: 128→32 steps with MSE (CFG baked in), then adversarial stages 32→8→4→2. The discriminator is
the SD1.5 UNet encoder + mid-block + AnimateDiff v2 motion module, with a 3D-conv head, conditioned on the
timestep (a "flow-conditional" discriminator). Compute: 64 A100s, batch 256; the paper gives no iteration
count. Training code was never released.

**TextureFlow version.**
- *Teacher*: the lab pipeline's first pass exactly as shipped: AnimateLCM, `lcm`/`sgm_uniform`, 8 steps,
  cfg 1.5, masked 6-slot IP-Adapter, ControlNet/img2img, looped context windows. Dump per render: the
  initial noise, the per-step injected noise (the LCM sampler re-noises each step; fix it or record it),
  the final latent, and the full conditioning (style images + masks + control frames).
- *Student*: the same frozen stack + trainable LoRA on the motion module (rank 32–64) and optionally a
  low-rank UNet LoRA (rank 8–16, attention projections only). IP-Adapter, ControlNet, VAE and CLIP are
  frozen; the conditioning is *on* during training. That is the "conditioning-aware" part, and nothing
  public does it.
- *Stages*: (a) 8 steps cfg 1.5 → 4 steps cfg 1.0, latent MSE or LPIPS on paired outputs (guidance
  distillation comes for free here); (b) 4→2 with the adversarial loss, teacher outputs as "real";
  (c) optionally 2→1. Lightning found MSE alone blurs at ≤ 8 steps; that is why the later stages are adversarial.
- *Discriminator*: cheapest first: frozen DINOv2 ViT-S/14 multi-layer features + small trainable heads per
  frame (MCM's design), plus a temporal head over the frame features. Stronger: Lightning's
  UNet-encoder + motion-module discriminator, initialised from the frozen backbone with a LoRA.
- *Context windows and loops*: train on single 16-frame windows sliced from the teacher's latents. Because
  the teacher's output is a closed loop, windows can wrap around (roll the frame axis), so the seam gets
  trained like any other frame transition. At inference the student runs under the same looped context windows.
- *Cross-checkpoint*: put all three shipped checkpoints (juggernaut_reborn, darkSushiMix, protogenV22Anime)
  into the teacher set, round-robin per batch (Lightning's cross-model trick, without the multi-rank DDP
  hack), so the motion LoRA doesn't bake one checkpoint's look into all of them.

**Expected win**: the first pass goes from 8 steps × 2 (CFG) = 16 UNet evaluations per window to 2–4, a
4–8× cut in sampling (≈ 39 s → ≈ 5–10 s on the 15 s HD case). The latent-upscale pass (4 steps, cfg 1.5) can
take the same student at 1–2 steps, cfg 1 (≈ 63 s → ≈ 15–30 s, ESRGAN unaffected). Quality target: parity
with the teacher, not better.

**A/B in the lab**: the student is a new LoRA file + `steps`/`cfg` args; `lab.py::ab` on the eval set vs
the teacher's stored baselines, judged on E0 metrics (§5) + an `overview.png` sheet for Xander. First-pass
SSIM will *not* be ≈ 1 (different sampler trajectory); judge by the drift metrics and his eye.

**Caveats**: GAN training is fiddly (Lightning/APT use R1-like regularisation, timestep ensembles). It
inherits teacher errors. It needs the trainable native graph first. ControlNet strength and IP-Adapter
weight ranges seen in training bound what the student handles, so sample them over their full arg ranges.

### 2.2 MCM as the code base (pick #2)

[MCM](https://arxiv.org/html/2406.06890) (CVPR 2025): consistency distillation applied to the *motion*
representation only, plus a frame discriminator (frozen DINOv2 ViT-S/14, layers 2/5/8/11, trainable heads)
that pushes per-frame appearance toward an arbitrary image set. The paper used LAION-aesthetic, anime,
realistic and 3D sets. Training: 32 H100s, 30k steps, batch 128, LoRA rank 64, lr 5e-6 (generator) /
5e-5 (discriminator), AnimateDiff CFG range 7–8. Results above: better FVD than both AnimateLCM and
Lightning at 1–4 steps. **Why fork it**: it is the only public, permissively licensed AnimateDiff-on-SD1.5
distillation trainer (`accelerate`, diffusers, PEFT), with the discriminator already written. **Adapt**:
swap its consistency-distillation target for §2.1's paired-output regression, and use the teacher's frames
as the "image set". **Caveat**: README says ≥ 70 GB for one AnimateDiff batch, fine on the 96 GB RTX PRO 6000
(use gradient checkpointing). The repo is small (71★) and its last push was 2024-10, so expect bit-rot
against current diffusers.

### 2.3 Score-based options (consistency distillation, DMD2, rCM, TDM): when and how

- **Consistency distillation with conditioning on** (AnimateLCM's method redone with IP-Adapter masks and
  ControlNet active). The [AnimateLCM paper](https://arxiv.org/html/2402.00769v3) reports 8 A100 × 4 h
  (image LCM LoRA) + 4 h (motion), ≈ 64 A100-h for the general domain. Its training code is only released
  for SVD ([repo](https://github.com/G-U-N/AnimateLCM), MIT); for SD1.5 use diffusers'
  [`train_lcm_distill_lora_sd_wds.py`](https://github.com/huggingface/diffusers/tree/main/examples/consistency_distillation)
  + PCM's SD1.5 scripts ([repo](https://github.com/G-U-N/Phased-Consistency-Model), Apache-2.0, "a single
  GPU can still achieve good results"). **Problem**: the teacher must be base SD1.5 + AnimateDiff v3 at
  high CFG, which is not the AnimateLCM look. Use only if the base-teacher look turns out acceptable.
- **DMD2** ([arXiv 2405.14867](https://arxiv.org/abs/2405.14867)): needs a "real score" = a diffusion model
  of the target distribution. Same problem as above, *unless* the real score is itself a LoRA finetuned with
  the plain diffusion loss on the teacher-render dataset (a "teacher-data diffusion model"). That works
  in principle but doubles the training. Memory trick worth stealing for anything multi-model: generator
  and fake-score as two LoRAs on one frozen backbone. Self-Forcing's data-free DMD on Wan-1.3B is a size
  anchor: 600 iterations, < 2 h on 64 H100 (≈ 128 H100-h) for general text-to-video
  ([README](https://github.com/guandeh17/Self-Forcing), Apache-2.0).
- **rCM** ([arXiv 2510.08431](https://arxiv.org/abs/2510.08431), NVlabs, Apache-2.0): continuous-time CM +
  score regulariser, matches DMD2 with more diversity on Wan/Cosmos. It needs JVPs through attention.
  Overkill for SD1.5; skip unless DMD2 mode-collapses.
- **TDM** ([arXiv 2503.06674](https://arxiv.org/abs/2503.06674)): data-free trajectory distribution matching,
  PixArt-α → 4 steps in 500 iterations / 2 A800-h. A cheap score-based option, but again needs a
  diffusion teacher. No code link found.
- **Reward-tilted DMD** (DMDR, [arXiv 2511.13649](https://arxiv.org/abs/2511.13649), MIT; Re-DMD in
  [Reward Forcing](https://arxiv.org/abs/2512.04678)): weighting the distribution-matching loss by a reward
  makes distillation favour high-reward samples, and DMD in turn regularises the RL. The cleanest published
  framing of "distil and prefer at once"; relevant for stage 3 if DMD is ever used.

### 2.4 One-step adversarial post-training (APT, SF-V)

[APT](https://arxiv.org/abs/2501.08316) (ByteDance Seed, ICML 2025: one-step 720p video, "surpasses the
teacher" in realism) and [SF-V](https://arxiv.org/abs/2406.04324) (Snap, NeurIPS 2024: one-step SVD, beats
8-step AnimateLCM on FVD) both run the adversarial loss against **real** data. For TextureFlow, "real" = teacher
renders, so they collapse into §2.1's final stage. Useful for discriminator design (timestep ensembles,
approximate R1, spatial + temporal heads); no SD1.5 code.

## 3. Preference and reward stage

### 3.1 Personal reward model (pick #3)

- **Features** (all frozen, run on ≈ 8 frames per clip + region crops):
  [CSD-ViT-L](https://huggingface.co/tomg-group-umd/CSD-ViT-L) (style descriptor that separates style
  from content, MIT; README warns uploaded weights differ slightly from the paper's numbers),
  [SigLIP2 so400m](https://huggingface.co/google/siglip2-so400m-patch14-384) (Apache-2.0),
  [DINOv2](https://github.com/facebookresearch/dinov2) (Apache-2.0; DINOv3 has a custom licence, so check before
  use); for motion, [V-JEPA 2](https://github.com/facebookresearch/vjepa2) clip embeddings (MIT) or simply E0's
  flicker/flow statistics as extra scalar features.
- **Head**: ridge regression on the 0–9 score + a Bradley–Terry logistic term on pairwise votes, i.e. a
  "PickScore-style" head without retraining the backbone. Optionally a residual on a generic score (the
  [Ren et al. ICCV'17](https://openaccess.thecvf.com/content_iccv_2017/html/Ren_Personalized_Image_Aesthetics_ICCV_2017_paper.html)
  personalised-offset idea). Evaluate with leave-one-out Spearman and pairwise accuracy; refuse to optimise
  against it below ≈ 70 % held-out pairwise accuracy.
- **Data**: none rated yet (§0.3). Plan: render ≈ 300 small eval-set variants (≈ 10 s each on the lab GPU,
  ≈ 1 GPU-h ≈ $3), let Xander score them in Studio, and add a pairwise A/B page where the scores are close.
  Also re-render the rated style images through TextureFlow: his 1–9 scores on *inputs* are a cheap prior
  for "which styles he likes".
- **Immediate use without any finetuning**: best-of-N reranking (render N seeds, keep the top reward).
  Costs N× render, no training risk.
- **Generic reward models are sanity signals only**: LAION aesthetic, [HPSv3](https://arxiv.org/abs/2508.03789)
  (2025, VLM-based; [HPSv3++](https://arxiv.org/abs/2606.14657) June 2026), PickScore, ImageReward and
  [VideoAlign/VideoReward](https://github.com/KlingAIResearch/VideoAlign) (MIT; VQ/MQ/TA heads) are all
  trained on prompt-following photo/T2V data. Nothing benchmarks them on abstract art, and they will likely
  reward "cleaner", i.e. a regression of the look.

### 3.2 Diffusion-KTO / Diffusion-DPO, DenseDPO pairs (pick #4)

- [Diffusion-KTO](https://github.com/jacklishufan/diffusion-kto) (NeurIPS 2024, `train_kto_sd_v1.5.py`):
  CSV of `file_path, caption, label∈{win, lose}`. That maps directly onto 0–9 scores (≥ 7 win, ≤ 3 lose).
  It needs no pairs, which suits sparse ratings. The repo has **no licence file**: reimplement the loss (a few
  lines) in our trainer.
- [Diffusion-DPO](https://github.com/SalesforceAIResearch/DiffusionDPO) (Apache-2.0) / diffusers
  [`train_diffusion_dpo.py`](https://github.com/huggingface/diffusers/tree/main/examples/research_projects/diffusion_dpo)
  (SD1.5, LoRA rank 8, "only tested on low-data regimes"). The public SD1.5 checkpoint
  [`mhdang/dpo-sd1.5-text2image-v1`](https://huggingface.co/mhdang/dpo-sd1.5-text2image-v1) is a Pick-a-Pic
  generic-taste model, not a fit as-is.
- [DenseDPO](https://arxiv.org/abs/2506.03517) (Snap, NeurIPS 2025): (1) build pairs by partially noising
  *one* video and denoising twice, so both clips share motion and differ in detail; (2) label short
  segments, not whole clips. Point (1) fixes the documented bias that raters of independent clips prefer
  low-motion ones. For a morphing-texture tool that bias would kill the motion, so use this pair
  construction. In TextureFlow it is a `denoise` < 1 re-render of the same render, which the pipeline already supports.
- Video-DPO references: [VideoDPO](https://arxiv.org/abs/2412.14167) (CVPR 2025, VideoCrafter2),
  [InstructVideo](https://arxiv.org/abs/2312.12490) (CVPR 2024: LoRA rank 4 on ModelScope, partial-chain
  "editing" reward tuning, segmental sparse-frame rewards, and a warning that more steps raise the reward but
  lower quality).
- Apply to the **student** (stage 2), as a separate LoRA so it can be scaled 0–1 or switched off.

### 3.3 Reward gradients on the student (pick #5)

- [T2V-Turbo](https://arxiv.org/abs/2405.18750): rewards are applied to the *single-step* consistency
  prediction, so no backprop through the sampling chain. 8 A100, 10k steps, batch 1/GPU, lr 1e-5, LoRA
  only, merged after. Rewards: HPSv2.1 on 6 frames + a video-text model.
  [T2V-Turbo-v2](https://arxiv.org/abs/2410.05677) adds dataset choice and guidance as supervision.
  Code exists for VideoCrafter2 and ModelScope, not AnimateDiff; no licence file.
- [VADER](https://github.com/mihirp1998/vader): reward-gradient LoRA (rank 8–16) for VideoCrafter/ModelScope/
  Open-Sora; single-GPU training fits in ≈ 16 GB for VideoCrafter at fp16. Rewards: HPS, PickScore, aesthetic,
  VideoMAE, V-JEPA, YOLO. No licence file.
- [DRaFT](https://arxiv.org/abs/2309.17400) / [AlignProp](https://github.com/mihirp1998/AlignProp) (MIT) /
  ReFL ([ImageReward](https://arxiv.org/abs/2304.05977)): the SD1.5-era image versions (truncated backprop
  through the last K steps). DRaFT's finding: **scaling the LoRA below 1 curbs reward over-fitting better
  than early stopping or a KL penalty**.
- **TextureFlow rewards** (all differentiable): flicker / warping error after RAFT flow (§5), the loop-seam
  error, per-region CSD similarity to that region's style image, and the personal reward head. Anchor
  against drift with LoRA scale < 1, a teacher-output regression term (the §2.1 loss kept on at low weight),
  or DMD as in DMDR. [GARDO](https://arxiv.org/abs/2512.24138) (Dec 2025) gates the KL penalty to
  high-uncertainty samples, a newer refinement.

### 3.4 Online RL (GRPO family): not now

[DanceGRPO](https://github.com/XueZeyue/DanceGRPO) (Apache-2.0) has a Stable Diffusion v1.4 path (8× H800);
[Flow-GRPO](https://github.com/yifan123/flow_grpo) targets flow-matching models (SD3.5, FLUX). Both need many
rollouts per update against a robust reward. With a personal reward fitted on a few hundred ratings this is a
reward-hacking machine, and the compute is well beyond the budget. Revisit only if the reward model is
large and well validated.

## 4. Compute estimates (single RTX PRO 6000, $3.03/h per `docs/reference/benchmarks.md`)

Anchors from the papers: AnimateLCM ≈ 64 A100-h (general domain); T2V-Turbo 8 A100 × 10k steps;
Self-Forcing ≈ 128 H100-h; MCM 32 H100 × 30k steps × batch 128; Lightning 64 A100 at batch 256; DMD2-SD1.5
64 GPUs × 25 h. Ours is a LoRA on a **narrow domain** (abstract textures, fixed conditioning family),
starting from an already few-step model (AnimateLCM), so it needs 1–3 orders of magnitude fewer
samples. The estimates below assume ≈ 1 s per training step per 16-frame 768×448 sample, with student
fwd+bwd plus teacher/discriminator forward and gradient checkpointing. That is extrapolated from the lab's
≈ 0.15–0.2 s per window forward; **measure it before asking for budget**.

| Stage | Work | GPU-h | ≈ $ |
|---|---|---|---|
| Teacher dataset | 2,000 first-pass-only renders (768×448, 2–3 s, 3 checkpoints, sampled args), ≈ 6–8 s each, latents + noise saved | 4–5 | 12–15 |
| Distil 8→4 (MSE, CFG baked) | ≈ 3k steps × batch 4 | 3–4 | 10–12 |
| Distil 4→2 (+1) adversarial | ≈ 5–10k steps × batch 4, + discriminator | 8–15 | 25–45 |
| Eval-set sweeps (E0) | 20 cases × 2 seeds per checkpoint, several checkpoints | 1–2 | 3–6 |
| Rating set | ≈ 300 small renders for Xander to score | ≈ 1 | ≈ 3 |
| KTO/DPO LoRA | ≈ 1–2k steps on a few hundred rated clips | 1–3 | 3–9 |
| Reward-gradient LoRA (stage 3) | ≈ 1–2k steps, 1–2-step student, backprop through VAE decode of 6–8 frames | 4–10 | 12–30 |
| **Total, stages 1–2** | | **≈ 20–30** | **≈ $60–100** |

Everything above $5 needs Xander's go-ahead (CLAUDE.md blast radius). Start with a 1-hour pilot that measures
s/step, then a 300-step overfit check on one case, before the full stage.

## 5. Eval metrics for E0 (and as training rewards)

| Metric | What it measures | Implementation | Licence | Notes |
|---|---|---|---|---|
| Speed | `render_s`, `info.stage_s` | already emitted | – | |
| Drift vs baseline | how different, not better | SSIM/LPIPS first pass vs stored baseline | – | expected large for a student; use only to catch breakage |
| **Style fidelity per region** | each masked region vs its style image | [CSD-ViT-L](https://github.com/learn2phoenix/CSD) cosine on masked crops; DINOv2/CLIP as secondary; Gram-matrix (VGG) as a cheap texture check | MIT | CSD separates style from content; CLIP/DINO mix in content |
| **Temporal flicker / warping error** | frame-to-frame instability not explained by motion | [RAFT](https://github.com/princeton-vl/RAFT) flow, warp t→t+1, occlusion-masked L1; plus VBench `temporal_flickering` (mean abs diff) | BSD-3 | measure on `first_pass_video` *and* the final (RIFE) video |
| **Loop seam** | the N−1→0 transition vs the median interior transition | same warping error at the seam / interior median | – | TextureFlow-specific; a ratio ≈ 1 = seamless |
| Motion smoothness, dynamic degree | jerkiness, and motion collapse | VBench `motion_smoothness` (frame-interpolation prior), `dynamic_degree` (RAFT magnitude) | [VBench](https://github.com/Vchitect/VBench) Apache-2.0 | dynamic degree guards against students or DPO going static (DenseDPO's warning) |
| Subject/background consistency | drift across the clip | VBench `subject_consistency` (DINO), `background_consistency` (CLIP) | Apache-2.0 | for morphing textures, "too consistent" is also bad: track it, don't maximise it |
| Technical video quality | blur/noise/compression | [DOVER](https://github.com/VQAssessment/DOVER) technical score | **S-Lab License 1.0: non-commercial** | lab-only sanity signal |
| Generic aesthetics | photo-taste prior | LAION aesthetic, HPSv3 | various | sanity only; expect it to dislike the look |
| **Personal reward** | Xander's taste | §3.1 head | – | the metric that decides; held-out accuracy reported with it |

VBench's custom-input mode evaluates arbitrary videos on subject/background consistency, motion
smoothness, dynamic degree, aesthetic and imaging quality ([repo](https://github.com/Vchitect/VBench); the
per-dimension modules are `vbench/*.py`). Prompt-dependent dimensions are irrelevant here.

## 6. Tooling status (2026-10)

| Tool | SD1.5 | AnimateDiff motion module | Distillation / DPO | Verdict |
|---|---|---|---|---|
| diffusers + peft + accelerate | yes | `UNetMotionModel`/`MotionAdapter`, AnimateLCM, IP-Adapter, ControlNet, FreeNoise context windows ([docs](https://huggingface.co/docs/diffusers/en/api/pipelines/animatediff)) | LCM/LCM-LoRA SD1.5 scripts; DPO SD1.5 research script | **the base for the custom loop** |
| [MCM](https://github.com/yhZhai/mcm) | yes | yes (distillation script) | CD + adversarial | **fork for the trainer** |
| [MotionDirector (AnimateDiff)](https://github.com/ExponentialML/AnimateDiff-MotionDirector) | yes | v3 motion LoRA, ≈ 14 GB, 10–15 min, outputs load in AnimateDiff-Evolved | no | reference for motion-LoRA plumbing + ComfyUI format; Apache-2.0; last push 2024-08 |
| [ComfyUI-ADMotionDirector](https://github.com/kijai/ComfyUI-ADMotionDirector) (kijai) | yes | motion LoRA training nodes | no | route 2 (train inside ComfyUI) reference; Apache-2.0; last push 2024-11 |
| ComfyUI core `TrainLoraNode` ([docs](https://docs.comfy.org/built-in-nodes/TrainLoraNode.md)) | image LoRA | no | no | experimental; not for this |
| [AD-Evo-Tuner](https://github.com/B34STW4RS/AD-Evo-Tuner) | yes | full motion-module finetune | no | "HEAVILY WIP"; skip |
| kohya sd-scripts, [OneTrainer](https://github.com/Nerogar/OneTrainer), [ai-toolkit](https://github.com/ostris/ai-toolkit), [SimpleTuner](https://github.com/bghira/SimpleTuner) | yes (image) | **no** | no LCM/DMD/DPO for SD1.5 | useful only for a plain UNet style LoRA |
| [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) | no | no | – | Wan/Hunyuan/FLUX only |
| TRL `DDPOTrainer` / `AlignPropTrainer` | SD1.5 | no | RL / reward-gradient | still documented in TRL 0.2x; image-only; reference code |

## 7. Aesthetic preservation: what the literature offers

- **Train on the teacher's own outputs** (Lightning's synthetic-data argument; §2.1). The single most
  important lever: the target distribution *is* the look.
- **Cross-checkpoint training** (Lightning): share the motion LoRA across all shipped checkpoints so it
  doesn't bake one checkpoint in.
- **Keep the image UNet frozen, or nearly so.** Lightning and AnimateLCM put the speed into the motion module
  + a LoRA. The SD1.5 aesthetic lives in the UNet, so cap any UNet LoRA at low rank (8–16) on attention
  projections. Typical ranks: LCM/MCM 64 for distillation, InstructVideo 4 and VADER 8–16 for reward tuning.
- **LoRA scale < 1 at inference** beat early stopping and KL against reward over-fitting (DRaFT appendix).
  Keep every stage as a *separate* LoRA (distil / prefer / reward) so each can be dialled at render time;
  [DART](https://arxiv.org/abs/2609.20051) (Sept 2026) is a training-free fix if existing LoRAs stop
  working on the distilled schedule.
- **Anchor terms**: keep the teacher regression loss on at low weight during the adversarial and reward
  stages; DMD as a regulariser for reward tuning (DMDR); gated KL (GARDO).
- **Watch motion collapse**: preference and adversarial training both drift toward static clips. Track
  VBench dynamic degree and use DenseDPO-style pairs.
- **Freeze** VAE, CLIP image encoder, IP-Adapter, ControlNets and the text-negative embedding for stage 1.
  Unfreeze the IP-Adapter projection only if style fidelity measurably lags the teacher.

## 8. Checked and rejected (or deferred)

- **AnimateLCM training code**: only released for SVD; SD1.5 motion distillation code not public. Use the
  paper's compute as an anchor only.
- **AnimateDiff-Lightning as a drop-in**: another research agent's topic; its *recipe* is pick #1, but its
  weights were distilled from a CFG-7.5 DPM++ teacher, not our look.
- **T2V-Turbo / T2V-Turbo-v2 as code**: VideoCrafter2/ModelScope only, no AnimateDiff port, no licence
  file. Kept as method (#5).
- **VADER as code**: same (no AnimateDiff, no licence). Method kept.
- **DMD2 code fork**: CC BY-NC-SA 4.0 (non-commercial) + needs a diffusion "real score" (§0.1). Method
  kept as #6, reimplemented.
- **Self-Forcing, Reward Forcing, CausVid**: autoregressive/streaming DiT (Wan) techniques; the train-test
  gap they fix doesn't exist for a bidirectional 16-frame window model. Kept as compute/method anchors only.
- **rCM, TDM**: need a true diffusion teacher + JVP machinery (rCM); no code (TDM). Deferred.
- **APT / SF-V as such**: big-DiT / SVD one-step with real data; their discriminator ideas fold into #1.
- **Flow-GRPO / DanceGRPO / DDPO**: online RL, rollout-hungry, high reward-hacking risk with a small
  personal reward; Flow-GRPO is for flow-matching models only.
- **Off-the-shelf preference checkpoints** (`mhdang/dpo-sd1.5`, `SPO-SD-v1-5_4k-p_10ep_LoRA`
  ([HF](https://huggingface.co/SPO-Diffusion-Models/SPO-SD-v1-5_4k-p_10ep_LoRA), MIT), GradSPO,
  Diffusion-KTO weights): generic Pick-a-Pic taste on the image UNet. Likely to "clean up" the look. At most
  a 10-minute curiosity A/B as a UNet LoRA at low strength.
- **ViPer / PPD**: personalisation via LLM/VLM preference embeddings for *prompted* T2I; TextureFlow has no
  prompt and one user. The useful takeaway (few examples → embedding → linear model) is in #3.
- **Hyper-SD**: SD1.5 LoRAs with human-feedback + score-distillation stages, but no training code
  found; drop-in testing belongs to the components agent.
- **VideoAlign / HPSv3 / DOVER as training rewards**: trained on photoreal or prompt-alignment data (and
  DOVER is non-commercial); sanity metrics only.
- **InstructVideo, VideoDPO**: ModelScope/VideoCrafter2 methods; their lessons (rank-4 LoRA, segmental
  rewards, over-optimisation warning) are folded into §3.2.

## 9. Link verification

Fetched and resolving (2026-10-21): AnimateDiff-Lightning arXiv + HF; MCM arXiv HTML + GitHub + HF; AnimateLCM
GitHub + arXiv HTML + HF (`wangfuyun/AnimateLCM`); PCM GitHub; T2V-Turbo GitHub + arXiv HTML; VADER GitHub;
DMD2 GitHub + SD1.5 README; Self-Forcing GitHub; DMDR arXiv + GitHub; DanceGRPO GitHub; Diffusion-KTO GitHub + HF;
diffusers DPO + consistency-distillation examples; SPO GitHub + HF listing; CSD GitHub + HF; DOVER GitHub +
licence text; VBench GitHub + arXiv; diffusers AnimateDiff docs; MotionDirector, ADMotionDirector, AD-Evo-Tuner,
SimpleTuner, OneTrainer, ai-toolkit, musubi-tuner GitHub; DART + HPSv3++ arXiv; SigLIP2 + `mhdang/dpo-sd1.5` HF.
Licences/stars/last push via the GitHub API. **Not fetched directly** (search-result only): DenseDPO,
VideoDPO, InstructVideo, PPD, ViPer, HPSv3, VideoAlign paper, APT, SF-V, rCM, TDM, Reward Forcing, GARDO,
LongCat-Video-Avatar 1.5 (its shared-backbone DMD2 detail is from a search snippet), the ACL'26 personalised-IAA
paper.

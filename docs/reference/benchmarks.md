# Benchmarks

Measured numbers for choosing a GPU and for judging speed experiments. Re-run with
`lab.py::bench --gpus …` (and `lab.py::ab` for the quick suite); add a dated section, don't overwrite.

Inputs changed on 2026-10-21 (after every section below): the quick suite is now q1_regions_img2img +
q2_scribble_5styles (the q1–q3 named below were the old 3-case suite), and `bench_hd_15s` and the
matrix cases render new style images (ripples / vines / crowd instead of img_00019/21/24.jpg) — same
sizes and steps, so speed numbers stay comparable; pixels don't.

## 2026-10-22 — window tiling: even context windows + ControlNet once per frame (branch `exp/window-tiling`)

`experiments/plan_windows.py`, stamp `20261022-window-tiling`, RTX PRO 6000, 3 workers, ≈ $1.5 with the gates.
Exp `windows` = ⌈n / (16 − min_overlap)⌉ windows spaced evenly (both passes); `cn_once` = ControlNet once per
frame per step in 16-frame chunks. GPU s = CUDA-event sums over the first pass (`info.first_pass_gpu_s`).
Rendered before NAG and gauss-sigma fusion landed (cfg 1.6 × 70 %, flat fuse): the speed
ratios hold, the absolute seconds are pre-NAG. The 7 s cases render 68 / 70 frames (step 1 loops the control clip whole), so today runs 7 windows there, not 6.

| case (frames) | variant | windows | render s | sample s | latent pass s | ControlNet / UNet GPU s | jerk |
|---|---|---|---|---|---|---|---|
| hd_regions (68) | today | 7 | 91.9 | 32.3 | 31.3 | 6.3 / 24.4 | 0.095 |
| | A1 even, overlap ≥ 5 | 7 | 90.1 | 31.7 | 30.9 | 5.8 / 24.4 | 0.093 |
| | A2 even, overlap ≥ 4 | 6 | 82.3 | 27.4 | 27.6 | 4.9 / 20.9 | 0.094 |
| | A2 + cn_once | 6 | 80.6 | 26.6 | 27.4 | 4.1 / 20.9 | 0.094 |
| hd_scribble (70) | today | 7 | 88.2 | 29.4 | 32.4 | 6.3 / 21.4 | 0.082 |
| | A1 | 7 | 85.9 | 28.8 | 32.1 | 5.8 / 21.4 | 0.071 |
| | A2 | 6 | 77.7 | 24.8 | 28.5 | 4.9 / 18.3 | 0.095 |
| | A2 + cn_once | 6 | 77.0 | 24.1 | 28.4 | 4.1 / 18.3 | 0.095 |
| hd_15s (120) | today | 11 | 122.6 | 32.1 | 52.3 | 6.5 / 23.9 | 0.159 |
| | A1 | 11 | 119.4 | 31.6 | 51.6 | 6.1 / 24.0 | 0.186 |
| | A2 | 10 | 114.4 | 29.0 | 48.2 | 5.6 / 21.8 | 0.120 |
| | A2 + cn_once | 10 | 112.7 | 27.9 | 48.2 | 4.5 / 21.8 | 0.120 |

- **`cn_once` is pixel-identical** (decoded first-pass frames equal, A2 vs A2 + cn_once on all three; quick suite
  `ab` first pass identical). Same cuDNN batch shape per chunk keeps the bits. It saves only ≈ 0.8–1.1 s: ControlNet
  is ≈ 20 % of first-pass GPU time and active on the first 60 % of steps, and with 6–7 windows over 68 frames the
  overlap it removes is small (96 → 80 frame-evaluations). Peak VRAM unchanged (43.5 GB).
- **Window count is the lever**: A2's one window fewer cuts −7 to −12 % of the render (both passes). Moving windows
  changes the render like a new seed (first-pass SSIM vs today 0.53–0.83), so jerk differences (±0.03) sit within
  that variance; the ratings decide.
- **Ratings (Xander, 1–5):** today 3 / A1 3 / A2 2 / A2 + cn_once 2 on every case. **Adopted: `cn_once` as the
  default** ("a keeper"); even tiling rejected: fewer windows cost the look, even spacing alone changes nothing.
- **A1 adopted after all** (Xander, same day: "more spread out and even"): `pipeline.WINDOWS` = even, overlap ≥ 5,
  both passes; `REFERENCE_EXP` puts ADE's windows back for parity. Re-rolls every render (quick suite first-pass SSIM
  vs before 0.76 / 0.65).
- **Overlap sweep** (group SIZE, same stamp, reference = A1; windows stay 16 frames; seconds = sample + latent pass,
  since the CPU encode stage jumped +12 s on one container once):

  | overlap (windows at 68 / 120 frames) | diffusion s hd_regions · hd_scribble · hd_15s | jerk (same order) |
  |---|---|---|
  | 4, A2 (6 / 10), rated 2/5 | 55.0 · 53.4 · 77.2 | 0.094 / 0.095 / 0.120 |
  | 5, A1 = default (7 / 11), rated 3/5 | 62.7 · 60.9 · 83.3 | 0.093 / 0.071 / 0.186 |
  | 8 (9 / 15) | 78.8 · 76.0 · 108.3 (+25–30 %) | 0.084 / 0.086 / 0.275 |
  | 10 (12 / 20) | 102.4 · 98.5 · 141.2 (+62–70 %) | 0.093 / 0.082 / 0.153 |

  Diffusion time scales with the window count; jerk shows no trend with overlap (re-roll noise). **Kept at 5**
  (Xander 2026-10-22: more overlap not worth its time).
  Windows longer than 16 frames (24 / 32, overlap 8) were rendered too: "terrible" (Xander), AnimateLCM is trained
  on 16 frames, so the `length` knob was removed.
- `min_overlap` 3 gives the same window count as 4 on 68, 70 and 120 frames, so it wasn't rendered; it saves one more
  window only on some lengths (e.g. 49–52, 61–65, 121–130 frames, and most above 145).

## 2026-10-22 — NAG guidance (stamp `20261022-nag-guidance`) → NAG φ 5 everywhere is the default (spec 2.0.0), RTX PRO 6000

Normalized Attention Guidance in the cross-attentions at cfg 1.0 vs today's cfg 1.6 on the first 70 % of first-pass
steps; NAG on the same 70 %, τ 2.5, α 0.375. HD cases (hd_regions / hd_scribble, 7 s, latent pass + ESRGAN), unrated:

| variant | render s | sample s |
|---|---|---|
| today (cfg 1.6 × 70 %) | 91.3 / 86.8 | 32.3 / 29.1 |
| cfg 1.0 | 79.1 / 75.7 | 20.4 / 18.6 |
| NAG φ 1.5 / 2 / 3 (text + IP) | 78.8–81.5 / 76.8–78.9 | 21.5–22.3 / 20.0–20.2 |

NAG's extra attentions (77 negative text tokens + 16 uncond IP tokens per style, per cross-attention) cost ≈ +1 s
sampling over cfg 1.0 (≈ 5 %); it saves ≈ 10 s of sampling vs today. First-pass jerk 0.08–0.12, unchanged.
Xander (hd_regions / hd_scribble, 1–5): today 4 / 2, cfg 1.0 2 / –, NAG φ 1.5 / 2 / 3 → 1 / 2 / 3 and 2 / 3 / 3, text-only 1 / 2; φ 4 / φ 5 / every step 3 / 3. NAG plateaus at 3 on both: a different look (smoother, softer, less fine texture across 3 seeds), not a better one. Per-variant table:
`experiments/plan_nag.py`.
Follow-ups: 3 seeds (today vs NAG φ 4, same picture: the look difference is consistent); **NAG φ 4 on every step of
both passes** (group `everywhere`): render 84.0 / 83.0 s vs today 91.3 / 86.8, sampling 22.4 / 21.3, latent pass
33.5 / 35.6 vs 31.1 / 32.2 (NAG adds ≈ 3 s there). Xander: "NAG everywhere looks great" → adopted at φ 5 (spec 2.0.0;
mechanism + caveats: [native.md](native.md) "Guidance: NAG"). Quick suite at the new default (q1 / q2, 640 px, no
latent pass): render 24.9 → 18.6 s / 21.5 → 18.0 s, sampling −3.3 / −3.0 s. Whole task ≈ $4 of GPU.

## 2026-10-22 — loop noise (exp `loop_noise`, branch `exp/loop-noise`, stamp `20261022-loop-noise`), RTX PRO 6000

19 renders, $0.90 (1065 render-s). Loop noise costs no time (`sample` q1 / q2 10.9 vs 11.3 s, hd15 31.9 vs 31.9 s).
First-pass jerk (mean |change of the frame-to-frame change|, lower = smoother), today → start-only ρ 0.25 / 0.5 /
0.75 → every-step ρ 0.05 / 0.1: q1 0.101 → 0.137 / 0.143 / 0.227 → 0.139 / 0.148; q2 0.141 → 0.231 / 0.266 / 0.292
→ 0.236 / 0.300; `bench_hd_15s` 0.159 → 0.291 / 0.318 / 0.340 → 0.406 / 0.479. Time-correlated noise makes motion
*less* smooth and the image busier; every-step mixing at ρ ≥ 0.25 breaks the image (q1 first-pass SSIM 0.20 / 0.12
vs today at ρ 0.25 / 0.5). Xander kept start-only loop noise as a look dial (arg `loop_noise`, [pipeline.md](pipeline.md) "Loop noise"):
the jerk rise is its denser, more static texture.

## 2026-10-22 — window blending: exp `fuse` (stamp `20261022-window-blending`), RTX PRO 6000 → gauss-sigma default

How overlapping context windows' predictions are averaged (`tflab/native/sampling.py::fuse_weights`). Free: render
seconds unchanged (±3 s). First-pass jerk (window-seam jitter; S2's views-only windows were 0.49) and motion amount
(mean frame-to-frame change, to catch damped motion):

| case | flat (today) | pyramid | overlap-linear | gauss-sigma |
|---|---|---|---|---|
| bench_hd_15s jerk | 0.159 | 0.079 | **0.067** | 0.079 |
| hd_regions 7 s jerk | 0.095 | 0.089 | **0.087** | 0.091 |
| hd_scribble 7 s jerk | 0.082 | 0.067 | **0.065** | 0.073 |
| motion vs flat | – | −2 … 0 % | 0 … +2 % | −3 … 0 % |
| first-pass SSIM vs flat | – | 0.82–0.93 | 0.76–0.90 | 0.93–0.96 |

Xander's ratings (15 s / hd_regions / hd_scribble): flat 2 / 2 / 2, pyramid 3 / 2 / 3, overlap-linear 3 / 3 / 2, gauss-sigma 3 / 3 / 3, "very very tiny
differences, close to random" → **gauss-sigma adopted** (`pipeline.FUSE`, branch). Quick suite at the new default: render s
unchanged, first-pass SSIM 0.94 / 0.92 vs flat, jerk q1 0.101 → 0.095, q2 0.141 → 0.132. Render s per case (flat / weighted): 15 s 124 / 120–121 (sample 32.7 → 31.8, latent pass 52.7 → 51.9), hd_regions 91 / 88–91,
hd_scribble 89 / 85; no stage moved > 1 s. The lab's ComfyUI path maps `fuse` onto ADE's own methods (`pipeline.ADE_FUSE`);
ADE's overlap-linear skips the ramps on looped windows touching frame 0, so that one is native-only.

## 2026-10-22 — bisect: cfg 1.0 cost the HD look → cfg 1.6 on the first 70 % of first-pass steps (spec 1.4.0)

Xander on the before/after below: "the original looks a lot better" (more fine detail, depth; the lab smooth and
waxy). `experiments/bisect_defaults.py`, stamp `20261022-bisect`, hd_regions at today's defaults (8 first-pass steps:
img2img 0.8), each of batch 1's departures put back alone, RTX PRO 6000, ≈ $1.6 in all. Ratings 1–5:

| card | render s | sample s | rating |
|---|---|---|---|
| control (cfg 1.0 throughout) | 65.3 | 22.4 | 2 |
| ControlNet to the end / RealESRGAN / Yogi / auto levels off / latent pass 4 steps | 60–67 | ≈ 22 | 2 each |
| cfg 1.5 throughout, latent pass too | 95.2 | 40.6 | 4 |
| cfg 1.5 × first 4 of 8, then 1.0 (latent pass 1.0) | 73.7 | 31.6 | 3 |
| cfg 2.0 × first 4 / first 5 of 8, then 1.0 | 80.4 / 79.9 | 33.3 / 34.2 | 4 / 4 |
| all of the graph's choices on the lab code | 126.4 | 49.5 | 4 |
| the original graph (H100) | 163.5 | — | 4 |

cfg alone is the look (and the shape-following trade: shape F1 0.62 at cfg 1 → 0.49–0.54 with early cfg). A step at
cfg > 1 costs ≈ 2× (the uncond pass), so cost scales with the share of steps above 1, not with the cfg value.
Adopted (Xander): **cfg 1.5 for the first 70 % of first-pass steps (6 of 8 here), then exactly 1.0; latent pass 1.0**,
then the default `cfg` raised to 1.6 (Xander, same day, unrendered: between the rated 1.5 and 2.0),
as args `cfg` / `cfg_fraction` / `upscale_cfg` (spec 1.4.0) so renders record them and agents can vary them:
79.7 s, sample 37.8 s on this case (card `default_07`, unrated). Native and ComfyUI paths stay pixel-identical with
the switch (q1, HD cfg 1.5 throughout, HD default; same container: `results/versus/cfg-identity/`; across containers
the VAE-chunk prior gives PSNR ≈ 45 dB).

## 2026-10-22 — before/after at today's defaults: original ComfyUI graph vs lab (`aa3973e`)

hd_regions inputs (q1: colour-region styles + Canny 0.45 + img2img 0.8), 1024×576, 7 s → 1920×1080, `n_steps` 10
(8 run at denoise 0.8), latent pass 1024; same args on both sides, so the graph keeps its own cfg 1.5, Yogi negative,
RealESRGAN, ControlNet end 1.0 and 4 latent-pass steps (lab: 6). Each container warmed by a tiny render first.
One-off script `results/versus/orig-vs-defaults/orig_vs_lab.py`; review page stamp `20261022-orig-vs-lab`
(`experiments/versus_defaults.py`). ≈ $0.6.

| side | GPU | render s |
|---|---|---|
| original graph (frozen reference; can't run on Blackwell unpatched) | H100 | **163.5** |
| lab, today's defaults | H100 | 81.9 (2.0× — the code) |
| lab, today's defaults | RTX PRO 6000 (production) | **65.3 (2.5×)** |

Black floor (10-bit luma, 10th-percentile `YLOW`): original 137, lab 78 (cfg 1.0 + auto levels: deeper blacks);
mean luma equal (592 vs 602). On H100 the lab's CPU-side stages are slower (encode 17.9 vs 11.4 s, RIFE 7.6 vs 3.4).

## 2026-10-21 — experiment batches 2b + 2c (`--plan plan2b` / `plan2c`), RTX PRO 6000 → new defaults

Same two 16:9 HD cases as batch 2 (7 s, final 1920×1080), first pass via exp `width`/`height`/`steps`. 2b: 30 of
54 ran (24 died in one second on a dropped gRPC channel in the local Modal client, never reaching a GPU; `batch`
now re-sends on that) ≈ $3.8 billed; 2c: 26 renders, ≈ $2.1 billed (billing ≈ wall × containers, ~1.6× the
`render_usd` the batch prints). 2c sets `auto_levels` 0 to stay comparable with 2b. Control (today) on a clean
encode: **65 s**; 2b's 80–93 s controls were a slow-encode outlier (encode 18–34 s vs 7–8 s).

| hd_regions cell (first pass → latent pass) | seconds | rating 2b / 2c |
|---|---|---|
| 768 · 6 or 8 steps → any | 30–63 | 1–3 |
| 1024 · 6 or 8 steps → any | 43–76 | 1–2 |
| 768 · 10 → none (ESRGAN only) | 33 | 4 / 2 |
| **768 · 10 → 1024 · 6** | **52** | **5 / 4** |
| 768 · 10 → 1024 · 8 | 56 | 5 / – |
| 768 · 12 / 14 → 1024 · 6 | 56 / 58 | – / 4, 4 |
| 1024 · 10 → 1024 · 8 | 71 | 5 / – |
| today (1024 · 7 → 1280 · 4) | 65 | 3 / 1 |

Read: first-pass steps are the quality lever (avg 6 → 1.6, 8 → 1.9, 10 → 4.0), flat past 10; the latent pass
matters (without it 2–3, with it 4–5); 768×432 ≥ 1024×576 at 10 steps. hd_scribble rated everything 2–4 with no
cell clearly above today (3); there latent 1024 · 8 beat 1024 · 6 (3 vs 2 in 2c, 4 vs 3 in 2b). Shape-following
(edge F1 vs the control's Canny) drops with steps (768: 0.45 / 0.41 / 0.31 at 10 / 12 / 14) — Xander: frames that
follow the shape less tend to look better, which makes look-only ratings hard. Per stage at 768: sample 1.2–1.5 s
per step; latent pass 1024 · 6 / 8 / 1280 · 6 = 18 / 23 / 31 s. Unrated in 2c (renders exist):
latent-pass denoise 0.3 / 0.45 / 0.55 (today 0.38, same seconds), Q3 ControlNet++ canny / v1.1 seg at 768 · 10 → 1024 · 6.

**Adopted** (spec 1.2.0, Xander's pick): `n_steps` default 8 → **10** (img2img at denoise 0.8 runs 8),
`upscale_resolution` default 1280 → **1024**, latent-pass steps `pipeline.UPSCALE_STEPS` 4 → **6** (graph value in
`REFERENCE_EXP`).
Callers that pass `n_steps` explicitly (WZRD's draft recipes) are unaffected. A 1024×576 first pass at 10 steps now costs
≈ 66 s (today 65); 768×432 (not on the spec's 32-px step yet) ≈ 52 s.

## 2026-10-21 — experiment batch 2 (`--plan plan2`, stamp `20261021-batch2`), RTX PRO 6000

27 renders, $1.52, 16.6 min on 3 containers. Two 16:9 cases (q1 / q2's inputs, first pass 1024×576, 7 s, final
1920×1080); control = HEAD after batch 1's adoptions: **65 s** (sample 18–19, latent pass 23–24, ESRGAN 5, RIFE 3.5,
encode 5–8). Xander rated every render 1–5 in the review page (`results/batch/20261021-batch2/feedback.md`).

| Latent pass (S4) | seconds | his rating (regions, scribble) |
|---|---|---|
| 1024 · 3 / 4 / 6 steps | 51 / 54 / 59 | 3,3 / 3,3 / **5,4** |
| 1280 · 3 / **4 (today)** / 6 | 61 / 65 / 73 | 3,2 / **1,2** / 3,3 |
| 1536 · 3 / 4 / 6 | 73 / 79 / 92 | 2,2 / 2,1 / 4,2 |

Read: more latent-pass steps help, more resolution doesn't (he flagged rating noise); 1024 · 6 is faster than today
and liked best. Settled by batches 2b + 2c (above). Motion: final-video jerk 0.10–0.18
everywhere, no window seams. **Q3a** ControlNet++ canny 3/5 at 0.45 and 0.3 vs v1.1 1/5 (edge F1 0.538 vs 0.533 at
0.45); **Q3b** v1.1 seg 3/5, ControlNet++ seg 2/5 — "tiny differences, need higher-quality renders" → re-run at a
high-quality setting in batch 2b. **Q8** vae-ft-mse: near identical, control "a tiny tiny bit better" → dropped.

## 2026-10-21 — experiment batch 1 (`lab.py::batch`, stamp `20261021-batch1`), RTX PRO 6000

The picks from the component-upgrade scan (`docs/research/`), 110 renders + 5 controls at `8dc0a26`, 6 warm
containers, 12.7 min wall, ≈ $3.1 render + ≈ $0.4 warm-ups. Every variant vs its case's control (today's
behaviour): Δ seconds, first-pass SSIM (`fp`), and for structure the shape F1 (edges of the control signal vs
Canny of the first pass, `tflab/compare.py::shape_f1`; control q1 0.64, q2 0.18 — Scribble lines are thin, so q2's
F1 is low and flat by construction, and style-texture edges count against it). Control seconds: q1 / q2 19.8,
q1u 83.4, q2u 89.3, HD 156.7. **Look verdicts are Xander's (review page), not these numbers.**

| ID | What | Speed | Fidelity to today |
|---|---|---|---|
| S1 | cfg 1.0 throughout / 1.5 × 2 steps / 1.5 × 3 steps | −4.4 / −3.8 / −2.9 s (q1), q2 similar (one +3.5 s outlier) | fp 0.83 / 0.87 / 0.92 (q1), 0.64 / 0.74 / 0.86 (q2); q1 shape F1 rises to 0.69–0.73 |
| S2 | views-only context windows | −3 to −4 s small; −7 s q1u, −16 s q2u | fp 0.77 q1, 0.58 q2: changes the look, not a free win |
| S3 | ESRGAN fp16, whole frames, batch 4 | −4.9 s q1u, −9.7 s q2u | first pass identical, final 0.985 / 0.983 (≈ RIFE floor): **near-free** |
| S4 | latent pass {1280…960} × {cfg 1.5/4, cfg 1/4, cfg 1/3} | 1280·cfg1·4: −10 / −17 s … 960·cfg1·3: −37 / −43 s | final 0.96 / 0.92 at 1280·cfg1·4; 0.85–0.87 (q1), 0.74–0.77 (q2) at ≤ 1152. Every step down changes detail |
| S5 | 6 IP-Adapter slots (old) vs one per style (shipped default) | old is +1.6 / +0.2 s | fp **identical**: confirms the shipped default |
| S6 | ControlNet end_percent {1, .8, .6, .4} × 3 strengths | end 0.4 saves ≤ 1.8 s | q1 shape F1 0.34 (end .4, s .3) … 0.79 (end 1, s .6); F1 tracks strength × end; q2 F1 0.14–0.18 |
| L2 | FastNegativeV2 / plain text negative vs Yogi embedding | ±0.3 s | fp 0.96 / 0.97 (q1), 0.94 / 0.95 (q2): the embedding barely acts at cfg 1.5 |
| Q3a | ControlNet++ canny @ 0.45 / 0.3 vs v1.1 | +0.5–1.5 s | F1 0.58 (CN++ .45) vs 0.64 (v1.1 .45); 0.43 vs 0.46 at .3: not tighter |
| Q3b | seg ControlNets (v1.1, CN++) fed the colour GIF, @ .45 / .7 | +0.5–1 s | F1 0.31–0.35 vs canny control 0.64: follow the regions loosely |
| Q5 | IPA: style transfer / InstantStyle / K+mean(V) / ClipVision Enhancer / noise negative | ±1 s | style transfer + InstantStyle: q1 F1 0.88 (layout follows the control, not the style images), fp 0.63–0.68 q1, 0.32–0.35 q2; noise negative mildest (0.90 / 0.75) |
| Q6 | TCD γ 1 / 0.5 / 0.3 / 0.3 at steps − 2 | γ 0.3 − 2 steps: −3.6 / −4.5 s | γ 1 **identical** to lcm; γ 0.5 fp 0.67 / 0.48, γ 0.3 0.58 / 0.34 |
| Q7 | RIFE 4.26 @ scale 1 / 0.5 | none at 640 px (RIFE ≈ 1 s here) | final 0.96 / 0.95 (q1), 0.87 / 0.85 (q2) |
| Q8 | vae-ft-mse instead of the baked VAE | ±1 s | juggernaut fp 0.977 / 0.976 (subtle), darkSushi 0.94, protogen 0.85 |
| Q9 | reference ControlNet per style region (attn / attn+adain .5 / .8) | +33 s q1, +55–67 s q2 (2.7–4.4×) | fp 0.73–0.81 q1, 0.63–0.76 q2 |
| B2 | AnimateDiff-Lightning 4 / 8 step, no LCM LoRA | −6.3 / −1.9 s | fp 0.55 / 0.53 q1, 0.13 / 0.24 q2: a different look |
| B4 | 2x-NomosUni compact instead of RealESRGAN x2 | −10.6 / −10.1 s | final 0.976 q1u, 0.945 q2u |
| SPEED | HD case: S1 (1.5 × 3) + S2 + S3 + S5 + S4 (1024·cfg1·3) | **156.7 → 73.3 s (−53 %)**: sample 37→22, upscale pass 60→18, ESRGAN 37→13 | fp 0.52 (S1 + S2 move the look) |

**Adopted after Xander's review (2026-10-21):** S1 as cfg 1.0 throughout (also the latent pass), S3 + B4
(Nomos through fp16 batched), S6 CN end 0.6, L2 plain negative (looked identical). S5 was already in.
**S2 rejected:** fine on the short quick cases but it is the HD jitter he saw — on the 15 s case "jerk" (mean
|Δ frame-to-frame change| / mean change, first pass; window seams spike) is control 0.15, S2 alone 0.49, the adopt
set without S2 0.17, with S2 0.49. Adopt set without S2 on HD: **156.7 → 99.0 s (−37 %)** (sample 37→20,
latent pass 60→41, ESRGAN 37→11). Dropped: Q5 style transfer / InstantStyle (bad), Q6 TCD γ < 1 (colour
artefacts), Q9 (slow), B2 (needs different wiring). Undecided, need HD 16:9 frame-by-frame A/B: S4, Q3a, Q3b,
Q8. Q7: no visible difference, kept RIFE 4.7 (4.26 needs two loading workarounds and gains nothing here).

**Side effect of cfg 1.0: a lifted black floor** (measured afterwards from these first passes: ffmpeg → gray
rawvideo → numpy; % pixels luma < 16 / 5th-percentile luma / mean): HD control 25.3 % / 2 / 50 → adopt set
12.8 % / 9 / 49; q2 12.5 % / 3 / 72 → cfg 1.0 7.0 % / 12 / 72 (cfg 1.5 on the first 2 steps: 10.6 % / 6; plain
negative alone: 12.4 %, no effect); q1 (img2img, inherits the photo) barely moves. At cfg 1.0 the negative prompt
no longer acts, so blacks only come back from weights or early-step guidance — the darkness group of the deferred
batch 3 ([../TODO/experiment-batch-3.md](../TODO/experiment-batch-3.md)). WZRD's own clip QC (`WZRD/wzrd/check_frames.py`
`haze` = median per-frame p10 luma, warns > 10) **passes the original graph (6.5) and warns on production now (15.5)**.
**A post levels curve fixes the floor** (scout, 2026-10-21, local numpy on the HD first pass, RGB → BT.709 luma):
one curve for the whole loop, same on R/G/B, `(x − b) / (255 − b)`: b = 8 → haze 8.0, < 16 26.8 %; b = 10 → haze 6.1,
< 16 29.5 % (original 28.1 %); colour saturation unchanged, dark-zone texture std unchanged (16.8 → 18.5), mean luma
47 → 39 (original 49). It does not bring back the original's brighter, crisper highlights — that part is composition
cfg 1.0 lost, only weights / guidance return it. Per-frame stats would pump and break the loop seam; apply on float
frames before the H.264 encode to avoid banding.

**Shipped as step 11b auto levels (`auto_levels`, default 1; [pipeline.md](pipeline.md) steps)**, a linear stretch
of the loop's brightness (max-channel) percentiles 5 / 99.8 % to black / white, so it also restores the highlights.
Measured 2026-10-21 on the RTX PRO 6000 (`lab.py::run --case bench_hd_15s` vs batch 1's `SPEED/hd/adopt_no_s2`, same
args; WZRD haze / % luma < 16 / mean / p99.9 luma / mean max−min chroma): final video 11.3 / 21.6 % / 41 / 191 / 43 →
**4.6 / 29.6 % / 41 / 216 / 49** (original graph 3.2 / 32.5 % / 45 / 232 / 42); first pass haze 15.5 → 6.3 — the
latent pass doesn't re-lift it. Step cost 0.09 s (render 93.6 s). Quick suite (`results/ab/20261021-224700-auto-levels`,
first pass vs the batch-1 baselines): q1 haze 33.8 → 14.0, q2 38.6 → 25.9 (mid-tone textures stay mid-tone: it is
an endpoint stretch, not a darkening curve). Side effect: chroma +12–17 % (the stretch scales colour differences too).

Not run: B8 FlashVSR+ — on RTX PRO 6000 without Block-Sparse-Attention the SDPA fallback refuses the
output size ("would allocate too many mask entries"); needs that kernel (nvcc build, H100). Notes: cross-container
noise shows here too (some S4 q1u first passes 0.981 where siblings are identical; same args); Q9 needed a
vendored Advanced-ControlNet fix (`vendor/VENDOR.md`, masked reference attention at 640×480).

## 2026-10-21 — before/after: original ComfyUI graph (H100) vs lab at `3c216a7` (RTX PRO 6000)

`lab.py::versus`, quick suite, each side one cold container rendering the 3 cases back to back, both sides at
once. Reference = the frozen tree through its ComfyUI server on H100 (the fastest card it runs on: unpatched
upstream crashes on Blackwell). Seconds = `render_s` (model loads included in the first render).

| Case | Reference, H100 | Lab, RTX PRO 6000 | Speedup |
|---|---|---|---|
| q1_depth_img2img | 38.1 | 19.5 | 1.96× |
| q2_regions_scribble | 28.8 | 13.8 | 2.09× |
| q3_island_upscale | 38.2 | 23.6 | 1.62× |
| **batch render total** | **105.1** | **56.9** | **1.85×** |
| batch wall incl. cold start | 134.3 (server boot 11.6) | 74.7 (in-process boot 9.2) | 1.80× |

Same seed, same look, different details: H100 and Blackwell give different numerics (and ComfyUI picks a
different VAE dtype per GPU), so frames are not comparable pixel for pixel; same-GPU `parity` is the
identity check. The entrypoint's process exits with SIGSEGV after it finishes (container teardown with the
reference server still up); the outputs are complete.

## 2026-10-21 — ComfyUI vs native (`native/` probes, ComfyUI-exit audit N2), RTX PRO 6000

Why a full ComfyUI exit is feasible (the port plan: `docs/TODO/comfyui-exit.md`). ≈ $1–1.5 of GPU.

### Line coverage (what renders actually execute)

16 renders in one coverage-traced container (`native/probe.py::coverage`): the quick suite (q1 depth +
img2img, q2 region masks + Scribble + hevc10, q3 island mask + latent upscale) + OpenPose, Canny, `none`,
6 styles, darkSushi + protogen checkpoints, latent + ESRGAN, ESRGAN only, fit pad, gif control, still-image
mask, a rotating mapping mode, denoise 0.7. Contexts split boot from render
(`uv run --with coverage==7.10.7 native/coverage_table.py`).

| subsystem | files: vendored / used by a render | statements | run at boot | run by a render | render share |
|---|---|---|---|---|---|
| core · API nodes (`comfy_api_nodes`) | 66 / 0 | 10,886 | 7,208 | 0 | 0 % |
| core · other architectures (`comfy/ldm/*`: Flux, Wan, Hunyuan, …) | 90 / 0 | 16,385 | 2,701 | 0 | 0 % |
| core · non-SD1.5 text encoders | 33 / 0 | 3,685 | 1,140 | 0 | 0 % |
| core · built-in extra nodes (`comfy_extras`) | 95 / 4 | 12,133 | 4,443 | 105 | 0.9 % |
| core · server, app, execution, node API | 76 / 9 | 11,098 | 3,877 | 320 | 2.9 % |
| core · model mgmt / ModelPatcher / loaders / ops | 49 / 23 | 15,239 | 3,248 | 2,218 | 14.6 % |
| core · samplers + k-diffusion | 8 / 5 | 3,000 | 421 | 598 | 19.9 % |
| core · SD1.5 model code (UNet, VAE, CLIP, cldm) | 23 / 11 | 4,101 | 622 | 1,327 | 32.4 % |
| pack · AnimateDiff-Evolved | 44 / 17 | 9,399 | 3,028 | 1,504 | 16.0 % |
| pack · Advanced-ControlNet | 23 / 4 | 4,732 | 1,120 | 359 | 7.6 % |
| pack · IPAdapter_plus | 5 / 4 | 1,641 | 321 | 370 | 22.5 % |
| pack · controlnet_aux | 88 / 34 | 5,530 | 1,169 | 1,687 | 30.5 % |
| pack · eden_comfy_pipelines | 20 / 5 | 4,734 | 1,049 | 352 | 7.4 % |
| pack · essentials | 9 / 2 | 2,512 | 766 | 70 | 2.8 % |
| pack · Frame-Interpolation | 19 / 3 | 2,431 | 451 | 240 | 9.9 % |
| pack · VideoHelperSuite | 11 / 4 | 2,270 | 702 | 169 | 7.4 % |
| **total** | **660 / 125** | **109,801** | **32,281** | **9,319** | **8.5 %** |

Read: boot imports all 660 files (the prune kept only imported files) and runs 32k statements of module
bodies and registration; renders touch 125 files. Of the 9.3k render statements, ≈ 2.8k are runtime
plumbing a native pipeline doesn't need at all (ModelPatcher, model management, the sampler machinery),
1.3k are SD1.5 model code that diffusers/transformers replace bit-identically, 1.7k are preprocessors
(kept as a library), and ≈ 2.2k (ADE + ACN + IPA) carry the TextureFlow-specific behaviours of phase 2.
Heaviest render files: `model_patcher.py` 475, ADE `motion_module_ad.py` 442, `samplers.py` 425,
`model_management.py` 353, ADE `model_injection.py` 324, `sd1_clip.py` 314, ADE `sampling.py` 307.

**Boot** (`native/probe.py::boot`, fresh container): torch + CUDA init 2.5 s (any pipeline pays it),
diffusers + transformers import 0.2 s, then ComfyUI **4.5 s** (`import main` 2.3 s, built-in extra nodes
0.7 s, API nodes 0.4–0.7 s, custom packs 0.7–1.0 s; 661 modules, 1,154 node classes). With
`--disable-api-nodes`: 3.8 s, 594 modules, 981 classes.

### Component benchmarks: ComfyUI vs native

`native/probe.py::components` (one container per run). Identical weights and inputs on both sides;
seconds = median of 3–5 warm calls, CUDA-synced; peak = VRAM above the starting allocation. "Floor" = how
far each side lands from an fp32 run of the same weights (or from itself, for nondeterministic kernels).
That floor is what separates kernel noise from a real difference.

| Component (shape) | ComfyUI | Native | Closeness | Verdict |
|---|---|---|---|---|
| UNet forward (2×16 frames, 768×448, fp16) | 0.178 s, 2.9 GB (xformers) | diffusers SDPA 0.182 s / xformers 0.190 s, 2.9 GB | **bit-identical** (both) | drop-in |
| ControlNet v1.1 forward (same batch) | 0.075 s | diffusers 0.081 s | **bit-identical**, 13/13 residuals | drop-in |
| CLIP-L text, "" and negative + TI embedding | 4–9 ms (fp32) | transformers 2.7 ms | **bit-identical** | drop-in |
| LCM loop, 6 steps, 8×768×448, cfg 1.5, ADE schedule | 0.57 s (KSampler) | 0.53 s (native loop + ComfyUI's UNet module) / 0.56 s (native loop + diffusers UNet) | **bit-identical** (both); sigma table + step sigmas identical | drop-in (30 lines) |
| AnimateLCM LoRA merge | in-place fp16 merge | peft `load_lora_weights` + `fuse_lora`, 0.4 s | max-abs 4.8e-4 over 282 weights | fp16 rounding |
| VAE decode (24 frames) | 0.58 s, **18.1 GB** (bf16) | diffusers bf16, batch 8: 0.62 s, **5.6 GB** | PSNR 57 vs ComfyUI; both 58.5 dB from fp32 | precision floor |
| VAE encode (8 frames) | 0.116 s | 0.110 s | rel L2 5.5 % vs ComfyUI; ComfyUI 1.4 %, diffusers 5.5 % from fp32 | real but small: encode in fp32 |
| CLIP-ViT-H vision (6 images) | 0.060 s (fp16) | transformers 0.012 s | rel L2 9e-3; ComfyUI 1.2e-3 from fp32, transformers 8.8e-3 | run native in fp32 |
| Motion module, down block 0 (320 ch) | 10.3 ms (ADE) | diffusers 11.0 ms | fp32 vs fp32: rel 1.3e-3 → **identical** with per-frame GroupNorm | real difference, fixed |
| Motion module, mid block (1280 ch) | 1.0 ms | 1.0 ms | fp32 vs fp32: rel **2.1e-2** → 6.7e-7 with per-frame GroupNorm | real difference, fixed |
| RIFE ×3 (25 frames, 768×448) | 0.152 s | IFNet + loop 0.101 s | PSNR 57.4 vs node; node vs itself 57.4 | at the nondeterminism floor; 1/3 faster |
| DepthAnythingV2 (8 frames) | 2.62 s (node reloads weights) | detector loaded once: 0.65 s (+ 2.0 s one-time load) | **bit-identical** | cache it (phase 0) |
| Scribble XDoG / AnyLineArt (8 frames) | 0.13 s / 0.36 s | (same library) | — | keep |
| h264 encode (72 frames, crf 19) | 0.83 s (VHS) | ffmpeg pipe 0.82 s | decoded frames **identical** | drop-in |
| Checkpoint → modules on GPU | 1.3 s (`CheckpointLoaderSimple`) | 2.6 s (safetensors + diffusers conversion + module init) | — | use `low_cpu_mem_usage` / meta init when porting |

**What it means:** speed is not the reason to exit. Per component, native is the same speed (UNet,
ControlNet, VAE, encode) or slightly faster (RIFE, CLIP). The win is a pipeline that is plain PyTorch end to
end: trainable (exit phase 4), readable, and ≈ 4.5 s faster to boot. Correctness is not the obstacle either:
the models reproduce exactly. The work is the TextureFlow-specific behaviour layer (`docs/TODO/comfyui-exit.md` phases 2b–2g).

Not benchmarked: IP-Adapter's masked attention and ADE's context windows (no drop-in exists; they are
exit phases 2e/2f), Eden's mask animation (copied verbatim, so identical by construction), ESRGAN (same
`spandrel` call either way).

## 2026-10-21 — VideoHelperSuite bump (N3 #3), local ffmpeg + RTX PRO 6000

`0a3b1eb` → `4d907be` (lab-only, `vendor/pins.json`). What changes in our encode (`VHS_VideoCombine`, all four
outputs): float→uint8 is rounded (+0.5) instead of truncated, the raw input is tagged RGB / full range / bt709,
and `-vf colorspace=all=bt709:iall=bt601-6-625:fast=1` becomes `-vf scale=out_color_matrix=bt709` with
explicit tv-range bt709 tags. Encode speed, file size and output tags are unchanged.

**Colour round trip** (GPU-free; float frames → each version's exact args → decoded as bt709 → error vs the
float source in 8-bit LSB; 24 frames of 768×448 from `test_inputs/` style images; ffmpeg 7.1 from
imageio-ffmpeg 0.6.0; script `roundtrip.py`, not kept):

| encode | mean \|e\| old → new | mean bias (R,G,B) old → new | PSNR old → new |
|---|---|---|---|
| h264 crf 19 (`output_video`, `first_pass_video`) | 3.10 → 2.76 | −2.4 → −1.9 | 36.2 → 36.9 dB |
| h264 crf 25 (previews) | 3.82 → 3.53 | −2.3 → −1.9 | 33.9 → 34.2 dB |
| hevc10 crf 22 (`output_codec=hevc10`) | 2.46 → 2.28 | −1.0 → −0.5 | 37.3 → 37.6 dB |

Read: closer to the rendered frames on every codec, ≈ 0.5 LSB less darkening. The rest of the 8-bit bias
(≈ −1.9 LSB in both versions) comes from 4:2:0 + 8-bit YUV, not from VHS; hevc10 mostly avoids it.

**Renders** (`ab` quick suite vs the `b3fb1a2` baselines): first pass uniformly **+0.5 LSB brighter** in R, G
and B (mean signed diff 0.48 / 0.47 / 0.53), plus ≈ 2.4 LSB per pixel of re-compression noise, flat across
frames. First-pass SSIM 0.96–0.98 (that noise, not a change of image); sheets identical by eye
(`results/ab/20261021-143757-vhs-bump/overview.png`, local). Encode stage within ± 0.2 s. `parity --only q1`
(L40S): first pass, control and mapping previews pixel-identical vs the frozen reference through the
reference-style encode ([lab.md](lab.md)). Cost ≈ $0.4.

## 2026-10-21 — ComfyUI-exit phase 0: detector cache + `--disable-api-nodes` (branch `exp/cheap-wins`), RTX PRO 6000

Two behaviour-neutral changes: preprocessor detectors are loaded once per process
(`comfyui_controlnet_aux/utils.py::cached_detector`, `vendor/VENDOR.md`), and every backend boots with
`--disable-api-nodes` (`tflab/service.py::COMFY_FLAGS`). Warm = runs 2–3 of `bench --case <c> --runs 3`
on one container, branch vs a `main` checkout, same GPU, same hour.

| case (preprocessor) | warm `controlnet` stage, main → branch | warm render | cold (1st) render |
|---|---|---|---|
| q1_depth_img2img (DepthAnythingV2) | 2.13 → **0.10 s** | 12.66 → **10.69 s** (−16 %) | 18.6 → 18.4 s |
| pose_person (OpenPose: body + hand + face) | 0.77 → **0.39 s** | 3.79 → **3.46 s** | 9.1 → 10.6 s (cold-disk noise) |
| q3_island_upscale (AnyLine: TEED + lineart_standard) | 1.26 → 1.27 s | 22.9 → 22.7 s | 27.7 → 26.9 s |
| Scribble XDoG, Canny, `none` | no weights, nothing to cache | — | — |

- The first render of a preprocessor in a process still pays the load; only later renders gain. Production's
  GPU snapshot warms up on Scribble XDoG, so a restored container pays the depth load (≈ 2 s) on its first
  depth render, then not again while it stays warm. Kept that way on purpose (Xander, 2026-10-21): most renders
  don't use depth, so the warm-up doesn't preload it.
- AnyLine gains nothing: MTEED is tiny (+0.00 GB) and its ≈ 1.2 s is CPU work (lineart_standard + skimage
  `remove_small_objects`).
- Resident VRAM once loaded: DepthAnythingV2 vitl **+1.25 GB**, OpenPose **+0.48 GB**, TEED ≈ 0 (peak VRAM
  q1 25.7 → 27.0 GB, pose 12.9 → 13.4 GB). Fine on 96 GB; it counts on the 24 GB local-GPU plan.
- **Boot** (`--disable-api-nodes`, 3 cold containers each, interleaved, smoke): in-process ComfyUI boot
  7.19 / 7.97 / 7.90 s → 6.67 / 6.58 / 6.71 s, **≈ −1.0 s** per cold container (every flagged boot faster
  than every default one). In production that only shortens the snapshot creation after a deploy; restores
  skip the boot.
- Preprocess per frame, warm: DepthAnythingV2 ≈ 0.08 s/frame (audit: 0.65 s for 8 frames). Still control
  images are one frame, so frame batching (`common_annotator_call` loops per frame) could only help video
  control inputs. Not tried.
- `ab --label cheap-wins` (cold containers, so cache misses only): first pass pixel-identical to the main
  baselines in all three cases; render 17.4 / 18.0 / 23.1 s vs 17.9 / 16.6 / 26.7 s (cold noise).
  Overview: `results/ab/20261021-140533-cheap-wins/overview.png` (local, gitignored).
- Parity (L40S): smoke, Scribble, DepthAnythingV2 (a cache hit after smoke) and pose_person first passes
  pixel-identical vs the frozen reference; `--repeat` cache hit vs miss identical for OpenPose (all three
  deterministic outputs) and AnyLine (control + mapping previews; q3's first pass then still missed: VAE
  decode chunking follows free VRAM, fixed by `parity`'s `isolate` — `pipeline.md` traps). `deploy.py::vs_deployed --case pre_DepthAnythingV2Preprocessor`: same keys, first pass
  pixel-identical vs the deployed app.

Cost ≈ $1.3 (partial full parity, 2 repeat parities, quick parity, 7 boot runs, `ab`, 6 three-render benches, `vs_deployed`).

## 2026-10-21 — eden_comfy_pipelines bump (N3 #4, branch `exp/eden-bump`), RTX PRO 6000

`17146e1` → `65b08a7` (lab-only, `vendor/pins.json`): Xander's "Modernize" commit — vectorised mask-animation
loops (`Animation_RGB_Mask`), local RNGs instead of reseeding global state. Main vs bump, one container each,
same seed, every `map_*` mode + a mask stress case (24 s, 1024×576, 6 styles, 4 steps, no upscale) + `bench_hd_15s`:

| case | `style_mapping` main → bump | render main → bump |
|---|---|---|
| 12 animated `map_*` modes (2 s, 320²) | 0.07–0.10 s → 0.03–0.05 s | ≈ 3.4 → 3.2 s |
| `mask_stress_24s_6styles` | 4.05 → **2.77 s** | 76.4 → 74.1 s |
| `bench_hd_15s` | 1.37 → **0.93 s** | 160.3 → 159.1 s |

`control_input` (`Eden_AllMediaLoader`) also ≈ 0.2–0.3 s faster per render. **Output unchanged:** first pass,
mapping-motion preview and control preview pixel-identical in all 15 cases and the quick suite (`ab`); final
video SSIM 0.96–0.98 = the RIFE floor. The seeding change doesn't reach us (`LoadRandomImage` runs with
`sort=True, n_images=-1`, i.e. no random pick). Read: a correct, small win (≈ 1 % of a render) — the mask
nodes were never the bottleneck. Re-prune note in `vendor/VENDOR.md`. Cost ≈ $0.6.

## 2026-10-21 — RIFE pack bump (N3 #1, branch `exp/rife-bump`), RTX PRO 6000

ComfyUI-Frame-Interpolation `c336f718` → `26545cc` (lab-only, `vendor/pins.json`), graph defaults kept
(fp32, `batch_size` 1, no compile).

| | before (main) | after (bump) |
|---|---|---|
| HD `bench_hd_15s`: render | 209 s ($0.176) | **166 s ($0.139)** |
| HD: `rife` stage | 51 s | **6.9 s** |
| HD: `sample` / `upscale_pass` / `esrgan` | 39 / 63 / 36 s | 40 / 63 / 37 s (unchanged) |
| quick suite `rife` stage (q1 / q2 / q3) | 9.8 / 8.8 / 11.9 s | 0.3 / 0.3 / 0.5 s |
| quick suite render (q1 / q2 / q3) | 27.3 / 25.2 / 37.9 s | 21.9 / 20.8 / 29.0 s |

First pass pixel-identical (RIFE is downstream); final video SSIM vs main 0.971–0.987, the same as two
bumped renders against each other (0.972–0.989) — i.e. inside the run-to-run floor; sheets identical by eye.

**Why it got faster — not fp16/batching/compile.** `lab.py::rife_bench` (RIFE alone on the HD bench's 120
source frames at 1920×1116, one container) puts the bumped node's GPU work at ≈ 6 s whatever the settings:

| config | s | peak VRAM | vs fp32 |
|---|---|---|---|
| fp32, batch 1 (graph default) | 6.2 / 5.6 (rerun) | 1.4 GB | rerun: PSNR 77, max 1 LSB |
| fp16, batch 1 / 4 / 8 | 6.4 / 6.5 / 6.6 | 0.7 / 2.9 / 5.8 GB | PSNR 53.5, SSIM 0.9992 |
| bf16, batch 8 | 6.7 | 5.9 GB | PSNR 36.7, max 232 LSB — visibly lossy, don't |
| fp16, batch 8, `torch.compile` | 34.1 cold, 7.8 warm | 8.6 GB | PSNR 65 |

So the old stage's ≈ 45 s overhead was in the pinned node's frame loop, not the network. Inference from
the code (not isolated in a run): the old `vfi_utils._generic_frame_loop` ran `gc.collect()` after **every**
frame pair — slow with ComfyUI's large heap, CPU-bound (hence "RIFE doesn't scale with the GPU", worse on
H100 hosts, and smoke's RIFE time tracking pair count rather than resolution); the bumped RIFE node has its
own loop that collects only every `clear_cache_after_n_frames` (36) pairs. fp16 / batching / compile are
not worth turning on: no speedup at 1920, and compile costs 30 s per cold container.

Cost of the experiment: ≈ $0.6 (one `rife_bench`, two `ab`, one HD run).
## 2026-10-21 — attention backend / `--fast` flags (N3 #2, branch `exp/attention-backend`), RTX PRO 6000

Quick suite (`ab`, cold containers) with extra ComfyUI flags (`--comfy-flags`), vs the main baseline. Stage
seconds q1 / q2 / q3; `upscale_pass` only exists in q3. Same-day xformers control included for noise.

| flags | UNet attention that ran | sample | upscale_pass | vae_decode | render | first-pass SSIM |
|---|---|---|---|---|---|---|
| none (xformers, today) | `attention_xformers` | 6.99 / 8.26 / 6.26 | 10.21 | 0.56–0.68 | 26.8 / 26.6 / 37.7 | 1.0 (identical) |
| `--use-sage-attention` | sage → **falls back to pytorch on every call** | 6.91 / 8.38 / 6.28 | 10.06 | same | 27.2 / 25.5 / 38.4 | 1.0 (identical) |
| `--use-pytorch-cross-attention` | `attention_pytorch` (SDPA) | 6.80 / 8.12 / 6.11 | 9.98 | same | 26.3 / 26.7 / 35.7 | 0.958–0.984 |
| `--fast fp16_accumulation` | xformers | 7.19 / 8.61 / 6.51 | 10.37 | same | 28.1 / 25.5 / 38.0 | 0.952–0.978 |
| `--fast autotune` (cudnn.benchmark) | xformers | 10.0 / 11.3 / 8.75 | 21.1 | 4.1–4.9 | 40.1 / 40.7 / 64.1 | 0.960–0.985 |

Warm container (`bench --case q3_island_upscale --runs 3`): renders 40.4 / 36.1 / 35.7 s without flags vs
64.1 / 35.0 / 34.4 s with `--fast autotune` — ≈ 3 % faster once warm, +24 s on each container's first render.

**Read: keep today's flags (xformers, no `--fast`).**
- **sageattention 1.0.6 can't run SD1.5**: it only takes head dims 64 / 96 / 128 and SD1.5's are 40 / 80 / 160,
  so each of the ≈ 8,000 attention calls per render logs "headdim should be in [64, 96, 128]" and ComfyUI
  falls back to pytorch attention — same speed, and the first pass stayed pixel-identical (inference: the
  fallback lands on the same mem-efficient kernel xformers uses, and xformers stays on for the VAE). A sage version with other head dims would be a stack change (image rebuild).
- **SDPA** is ≈ 2 % faster on the diffusion stages (≈ 0.2 s on a quick render), within a few runs' noise,
  and breaks first-pass pixel identity (drift SSIM 0.96–0.98; this flag also moves the VAE off xformers — likely the main source, not isolated).
- **fp16 accumulation**: no speedup (SD1.5 matmuls are not the bottleneck here), drift 0.95–0.98.
- **autotune** costs ≈ 4 s of cuDNN search per new shape (every stage, every cold container) for ≈ 1 s back
  per warm render, and makes the first pass drift (different conv algorithms). Only worth it for a long-lived
  container rendering one shape over and over.
- Diffusion attention is not where the SD1.5 time goes at these sizes; the remaining speed levers are in
  fewer steps / smaller passes (research roadmap), not the kernel.

Sheets: `results/ab/<stamp>-{sage,sdpa,fast-autotune,fast-fp16acc,xformers-control}/overview.png` (local, gitignored) — composition identical in every variant; drift shows as faint
detail-level differences on edges (strongest in q3's island), no change in look. Cost ≈ $1.05 (5 `ab` + 2 three-render benches).

## 2026-10-21 — GPU sweep, `bench_hd_15s` (N1)

Case: 15 s (120 frames at 8 fps → 360 after RIFE), 768×448, 8 LCM steps, Scribble ControlNet, 3 styles,
latent upscale pass to 1280 + ESRGAN → 1920 long side. One render per GPU, first render in a fresh
container (model loads included; they are a few seconds of a multi-minute render). Lab tree at
`2de471f` (+ Blackwell patch). Cost = render seconds × Modal list price that day.

| GPU | $/h | Render | $/render | Peak VRAM | Boot |
|---|---|---|---|---|---|
| **RTX PRO 6000** (Blackwell, 96 GB) | 3.03 | **209 s** | **$0.176** | 41.9 GB | 8.6 s |
| A100-40GB | 2.10 | 331 s | $0.193 | 24.6 GB | 13.7 s |
| L40S (the old production card) | 1.95 | 358 s | $0.194 | 26.8 GB | 10.4 s |
| A10 (24 GB) | 1.10 | 707 s | $0.216 | 16.5 GB | 10.8 s |
| H100 | 3.95 | 252 s | $0.277 | 36.6 GB | 14.2 s |
| L4 | 0.80 | — | — | — | cancelled mid-render (client connection drop at 10:56); already slower than A10 per step, so off the frontier |

**Read:** the RTX PRO 6000 is the fastest *and* the cheapest per render — it dominates the L40S on both
axes (1.7× faster, 10 % cheaper). A100-40 ≈ L40S on cost, a bit faster at HD (the 2026-10-09 512² test
had it slower — resolution matters). H100 is fast but the most expensive per render; A10 is cheap per
hour but slow enough to cost more per render. Peak VRAM ≤ 42 GB everywhere (`--highvram` keeps every model
resident, so it grows with available memory); 24 GB fits this case.

Per-stage seconds (where the time goes):

| Stage | A10 | L40S | A100-40 | H100 | RTX PRO 6000 |
|---|---|---|---|---|---|
| sample (first pass, 8 steps) | 170 | 78 | 69 | 43 | 39 |
| upscale_pass (latent 1280, 4 steps) | 278 | 128 | 104 | 56 | 63 |
| esrgan (×2 → 1920) | 173 | 72 | 74 | 60 | 36 |
| rife (×3 → 24 fps, at 1920) | 52 | 42 | 46 | **60** | 51 |
| encode (4 mp4s) | 11 | 10 | 14 | 12 | 8 |
| everything else | 22 | 28 | 24 | 20 | 12 |

**Leads:** (1) the two diffusion passes are ≈ 55–65 % of the render and scale with GPU speed; (2) ESRGAN
is 17–25 % — a big target for a cheaper upscaler or fp16; (3) **RIFE does not scale with the GPU** (H100
is the slowest) — likely fp32 + CPU-side frame handling at 1920; the upstream RIFE bump (fp16,
batching, compile — N3 #1) aims right at this; (4) encode ≈ 10 s is fixed overhead.

## 2026-10-21 — smoke, cold, three GPUs

`smoke` (25 frames, 384², 4 steps, no upscale): L40S 25.7 s, RTX PRO 6000 20.0 s, B200 22.9 s —
sampling 3.4 / 2.0 / 1.7 s, RIFE 4.8 / 7.9 / 11.4 s (RIFE again slower on newer GPUs).

## 2026-10-21 — first quick-suite draft (since replaced; sequential, one container), L40S

First render of each (old) case: q1 42.9 s (includes depth/CLIP-vision/ControlNet loads),
q2 30.2 s, q3 45.1 s (latent upscale to 1024); 161 s wall including boot and transfers.

## 2026-10-21 — quick suite (`ab`, parallel: one container per case), cold containers

| Case | L40S | RTX PRO 6000 |
|---|---|---|
| q1_depth_img2img (photo → depth ControlNet + img2img 0.8) | 37.4 s | 27.3 s |
| q2_regions_scribble (colour regions → style masks + Scribble) | 37.4 s | 25.2 s |
| q3_island_upscale (video mask island + latent upscale 1024) | 59.4 s | 37.9 s |

Wall time of one `ab` run (3 containers in parallel + compares): 100–150 s on L40S. Every Blackwell
preprocessor path verified on RTX PRO 6000: DepthAnythingV2 (patched), Scribble, AnyLineArt (quick suite),
OpenPose (`pose_person`, 15.9 s), Canny (13.5 s).

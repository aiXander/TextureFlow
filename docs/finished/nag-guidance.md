# Experiment: NAG, guidance inside attention instead of a second UNet pass

**Status:** knob built + batch rendered on branch `exp/nag-guidance` (`e63ea44`), **rated: NAG plateaus at 3/5, a different look rather than a better one; the seed side-by-side awaits Xander's call** (done-when 1–3 met; 4 depends on his call). Results at the bottom.
new agent can implement and test on its own". Origin: idea S1 in `docs/research/pipeline-ideas.html`.

**Goal:** keep the look that cfg 1.6 gives on the early steps, but at cfg-1 cost: one UNet pass per step instead of
two.

**Done when**
1. An exp knob `nag` exists on the native path. With the knob unset, renders are pixel-identical (`ab --only q1`
   first pass identical to its baseline).
2. The probe ran: q1 at cfg 1.0 + NAG, next to today (cfg 1.6 on 70 % of steps) and cfg 1.0 without NAG, with
   sampling seconds for each.
3. A small batch (below) is on the review page for Xander to rate, and its result is written into
   `docs/research/00-overview.md` and `docs/reference/benchmarks.md`.
4. Only if Xander adopts it: a spec arg (e.g. `guidance: cfg | nag`, additive) and a default change. A default
   change also goes into `pipeline.REFERENCE_EXP` so parity keeps rendering the graph's cfg.

Budget: probe under $0.2, batch about $1.5.

## Why

The first pass runs cfg 1.6 on its first 70 % of steps (7 of 10), then exactly 1.0 (`pipeline.texture_flow`,
`cfg_switch`). A cfg step runs the UNet on a doubled batch (uncond + cond, `sampling.Denoiser._calc_cond_batch`),
so sampling costs 7 × 2 + 3 = 17 UNet-passes instead of 10. cfg 1.0 throughout is about 40 % faster, but the bisect
(2026-10-22, `docs/reference/benchmarks.md` "bisect") rated it 2 against 4: the early high-cfg steps carry the HD
look. On the HD case, sampling ≈ 38 s of ≈ 80 s.

## What cfg actually contrasts here

The positive and negative branches differ in only two things:

| | cond (positive) | uncond (negative) |
|---|---|---|
| text | `""` | `pipeline.NEGATIVE_PROMPT` ("nsfw, … face, man, woman, person") |
| IP-Adapter | each style's embeds (`IPSlot.cond`) | the black-image embeds (`IPSlot.uncond`) |
| ControlNet | same hint and strength | same (it differs only through the text context) |

So cfg pushes toward "the style images, no faces" and away from "a black image + the negatives". Both differences
live in the UNet's **cross-attention** layers. That is exactly where NAG works.

## NAG in one paragraph

Normalized Attention Guidance (arXiv [2505.21179](https://arxiv.org/abs/2505.21179); ComfyUI reference
implementation [ChenDarYen/ComfyUI-NAG](https://github.com/ChenDarYen/ComfyUI-NAG)). In each cross-attention layer,
compute the output with the positive context Z⁺ and with the negative context Z⁻, from the same queries.
Extrapolate: Z̃ = φ·Z⁺ − (φ − 1)·Z⁻. Then normalise per token: if ‖Z̃‖₁ / ‖Z⁺‖₁ > τ, scale Z̃ down to that ratio
τ. Then blend: Z = α·Z̃ + (1 − α)·Z⁺. It was designed for few-step distilled models, where cfg breaks, which is our
LCM case. Starting values for SD1.5 from the paper: φ 2, τ 2.5, α 0.375. The paper's notation and the reference
code may differ by one in φ, so check `nag_scale` in the reference code before trusting the numbers.

## Where it goes in our code

- `tflab/native/attention.py::UNetAttnProcessor`. For a cross-attention call (`module_key` set) with NAG on:
  - Z⁺ = what it computes today: text attention + Σ over IP slots of `weight · mask · attn(q, K_ip, V_ip)`.
  - Z⁻ = the same sum with the negative text context (`attn.to_k` / `to_v` of the negative prompt's embedding) and
    each slot's `uncond` embeds, with the same masks and weights.
  - Combine as above, before `attn.to_out`.
- Variant `where`: `"all"` (the whole cross-attention output, as above), `"ip"` (only the IP part; text uses
  Z⁺), `"text"` (only the text part). It's not known in advance which one carries the look.
- `AttnState` gets the NAG settings and the negative text embedding (`(1, 77, 768)`). `sampling.Denoiser` sets
  them, and switches NAG on only for the first `fraction` of steps, the way `cfg_steps` works today.
- The middle block's cross-attention has no IP patch (a ComfyUI quirk that is part of the look,
  `set_unet_processors`). Apply only text NAG there, or nothing; it's a variant.
- Self-attention, the motion module and ControlNet's own attention stay untouched.
- **When NAG is off, the code path must stay bit-identical** (`native/slices.py` is the latent gate,
  `docs/reference/native.md`).

The exp knob: `nag = {"scale": φ, "tau": τ, "alpha": α, "where": "all"|"ip"|"text", "fraction": 0–1,
"latent_pass": bool}`. Add it to `tflab/exp.py::KNOBS` **and** to `pipeline.NATIVE_KNOBS`; a knob missing from the
latter routes the render to the ComfyUI path, which then raises "no native path".

Cost: per cross-attention layer, one extra attention over 77 text tokens and one per style over 16 IP tokens.
That's small next to the self-attention over thousands of pixels, but measure it (`info["stage_s"]["sample"]`).

## Test plan

1. **Gate:** knob unset → `uv run modal run --env wzrd lab.py::ab --only q1 --label nag-off` shows first-pass
   SSIM 1.0.
2. **Probe** (3 renders, under $0.2):
   `lab.py::ab --only q1 --label nag-probe --exp '{"cfg": 1.0, "nag": {"scale": 2, "tau": 2.5, "alpha": 0.375,
   "where": "all", "fraction": 0.7}}'`, plus `--exp '{"cfg": 1.0}'` as the "no guidance" reference. Look at the
   sheets. If NAG looks closer to today than cfg 1.0 does, go on to the batch.
3. **Batch** for Xander: `experiments/plan_nag.py` on the two HD cases (`experiments/plan2.base_cases`: hd_regions
   and hd_scribble, 7 s, 1024×576 + latent pass), about 8 variants: today's cfg (control), cfg 1.0, NAG
   `where=all` at φ 1.5 / 2 / 3, NAG `where=ip` and `where=text` at φ 2, and NAG φ 2 with `latent_pass`. That's
   16 renders, ≈ $1.5. `lab.py::batch --plan plan_nag`, then `tools/batch_review.py` + `tools/review_server.py`
   (the review UI Xander uses; it shows render seconds next to his ratings).
4. Write the numbers (sampling seconds, ratings) into `docs/reference/benchmarks.md` and update the S1 status in
   `docs/research/00-overview.md`.

## Risks

- NAG was tested on DiT models (Flux, SD3, Wan) and on distilled SDXL. Nobody has published results on AnimateDiff
  + IP-Adapter "V only" + LCM. It may need other values or not hold the look at all.
- The black-image uncond is an unusual "negative". Extrapolating away from it may push contrast or saturation
  rather than "style".
- If NAG can't hold the look, the fallback is **guidance distillation**: a LoRA trained to reproduce cfg 1.6 in one
  pass. That is idea T1 in the ideas page and would be the first training run of the trainable-graph sprint
  ([trainable-graph.md](trainable-graph.md)). Training needs Xander's go, because it costs more than $5.

## Results (2026-10-22, branch `exp/nag-guidance`, RTX PRO 6000)

Built as specified: `UNetAttnProcessor._nag_attention` (`tflab/native/attention.py`), set per step by
`sampling.Denoiser` (`nag`, `nag_steps`), parsed by `render.nag_settings` (missing keys → φ 2, τ 2.5, α 0.375,
where all, mid on, fraction 1). φ is ComfyUI-NAG's `nag_scale` exactly (`z⁺·φ − z⁻·(φ−1)`, no off-by-one).
`where` only picks which parts get the negative in Z⁻ (text, IP, both); the norm cap always sees the whole
cross-attention output. Gate: knob unset → q1 first pass identical to the `exp-nag-guidance` baseline.

**Probe** (q1, `ab --only q1`): first-pass sample s today 11.1 · cfg 1.0 7.7 · cfg 1.0 + NAG φ 2 (all, 70 %) 8.1.
SSIM vs today 0.76 (cfg 1.0) / 0.74 (NAG), but by eye cfg 1.0 goes milky and low-contrast while NAG keeps
today's saturation and contrast: SSIM tracks composition drift here, not the look.

**Batch** `experiments/plan_nag.py`, stamp `20261022-nag-guidance`, 16 renders (hd_regions / hd_scribble):

| variant | render s | sample s | first-pass SSIM vs today | jerk | Xander 1–5 |
|---|---|---|---|---|---|
| today (cfg 1.6 × 70 %) | 91.3 / 86.8 | 32.3 / 29.1 | — | 0.095 / 0.082 | 4 / 2 |
| cfg 1.0 | 79.1 / 75.7 | 20.4 / 18.6 | 0.79 / 0.66 | 0.113 / 0.076 | 2 / – |
| NAG φ 1.5 all | 81.5 / 78.9 | 22.3 / 20.0 | 0.81 / 0.63 | 0.110 / 0.100 | 1 / 2 |
| NAG φ 2 all | 80.1 / 77.7 | 21.6 / 20.2 | 0.77 / 0.57 | 0.106 / 0.106 | 2 / 3 |
| NAG φ 3 all | 78.8 / 76.8 | 21.5 / 20.0 | 0.71 / 0.52 | 0.098 / 0.113 | 3 / 3 |
| NAG φ 2 IP only | 79.0 / 77.2 | 21.4 / 20.0 | 0.78 / 0.57 | 0.103 / 0.104 | 2 / 3 |
| NAG φ 2 text only | 78.8 / 76.6 | 20.9 / 19.3 | 0.79 / 0.65 | 0.120 / 0.080 | 1 / 2 |
| NAG φ 2 all + latent pass | 80.3 / 78.6 | 21.4 / 20.0 | 0.77 / 0.57 | 0.106 / 0.106 | 3 / 3 |
| *follow-up* NAG φ 4 all | 83.4 / 78.5 | 22.1 / 20.5 | 0.71 / 0.51 | 0.098 / 0.112 | |
| NAG φ 5 all | 83.1 / 77.1 | 22.1 / 20.0 | 0.71 / 0.51 | 0.098 / 0.114 | |
| NAG φ 3 · α 0.5 all | 80.9 / 78.7 | 21.5 / 20.2 | 0.67 / 0.49 | 0.091 / 0.126 | |
| NAG φ 3 all, every step | 79.2 / 78.2 | 21.9 / 20.7 | 0.70 / 0.51 | 0.095 / 0.109 | |

NAG costs ≈ +1 s of sampling over cfg 1.0 and saves ≈ 10 s (≈ 32 %) of sampling vs today, ≈ 11 s (12 %) of the
whole render (the latent pass, ≈ 31 s, doesn't change). Jerk (first-pass window-seam jitter, > 0.3 = bad) stays at
0.08–0.12 everywhere. **Xander's ratings** (hd_regions / hd_scribble): NAG beats today on hd_scribble (3 vs 2) but not on hd_regions
(best 3 vs 4); on hd_regions the rating rises with φ (1.5 / 2 / 3 → 1 / 2 / 3), so NAG looks under-dosed at the
paper's values. His notes: "def looks different, hard to say if it's better / worse", "def different aesthetic".
Text-only NAG is the weakest (1 / 2). Follow-up group `stronger` (φ 4, φ 5, φ 3 · α 0.5, φ 3 on every step) rendered
into the same stamp (8 renders, ≈ $0.8), unrated. φ 4 and φ 5 come out nearly identical (SSIM 0.708 / 0.706): past
φ ≈ 4 the τ 2.5 norm cap saturates, so further strength has to come from α or τ. By eye they get crisper, more
saturated leaves than φ 3 but a cleaner, smoother aesthetic than today's fine ridged texture.
Ratings for `stronger` (Xander): φ 4 3 / 3, φ 5 3 / 3, φ 3 · α 0.5 2 / 2, φ 3 every step 3 / 3. **Every NAG variant
from φ 2 up plateaus at 3 on both cases** (today 4 on hd_regions, 2 on hd_scribble): a different look of about equal
quality, not a better one. Xander: "still very hard to compare", because NAG moves the composition, so one seed
compares two different pictures. Group `seeds`: today vs NAG φ 4 on seeds 1 and 2 (8 renders, ≈ $0.8; today 91 / 87 s
render, 32 / 29 s sampling; NAG φ 4 79–80 / 78 s, 21.5 / 20 s), shown as one labelled 3 × 2 side-by-side per case
(`results/batch/20261022-nag-guidance/sbs_<case>.mp4`, rows = seeds 7 / 1 / 2, columns = today | NAG φ 4). By eye,
consistent across seeds: today keeps more fine ridged surface texture and sparkle, NAG is smoother and softer with more
depth-of-field blur.
Group `everywhere` (Xander: NAG's promise is cfg-everywhere quality at cfg-1 speed, and the batch had only guided
today's 70 % first-pass schedule): NAG φ 4 on every first-pass step and in the latent pass, 2 renders (≈ $0.2), vs
today's default. Render 84.0 / 83.0 s (today 91.3 / 86.8), sampling 22.4 / 21.3 s (32.3 / 29.1), latent pass
33.5 / 35.6 s (31.1 / 32.2: NAG adds ≈ 2.5–3.5 s there). Side-by-side: `sbs_everywhere.mp4` (rows = cases, columns
= today | NAG). By eye: hd_scribble gains crisper vines and more leaves; hd_regions gets more and more saturated leaves
but keeps NAG's softer surfaces vs today's fine ridges. Unrated. Still untested: cfg 1.5 everywhere as the control. Agent's first read, before the ratings: the look lives in the IP-Adapter part — `all` and `ip` at φ 2–3 bring
back today's crisp leaves and contrast; `text` only looks like cfg 1.0 (the positive prompt is empty, so the text
contrast carries little). Latent-pass NAG changes little.

Review page: `uv run tools/review_server.py --port 8932` → http://127.0.0.1:8932/20261022-nag-guidance/review.html
(ratings autosave to `results/batch/20261022-nag-guidance/feedback.json`). GPU spent ≈ $3.8 (baseline 2 renders,
gate + probe 3, batch 16 + 8 stronger + 8 seeds + 2 everywhere + warm-ups: ≈ 75 GPU-min on RTX PRO 6000). Numbers also in `docs/reference/benchmarks.md`.

**Open:** Xander's ratings → adopt or not (done-when 4: spec arg `guidance: cfg | nag`, default change, and
`pipeline.REFERENCE_EXP` keeps parity on cfg). Untested: `mid` off, τ above 2.5, α above 0.5.

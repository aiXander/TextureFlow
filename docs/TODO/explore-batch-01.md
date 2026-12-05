# Explore batch 01: an overnight exploratory render run on the desktop RTX 3090

**Goal (Xander, 2026-10-22):** one overnight-sized batch that shows the breadth of what TextureFlow can do —
stunning, diverse, creative renders at cranked-up settings — collected in **one flat folder** he downloads to his
Mac, watches and rates. The ratings seed (a) choosing better defaults and (b) a personal aesthetic classifier
later (not built now). This run only renders; it decides nothing.

**Rendered; the open part is Xander's ratings.** The configs and groups below are kept so the ratings can be read
(what each sweep moves, its anchor).

## Status: rendered (2026-10-22 20:13 → 2026-10-23 03:07), waiting for Xander's ratings

- **104 / 104 rendered, 0 failures, 0 cut.** Render time 6.9 h (mean 239 s vs 250 s estimated, ratio 0.955);
  wall 6 h 54 m incl. one relaunch. Per group (mean s): A 273 · B 274 · C 277 · D 138 · E 187 · F 250 · G 320 ·
  H 265 · I 274 · J 336 · K 245.
- **The 6 h cap was lifted mid-run** (Xander, 22:52): killed right after render 42 finished, relaunched without
  `--budget-h`; the resume skipped the 42, so tier 3 (K-wild) rendered in full.
- Ran from a `git archive` snapshot of `0f5621b` (`$TFLAB_STATE/explore01_src`) because the memory-cuts sprint had
  uncommitted `tflab/` edits in the shared tree; so the batch ran **without** those RAM cuts.
- Peaks: 19.6 GB allocated / 25.7 GB NVML, no OOM. Host RAM hit 0.4 GB available + 10–12 GB swap on the 16 s
  J-format renders and the animated-GIF renders, with no slowdown and no failure. No code fixes were needed.
- Output: `results/explore01/` on the desktop (673 MB: 104 × `<id>.mp4` + `<id>.json`, `ratings.csv`, `_run.log`,
  `_log.jsonl`). Download: `rsync -avP --exclude '_*' <desktop>:SSD2TB/Github/textureflow-lab/results/explore01/ ~/Movies/textureflow-explore01/`.
  Rating: `rating` (0–9, WZRD Studio's scale) + `tags` / `notes` in `ratings.csv`; the runner never overwrites them.
- How the run was done (snapshot, detached launch, lifting the budget): [../reference/local-gpu.md](../reference/local-gpu.md) "Overnight batches".

## Open: after the ratings come in

Ratings → which defaults move (each sweep has an `anchor` to compare with) and the first rows of a preference
dataset (`docs/TODO/research-roadmap.md`). A second batch would sample around the top-rated renders.


## What's prepared

| Path | What |
|---|---|
| `experiments/explore01/make_configs.py` | generates the configs (seeded, deterministic) + prints the time estimate. Docstring = config schema. |
| `experiments/explore01/configs/NNN_<group>_<name>.json` | **104 render configs**: `id`, `group`, `tier`, `intent`, `varies` (the one factor a sweep moves), `anchor` (the render a sweep compares against), `est_s`, `args` (TextureFlow args, media by key), `files` (key → `test_inputs/...`). The id is the resume key: never rename mid-run. |
| `tools/local_batch.py` | the runner: one booted `Renderer` (`tflab/service.py`) on the local GPU, renders configs in filename order → `<out>/<id>.mp4` (the final `output_video`) + `<id>.json` (config + resolved params incl. seed + `info.stage_s` + timings + peak VRAM). Resumable, OOM-tolerant, `--budget-h`, `--dry-run`, `--only`. Docstring has the details. |

Shared settings (every config, `BASE` in `make_configs.py`): **12 first-pass steps**, latent upscale on at
**1280** (1024 for the cheap one-factor sweeps, 1536 for three renders), **ESRGAN off**, output size = the latent
pass's exact size (no final stretch; 1280×720 at 16:9, 960×960 square), RIFE ×3 → **24 fps** (Xander: less VRAM / RAM than the production ×4), h264 (plays on every Mac),
auto levels 1, NAG 5, motion 1.1. Sweep groups share seed 1111 so only the swept factor moves.

## The groups (renders in this order: tier 1 → 2 → 3, then by checkpoint to limit model reloads)

| Group | n | Tier | What it explores |
|---|---|---|---|
| A-free | 12 | 1 | no shape input: 4 curated palettes (goldfire, jungle, contrast, tide) × the 3 checkpoints (juggernaut / darkSushi / protogen) |
| B-mapping | 8 | 1 | the 8 main style-motion patterns (circles, rectangles, pushing segments, stripes, crossfade, flow_noise) on the same 4 styles + seed |
| D-dials | 25 | 1–2 | one dial at a time vs an anchor: nag_scale 1/3/8, loop_noise .3/.5/.75, 6 IP-Adapter weight types, motion .85/1.3, auto_levels 0/.5, steps 8/14, density .2/.6, 4 short text prompts |
| F-shape | 9 | 1–2 | the Φ logo through every preprocessor (Scribble, Canny, Depth, LineArt, none), loop_noise pinning, strength 0.7, inverted Φ, a 2:1 ultra-wide stripes input |
| G-anim | 7 | 1–3 | animated inputs: scribble.gif (rotating X), color_canny.gif (morphing ring; its flat colours as style regions, img2img), bars.mp4 |
| H-skin | 6 | 1–2 | img2img "AI skin" of photos (Chichen Itza pyramid, Petra, a guitarist via OpenPose) at denoise 0.75–0.9 |
| C-fields | 10 | 2 | how regions meet (style_softness 0/.2/.5 × tokens/attention), style_paths (regions that morph material), crossfade style_hold |
| E-res | 3 | 2 | upscale 1024 / 1280 / 1536 on the same first pass: does a bigger latent pass add beauty or just time? |
| I-mask | 2 | 2–3 | diffusion mask (a cross): only the cross animates, the photo / shape shows through |
| J-format | 6 | 2–3 | 9:16 portrait, 3:1 ultra-wide, two 16 s 6-style loops, single-style renders |
| K-wild | 16 | 3 | random combos inside known-good ranges (all knobs at once): coverage of the space for the classifier |

Style images: **only** Xander's six in `test_inputs/style_images/` (foam, ripples, crowd, lava, vines, clover). The
pyramid and Petra photos (`test_inputs/upper/`) are used only as shape / img2img / mask-backdrop inputs, never as
style images (Xander, 2026-10-22).

**Time:** the estimate (fit on the 3090's `bench_hd_15s`, `docs/reference/local-gpu.md`) is tier 1 3.1 h, tier 2
2.6 h, tier 3 1.5 h = 7.2 h; the run is capped at **6 h** with `--budget-h 6`, so it ends partway through tier 3
(the wildcards) unless renders come in faster than estimated. The cap rescales each estimate by the measured
ratio, so it self-calibrates after the first render. Local GPU: no Modal cost.

**VRAM:** every config stays well under the measured-safe envelope (`docs/reference/local-gpu.md`: 15 s at
1280-upscale peaked at 15.3 GB allocated): density ≤ 0.6, upscale 1536 only on 8 s clips, ≤ 16 s (Xander, 2026-10-22: max 16 s per render; also keeps RIFE's fp32 frames in host RAM). `stress_max`
(density 1.0 + 1536 + 24 s) OOMs on this card — nothing here comes near it.


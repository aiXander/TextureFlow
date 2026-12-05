# The lab harness (`lab.py`, `vendor/`, `tools/`)

How the repo turns "edit any line of the pipeline" into a measured Modal run.

## Two ComfyUI trees, one container

| Tree | Built from | Role |
|---|---|---|
| `/root/ComfyUI` | `vendor/ComfyUI/` in this repo, mounted at container start and **copied** in (`shutil.copytree`, ≈ 1 s) | the lab: `tflab/pipeline.py` boots it in-process (`Renderer(comfy=True)`: the ComfyUI path for exp knobs `tflab/native` lacks, and VHS for parity's reference-style encode); renders still default to the native denoiser, as in production |
| `/root/ComfyUI-ref` | upstream ComfyUI + all 13 packs at `reference/snapshot.json`'s hashes, git-cloned at image build | the frozen reference: rendered through a ComfyUI server subprocess (port 8188) with `reference/workflow_api.json` — the fallback app's (`comfyui_app/`, `wzrd-textureflow`) exact path |

Why the copy instead of using the mount directly: ComfyUI and some packs locate files through
`realpath(__file__)` and write next to themselves (input/output dirs, weight symlinks from
`link_weights`), so the tree must be a real writable directory. Why mounted instead of baked: a code edit
then costs nothing but the next container start — no image rebuild.

The image's heavy layers (apt, torch 2.10 cu130 + xformers + sageattention, `requirements.lock`) are
step-for-step `deploy.py`'s and the fallback `comfyui_app/app.py`'s, so Modal reuses the cached layers; keep
them identical unless you mean to change the stack (a changed layer costs a multi-minute rebuild).

Weights: the `textureflow-models` volume (owned by the fallback `comfyui_app/app.py`, whose `download_models` is its only writer — never write to it from the lab), mounted at
`/weights` and symlinked into both trees at their ComfyUI-relative paths (`models.json` lists them).

## `Lab` (Modal class, default GPU RTX PRO 6000)

Default `GPU = "RTX-PRO-6000"` (fastest and cheapest per render, `benchmarks.md`); `Lab.with_options(gpu=…)`
for any other card. `parity` always runs on `PARITY_GPU = "L40S"`: the frozen reference is unpatched upstream
and crashes on Blackwell. `ab` baselines are stored per GPU type (`baselines/<name>/<gpu>/<case>/`) because
renders differ across GPU types (first-pass SSIM ≈ 0.8 L40S vs RTX PRO 6000, same composition).


- `render(args, files)` — production's render core itself (`tflab/service.py::Renderer`, app
  `textureflow-lab`, request ids `lab-…`; [service.md](service.md)): same args, same response dict, plus
  `info.comfy_flags` and `timings.boot_s`. `Lab.start` copies the vendor tree, links weights into the
  reference tree, installs the trace hook, then `Renderer.boot()`.
- `models_check(a, b)` (entrypoint `lab.py::models_check [--cpu N] [--cold-only]`, ≈ $0.15) — the model
  manager on one container: thread-locality of `torch.device` / inference mode, A's models loaded cold-parallel /
  serial / parallel, then A and B rendered with the manager off (`prefetch` False, unlimited budget) and on (B
  under a budget forced just short of its projection, so it must evict), every output compared. The entrypoint
  also spawns two fresh containers running `cold_load(job, prefetch)` side by side for a fair cold serial-vs-parallel
  number. → `results/models_check/<stamp>/report.json`; results in [native.md](native.md#the-model-manager-tflabmanagerpy).
- `parity(name, args, files, repeat)` — reference render then lab render on the same GPU, seed forced to
  1234 unless given; compares all four outputs (`tflab/compare.py`: identical bytes/pixels, max-abs, PSNR,
  luma SSIM) and returns a 3-row sheet (first/middle/last frame: reference | lab | |diff|×4). `repeat`
  renders the lab side twice: final-video SSIM (RIFE noise) plus `identical_pixels_by_output` for the three
  deterministic outputs — the second render reuses every cached loader and detector, so this is the
  cache-hit-vs-miss check. `isolate` (default on; entrypoint `--no-isolate`) frees the other side before
  each side renders — lab: the model manager cleared (`tflab/manager.py`), `pipeline._CACHE` and the controlnet_aux `_DETECTORS` cache cleared +
  `unload_all_models` + `empty_cache`; reference: `POST /free`, wait until it holds < 1 GB — because
  ComfyUI's VAE decode chunking follows free VRAM ([pipeline.md](pipeline.md#traps)). The report's `vram`
  block records free VRAM at each side's start, the lab's `get_free_memory` readings and its UNet batch
  sizes. `tools/q1_parity.py` runs named variants through `parity` and writes side-by-side videos.
  **The gate compares the lab's frames encoded the reference's way** (`Lab._render_lab_ref_encoded`):
  the lab's VideoHelperSuite is bumped (`vendor/pins.json`) and encodes differently from the frozen
  reference's (rounding vs truncating float→uint8, other colour args), so `parity` wraps
  `pipeline.save_video` to also encode each output with the reference tree's own `video_formats/*.json`
  main_pass and truncation. Each output's report holds that comparison (the gate) plus `lab_encode`, the
  comparison against the lab's real encode, which is never identical: first-pass SSIM ≈ 0.97 is
  re-compression noise. The lab side renders with `pipeline.REFERENCE_EXP` (the graph's values for the
  defaults production changed after batch 1, [pipeline.md](pipeline.md#traps)); `ab` and `run` render today's defaults.
- **Quick-suite L40S parity misses before 2026-10-21 were the harness, not the code:** reference server and
  lab shared one GPU without freeing, so their VAE decode chunking differed (q1/q2/q3 PSNR 40–57; the
  reference even missed *itself* on a re-render). With `isolate`, q1/q2/q3 are pixel-identical run back to
  back on one container. q3's old lab-vs-lab miss is the same trap: 30 frames at 768×448 need ≈ 45 GB to
  decode in one chunk, so on L40S the split point follows whatever is loaded (`exp/q1-parity`).
- `warm(renders)` takes `(args, files)` or `(args, files, exp)` tuples: a plan's `warmup_renders` can warm both
  diffusion paths (`experiments/native_vs_comfy.py` does).
- `Lab(trace=True)` — boots with a `sys.addaudithook` recording every `open` / `listdir` / `scandir` /
  `glob` under `/root/ComfyUI`; `touched()` returns those plus every imported module file.
- Suites (`tflab/cases.py`): `QUICK` = 2 show-like cases Xander picked from three review sweeps (2026-10-21):
  `q1_regions_img2img` (color_canny.gif's flat colours → style regions + Canny + img2img) and
  `q2_scribble_5styles` (scribble.gif → Scribble, 5 styles in moving stripes); juggernaut, upscale off,
  lengths that are whole GIF loops; coverage note at its definition — what `ab` and default `parity`
  render. Style lists never put two styles of one colour family next to each other (`STYLES` comment).
  It replaced the 3-case `q1_depth_img2img` / `q2_regions_scribble` / `q3_island_upscale` suite, whose
  inputs were removed; parity and benchmark history that names q1–q3 means that old suite. In q1 the
  style on the GIF's big cream region dominates the look, so its style list matters more than q2's;
  `PARITY_FULL` = 14 single-feature cases (`--suite full`); `bench_hd_15s` for `bench` (15 s, 768×448,
  8 steps, latent 1280 + ESRGAN → 1920).
- `compare(a, b)` — compare two renders' output bytes (same report + sheet as parity), used by `ab`.
- `Lab(rife='{"dtype": "float16", ...}')` — JSON overrides of `pipeline.RIFE_OPTS` for the container;
  `run` / `ab` take it as `--rife`. `rife_bench(video, configs)` times step 14 alone per config on one
  container and scores each against the first (entrypoint `lab.py::rife_bench`, default: the HD bench
  output decimated back to its 8 fps frames).
- `Lab(comfy_flags="--use-pytorch-cross-attention")` — extra ComfyUI CLI flags on top of `tflab/service.py::COMFY_FLAGS` (`--highvram --disable-api-nodes`);
  `run` / `ab` / `bench` take `--comfy-flags="..."` (the `=` matters: the value starts with `--`). Every
  render's `info` records `comfy_flags` and `attention` (the UNet attention function that ComfyUI picked —
  note a backend can still fall back per call, e.g. sage on SD1.5 head dims, which only shows in the logs).
  **ComfyUI flags only reach the ComfyUI path** (`exp={"native": False}` or a knob outside `pipeline.NATIVE_KNOBS`);
  the default native denoiser ignores them (its attention is fixed: `tflab/native/attention.py`).

## The A/B loop (`lab.py::ab`)

Renders only the lab side of the QUICK suite — all cases at once, one container each (`render.spawn`;
`max_containers=3`), so wall time ≈ one boot + the slowest case — and compares each case to its **stored
baseline render**
in `~/.cache/textureflow-lab/baselines/<name>/<case>/` (default name `main`; outside the repo so every
git worktree shares it). Each baseline's `result.json` holds a fingerprint of the case's args + input
bytes and the commit it was rendered at: a case with no baseline or a changed fingerprint is
re-baselined automatically (printed as `NOTE`); `--save` re-baselines all. Output in
`results/ab/<stamp>[-label]/`: per case the new mp4s, `sheet.png` (baseline | new | |diff|×4, frames at
25 / 50 / 75 % of the final video) and `report.json` (render seconds, per-stage deltas, SSIM),
plus `overview.png` (all sheets stacked, built locally with ffmpeg) and `summary.json`. Remember the
RIFE floor: the final video differs ≈ SSIM 0.97 between identical runs; `first_pass_identical` /
`first_pass_ssim` is the clean signal.
- `max_containers=3`, `scaledown_window=120`, one input at a time. Entry points call methods sequentially
  on one container, so model loads are paid once per run.

## Before/after showcase (`lab.py::versus`)

The frozen reference alone (`Lab.render_ref`: its ComfyUI server + `reference/workflow_api.json`, nothing of
the lab tree) on `--ref-gpu` (default H100: the fastest card it runs on, it crashes on Blackwell) vs the lab
pipeline on the default GPU, both batches at once, each one cold container rendering the cases back to back.
Writes `results/versus/<stamp>/`: per case `ref_*` / `lab_*` mp4s and a labelled `sbs.mp4` (reference left;
built locally with `h264_videotoolbox`), `summary.json` / `summary.md` (per-render and batch seconds). A
showcase for humans, not a gate: different GPUs give different pixels, so judge parity with `parity`.

## Experiment batches (`lab.py::batch`, `tflab/exp.py`, `experiments/`)

Many variants of the quick cases in one resumable run, plus a review page. Batch 1's numbers: [benchmarks.md](benchmarks.md).

- **`tflab/exp.py` — lab-only knobs.** `texture_flow(..., exp=None)` (and `Renderer.render(exp=)`) reads every
  experiment knob as `X.get(knob, production default)`, so `exp` unset = production; `exp.check` rejects unknown
  knobs (`KNOBS` lists them: first-pass size (off the spec's 32-step), steps/cfg/CFG schedule, sampler incl. TCD, VAE, negative, IP-Adapter inputs,
  ControlNet model / end_percent / reference, motion model / context, upscale res/cfg/steps, ESRGAN fp16 / model,
  RIFE ckpt / scale). Never put an experiment into `tflab/spec.yaml`. Traps solved there: ADE drops
  `guarantee_steps` on img2img, so the CFG switch is a keyframe at the midpoint sigma (`cfg_switch_percent`;
  the knobs `cfg` / `cfg_fraction` / `upscale_cfg` set the cfg schedule under exp `guidance: cfg` (production guides with NAG
  since spec 2.0.0, `docs/reference/native.md`), `cfg_hi_steps` an exact step count);
  a custom sampler must also be appended to `KSampler.SAMPLERS` or ComfyUI silently runs euler
  (`register_sampler`); released `rife426.pth` carries training keys and RIFE 4.26 at scale 0.5 needs
  H, W % 128 (`preload_rife`, `pad_frames`).
- **Weights:** `experiments/weights.json` → volume `textureflow-lab-weights` (`lab.py::weights` fills and
  sha-checks it), mounted at `/lab-weights` and linked into the lab tree. Never the production volume.
- **`experiments/plan.py`** (batch 1) / **`plan2.py`** (batch 2: HD 16:9 cases, reuses plan.py's helpers) / **`plan2b.py`** (first × second pass sweep) / **`plan2c.py`** (steps 10–14, latent-pass denoise via exp `upscale_denoise`, Q3 at the sweet spot) / **`plan_res.py`** (resolution buckets: 18 first-pass sizes by pixel count, aspect, square, 64-px grid; latent pass scales with the first pass; 768×432 = reference) / **`plan_fuse.py`** (window blending: exp `fuse` × 3 cases; its `validation_jobs` is a 4-render probe) — the
  jobs (`jobs()`, `validation_jobs()` one render per code path, `warmup_renders()`), each job's control
  (`control_key`), and the review explainers (`GUIDE`, `CASES`, `describe`, optional `TITLE`). A new batch = a new
  `planN.py`; knobs in a plan mean "vs the defaults at the commit it was written", so never re-render an old plan.
- **`lab.py::batch --stamp S [--plan plan2] [--only substr,…] [--workers N] [--validate] [--dry-run]`** → `results/batch/S/<group>/<case>/<variant>/`
  (4 mp4s + `result.json`, or `error.json`), `manifest.json`, `runs.jsonl`. Resumable by fingerprint (args + exp):
  re-run the same stamp to retry failures (a dropped client connection is re-sent up to twice by itself, `lab._transient`). **Run long batches with `modal run --detach`:** when the local client misses Modal's app heartbeat ("Deadline exceeded", e.g. with another agent's batch on the same uplink), Modal stops the app and every queued job fails in a second with `ConflictError: function … is stopped` (2026-10-22, twice in a row); detached, the app survives and the resume finished cleanly. Controls first; each job waits for its control and
  `Lab.render_exp` scores it against it (`shape_f1`, `vs_control`). Every container is warmed first
  (`Lab.warm`): cold containers pay model loads inside `stage_s` (IP-Adapter 8.7 s cold vs 0.9 s warm).
  `--workers > 3` raises `max_containers` for that run only — ask Xander.
- **`tools/batch_review.py results/batch/S`** → `review.html` (template `tools/batch_review.html`): h264 proxies
  (`proxy/` 640 px for the grid, `proxy_hd/` 1920 for enlarge / A-B), per-row synced playback (rate nudging,
  seek only past 0.5 s drift), one full-screen viewer per case row (click any video): every video stacked in
  place, ← / → swaps on the same moment, space freezes a frame (flips then seek every video to that frame's centre
  and swap only once it's decoded — needs the server's HTTP Range support), ↑ / ↓ steps frames, S = lossless stills
  (`stills/`: PNGs of the final video at 20 / 50 / 80 %, snapped to a multiple of 3 = a rendered frame, not a RIFE
  one), 1–5 or clickable stars rate (same storage as the grid), the row re-sorts by rating live (default; O = grid order), Z zoom; bar and strip have fixed heights
  so flipping never moves the picture; per case row with ≥ 6 timed renders a live render-seconds-vs-rating chart
  (dashed line = renders rated higher than everything faster), a first-pass "jerk" chip (`*.jerk.json` cache; ffmpeg frame difference, > 0.3 = window-seam jitter),
  ratings / notes / verdicts in localStorage, markdown export. Rebuild after
  partial runs. Serve it with `uv run tools/review_server.py` (port 8931, no-cache): the page then also saves the
  feedback to `results/batch/S/feedback.json` + `feedback.md` every 30 s and on tab close, and restores from it when
  browser storage is empty — read Xander's notes there. The plan module is the one `manifest.json` names.
- **Reusing the review UI** (Xander, 2026-10-21: "make sure to save that in the repo, we'll often re-use it") — any
  set of renders to judge, not only `lab.py::batch`'s: write `results/batch/<S>/manifest.json` (`stamp`, `plan` =
  module under `experiments/` giving `GUIDE` / `CASES` / `describe` / optional `TITLE`, `jobs`: `key` =
  `group/case/variant`, `label`, `exp`, `args`, `control` = the reference job's folder key or ""), and per job
  `<key>/` with the mp4s (`first_pass_video`, `output_video`, `control_signal_preview`; any subset) + `result.json`
  (`render_s`, `stage_s`, `metrics`, `info`; what's missing just doesn't show). `flashvsr.py` writes into the same
  layout from its own app. Ratings / notes live in browser storage keyed by `stamp` and in `feedback.json` / `.md`
  on disk; Xander's verdicts come from `feedback.md`. When testing the page, use a copy with another `stamp`
  (his ratings sync across tabs of the same stamp).
- `experiments/flashvsr.py` — own Modal app/image for FlashVSR+ (torch 2.7); blocked on RTX PRO 6000 (benchmarks).

## `native/` — ComfyUI-exit probes (Modal app `textureflow-lab-native`, lab-only, CI never deploys it)

Lab image layers + `coverage`, weights volume read-only. Measures what the native-PyTorch port (`docs/TODO/comfyui-exit.md`) needs: line coverage of real renders, the boot breakdown, ComfyUI-vs-native component speed and closeness (`native/components.py`, one `c_*` function per component; results in `benchmarks.md`, "ComfyUI vs native"). From the repo root:

```bash
uv run modal run --env wzrd native/probe.py::coverage            # 16 traced renders → results/native/coverage/ (≈ 4 min)
uv run --with coverage==7.10.7 native/coverage_table.py          # → table.md + per_file.json
uv run modal run --env wzrd native/probe.py::boot                # boot breakdown, default vs --disable-api-nodes
uv run modal run --env wzrd native/probe.py::components [--only unet,sampler,...]   # → results/native/components-*.json
uv run modal run --env wzrd native/probe.py::components --only leaf   # phase-1 gate: every tflab/leaf.py function vs its node (≈ 4 min)
```

`c_leaf` prints one `[leaf] <function> <case>: {...}` row per comparison; all must be `identical` except
k-means (`leaf._kmeans` is deterministic on purpose; rows show the node's own `node vs node (floor)`) and RIFE
(at its floor). Trap: the probe image mounts `test_inputs/` as is, `.DS_Store` included — filter by suffix.

Trap: a Modal entry file must not be named `app.py` here, because Modal mounts it as `/root/app.py`,
which shadows ComfyUI's `app` package (`ModuleNotFoundError: app.logger`).

## Pruning `vendor/`

`tools/vendor.py` exports upstream at the pinned hashes (`reference/snapshot.json`, overridden per pack by
`vendor/pins.json` for lab-only bumps) (only the 8 packs in its `LAB_PACKS`; the other 5
are pure graph plumbing). `lab.py::trace` renders every case in `tflab/cases.py` except a few slow or
network-only duplicates (`TRACE_SKIP`) **through the ComfyUI path** (`exp={"native": False}`: it reads a superset
of the native path's files, and the prune must keep its node code) and records what the lab tree touched. `tools/prune.py` deletes
everything else (keeping LICENSE files, packages' `__init__.py`, and listed directories) and copies the
manifest to `vendor/touched.json`, so the cut is reproducible. `vendor/VENDOR.md` has the before/after
numbers.

What the trace cannot see: files read by C/C++ code (cv2, safetensors, ffmpeg subprocesses — none of
them read vendored files today) and code only reached on branches no case exercises. `lab.py::parity`
after a prune is the check; a new branch needs a new case in `tflab/cases.py` before the next prune.

## Cost and timing (RTX PRO 6000 ≈ $3.03/h, L40S ≈ $1.95/h)

- Container start: ≈ 13 s (1 s copy, ≈ 11 s in-process ComfyUI boot). The reference server adds ≈ 15 s on
  the first parity call.
- Smoke render (25 frames, 384², 4 steps): ≈ 26 s cold (model loads inside the steps), less warm.

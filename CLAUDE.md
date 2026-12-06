# CLAUDE.md

## Mission

TextureFlow is Xander's SD1.5 video-texture generator: 1–6 style images (IP-Adapter, each style
conditioning its own region through animated masks) + an optional shape/control input (ControlNet,
or img2img via `denoise`) + AnimateDiff-LCM motion with looped context windows → a seamlessly looping
video, RIFE-interpolated to 32 fps (×4; the graph did 24), optionally latent-upscaled and ESRGAN'd to 1920 px. It renders VJ
loops and surface-hugging textures for WZRD, Xander's additive projection-mapping system.

**This repo is the lab and the production source.** The pipeline is one plain-Python function (`tflab/pipeline.py`) over vendored, editable, pruned copies of
every line of node code it runs, plus a Modal harness that renders any change next to the frozen
reference stack (the original ComfyUI graph) on the same GPU. Goals, in order: faster renders, better quality, then deeper surgery
(fewer steps, modern techniques, finetuning the whole stack as one PyTorch graph) — **while keeping
the "old, weird SD1.5 aesthetic"** Xander likes. A faster or cleaner render that loses that look is a
regression. Not a commercial project: weight and code licences are no constraint, so don't flag
them.

**Deployed:** `deploy.py` = Modal app **`textureflow`** (env `wzrd`), the endpoint WZRD renders with. It is
released from Xander's laptop with `tools/release.sh` (lint → smoke render → deploy → check → rollback on
failure); **a push to `main` deploys nothing** and GitHub holds no Modal credential. The lab app `textureflow-lab` (`lab.py`) only exists while
a `modal run` is going.

**GitHub:** the public repo `aiXander/TextureFlow` (the local folder keeps the name `textureflow-lab`). It replaced the
private `aiXander/textureflow-lab`, whose history holds the attacker's workflow from the 2026-11 compromise: never
push its old branches or commits here (they share no history with `main`, so only a force-push could).

### How TextureFlow is wired into WZRD (`~/Documents/GitHub/Gigabrain/VJ/WZRD`)

- **Production endpoint:** this repo's `deploy.py` — app `textureflow`, class `TextureFlow`, method
  `render(args: dict, files: dict[str, bytes]) -> dict` (the four mp4s as bytes + `params` + `timings`),
  `set_warm(minutes)` for show days, RTX PRO 6000, GPU memory snapshot. Contract, CI chain, traps:
  `docs/reference/deploy.md`.
- **The fallback:** `comfyui_app/app.py` — app `wzrd-textureflow`, the original ComfyUI graph served by a
  ComfyUI server on the frozen pins (= this repo's `reference/` + frozen reference tree), still deployed,
  idle; moved here from WZRD's `deploy/textureflow/` on 2026-10-21 and never deployed by CI. WZRD switches
  back with `TEXTUREFLOW_APP=wzrd-textureflow` in its env. Its `download_models` is the only writer of the
  weights volume. Everything about it: `docs/reference/comfyui-app.md`.
- **MCP tools** (`WZRD/wzrd_mcp/tools.py`): `texture_flow(...)` calls
  `modal.Cls.from_name($TEXTUREFLOW_APP or "textureflow", "TextureFlow", environment_name="wzrd")`
  with only the caller-set args (the server's `tflab/spec.yaml` owns the defaults; the tool's own signature
  and arg docs are generated from the deployed app's `spec()`), checks WZRD's daily spend cap first, writes
  `output_video` into WZRD's media library (`~/WZRD/media`) with a render record + an engine-playable
  HAP clip, and the previews to `~/WZRD/media/.wzrd/intermediates/`. `textureflow_warm(minutes)` calls
  `set_warm`. The plain-language account of what every arg *does* visually (traps like "denoise < 1
  without a control input renders black") now lives in `tflab/spec.yaml`'s descriptions; the craft of
  choosing settings is the WZRD skill `wzrd_mcp/skills/textureflow/SKILL.md`; saved looks ("style
  recipes") live in `WZRD/library/recipes/`.
- **Xander's ratings:** WZRD's Studio room stores every render's exact args and his 0–9 score in
  `~/WZRD/media/.wzrd/library.db` (read-only for you; schema in WZRD's `docs/reference/mcp-server.md`,
  "media library"). That is the seed of a preference dataset for quality evals and finetuning data
  (`docs/TODO/research-roadmap.md`).

## Blast radius

**This repo is public: every push publishes.** Keys go in the gitignored `.env` (template `.env.example`, loaded by
`tflab/env.py`), never in code, docs or commit messages. Don't commit IP addresses, tailnet hostnames, tokens, personal
emails or paths outside the repo's own conventions, other people's private infra (Eden's buckets), or rows from
`library.db`; write `<desktop>` for the 3090's address. `gitleaks git .` before a push that touches config or docs.

**Free to run without asking:** lint, local scripts, reading anything (incl. WZRD's code/docs and
`library.db` read-only), and Modal runs that stay small — `run` on any case, `ab` / `parity` on one case
or the quick 2-render suite (never the full suite unasked — rule 9), the GPU `bench` (≈ $2–3), `trace`, a handful of benchmark renders, and
`deploy.py::check` (one small render through the deployed app). Just report what it cost. Committing
to `main` in the shared tree is free (it's the default workflow, rule 4); the production release is a separate step (below).

**Ask Xander first:**
- anything that would plausibly exceed **$5 of GPU time in one task** (long sweeps, > ~100 renders,
  any training run) — say the estimate when you ask;
- **a production release** (`tools/release.sh`, Xander's laptop only): it ships whatever `HEAD` holds,
  including other agents' commits, so check `git log` against the deployed `git_sha` (`deploy.py::check`
  prints it) first. Never put a Modal token into GitHub secrets or a workflow to automate this;
- a bare `modal deploy` or `modal app rollback`, raising `max_containers`, `min_containers > 0`;
- the fallback and WZRD: never deploy, modify or call `wzrd-textureflow` (`comfyui_app/`), never change WZRD's
  `TEXTUREFLOW_APP`, never edit the WZRD repo except a doc pointer when a lab finding changes a WZRD fact, or
  the WZRD-side update an IO-contract change requires (rule 10, no ask needed);
- writing to the `textureflow-models` volume (`comfyui_app/app.py::download_models` owns it; mount it read-only by convention). New
  weights for experiments go into a lab-owned volume named `textureflow-lab-*`.

The lab renders on the **RTX PRO 6000** by default (`lab.py` `GPU`; `parity` on L40S). Modal GPU prices (modal.com/pricing, 2026-10-21, $/h): L4 0.80 · A10 1.10 · L40S 1.95 · A100-40 2.10 ·
H100 3.95 · B200 6.25. A small lab render ≈ 10 s, a 1920² upscaled one ≈ 60 s, a parity case ≈ 2–3 renders,
container start ≈ 13 s.

**Prefer Xander's Linux desktop GPU (RTX 3090, `rednax-beast`) over Modal whenever it's available; fall back to
Modal only when it's off, unreachable, or already fully in use** (Xander, 2026-10-22). It's free, and the code keeps
defaulting to Modal only because the desktop is often off. "In use" = `nvidia-smi` shows another job holding the
GPU, `$TFLAB_STATE/gpu.lock` is held (the job server's worker, `tools/local_batch.py`, another agent's
`tflab.local run`), or the job server reports `busy` / a queue. Never stop or pre-empt someone else's GPU job to free it.
Local renders: `$TFLAB_STATE/venv/bin/python -m tflab.local run --case <name>` or `tools/local_batch.py`
(`docs/reference/local-gpu.md`). Still Modal-only: `lab.py::parity` (the frozen reference tree and its baselines
live there), `ab` (no local baseline slot yet), `deploy.py::*` checks, and any judgement against Modal baselines:
3090 pixels differ from Modal's GPUs, so never compare across them.

## Documentation map

| Doc | Open it when |
|---|---|
| `docs/reference/aesthetics.md` | **before choosing settings / style images / drives for any render Xander will see**, and after he reacts to renders (append his verdicts): his taste as compounding rules (few kin styles, ControlNet ≤ 0.5, ≥ 10 steps at min side > 448, no slop) + the renders he picked |
| `docs/reference/pipeline.md` | changing `tflab/pipeline.py`: what each of the 15 steps does, which vendored node runs it, parity traps, parity history |
| `docs/reference/native.md` | touching `tflab/native/` (the ComfyUI-free denoiser, production's diffusion) or guidance (NAG, arg `nag_scale`), the style-fields knobs (soft borders, tokens blend, style paths; `tflab/fields.py`), the native / ComfyUI path routing, or `tflab/manager.py` (which models a job loads, parallel loading, VRAM budget / eviction): file map, the latent gate `native/slices.py`, the ComfyUI quirks it must reproduce |
| `docs/reference/deploy.md` | touching `deploy.py`, the CI workflow, `tflab/spec.yaml` (the arg spec, `spec()`, the breaking-change rule), draft bundles (`draft` / `finish_from`, `tflab/drafts.py`, 24 h expiry), or anything about how WZRD reaches the production app (contract, snapshot, warmth, rollback) |
| `docs/reference/service.md` | changing `tflab/service.py` or adding a backend: what the render core owns vs what each wrapper adds, `progress` events, `GpuPoisoned` / interrupt semantics |
| `docs/reference/lab.md` | changing `lab.py`, the image, the parity/trace harness, experiment batches (`tflab/exp.py`, `experiments/`), `tools/`, or anything under `vendor/` |
| `vendor/VENDOR.md` | reading, patching or bumping vendored node code: upstream + pinned hash per pack, upstream status (what newer commits bring, why core + controlnet_aux are held), what was pruned, local patches |
| `docs/reference/benchmarks.md` | choosing a GPU, or judging whether a speedup is real: measured speed / cost / VRAM per GPU and per pipeline stage, ComfyUI-vs-native line coverage + component benchmarks |
| `docs/TODO/` | picking up work: `next-steps.md` first (Xander's list and what's now vs deferred: pending release, ComfyUI exit port, sweep); `comfyui-exit.md` (native-PyTorch port plan, phases 1–4, risks to the look), `trainable-graph.md` (its phase 4 as a sprint: gradients through one 16-frame window, Xander builds it next), `local-gpu.md` (RTX 3090 desktop backend, built: WZRD env hookup, lab `ab` on the desktop), `memory-cuts.md` (sprint: pixel-neutral VRAM + host-RAM cuts from a code audit, ranked, with file/line and fix), `research-roadmap.md` (eval harness, speed/quality candidates, joint finetuning; deferred), `explore-batch-01.md` (the 104-render exploratory batch on the 3090, rendered 2026-10-23: outcome, the configs and their sweeps/anchors, waiting for Xander's ratings) |
| `docs/research/00-overview.md` | picking the next experiment or look/speed idea: the live status of every component-upgrade candidate (adopted / rejected / in a batch / open), ranked open work; the numbered files beside it hold the evidence |
| `docs/reference/local-gpu.md` | rendering on Xander's desktop (RTX 3090, no Modal) or touching `tflab/stack.py` (the image's install layers, shared by `lab.py` / `deploy.py` / the local venv), `tflab/local.py`, `tflab/weights.py`, `tools/local_setup.py`, `tools/vram_fit.py`: setup, paths, measured VRAM on 24 GB, the two VRAM fixes it forced; or the **local job server** WZRD calls with `backend="local"` (`tflab/server.py` / `jobstore.py` / `worker.py`, `deploy/local/`, `tests/`): the frozen v1 HTTP contract, cancel / failure semantics, install + sync |
| `docs/reference/comfyui-app.md` | the fallback app `wzrd-textureflow` (`comfyui_app/`): redeploying it, refilling the weights volume, the original contract, input normalisation traps, why the stack was pinned, the two local graph edits, timings |
| `WZRD/docs/reference/textureflow.md` | the WZRD side: how the MCP tools call the endpoint, show-day warmth, switching to the fallback |
| `WZRD/docs/reference/mcp-server.md` | you touch how renders reach WZRD: the MCP hub, media library, render records, spend cap, `library.db` |

## Debugging priors

- **A final-video diff of SSIM ≈ 0.97 is RIFE noise, not your change.** RIFE frame interpolation is
  nondeterministic on GPU (same input → different frames each run). Judge on `first_pass_video`, which
  is pixel-identical between reference and lab when nothing changed.
- **First pass differs from frame N to the end, earlier frames identical:** ComfyUI's VAE decode chunks
  frames by free VRAM (≈ 1.5 GB per 768×448 frame), so whatever else holds VRAM moves the split. Not your
  change; compare renders that saw the same free VRAM (`parity` isolates by default;
  `docs/reference/pipeline.md` traps).
- **First-pass SSIM ≈ 0.96–0.98 after an encode-only change (VHS, codec args) is re-compression noise.**
  Two lossy encodes of near-identical frames differ by ≈ 2–3 LSB per pixel in fine textures, and SSIM
  punishes that. Judge on the mean signed difference per channel (the real colour shift) and the sheet.
- **`KeyError` / missing node or file after a prune:** the trace didn't see it (read by C code, or only
  on an untraced branch). Re-vendor that pack (`tools/vendor.py --only <pack>`), add a case covering the
  branch to `tflab/cases.py`, re-run trace + prune.
- **Production no longer matches the graph's choices** (batch 1, 2026-10-21: ControlNet end 0.6, Nomos
  upscaler, no Yogi embedding; plus step 11b auto levels, `auto_levels` default 1; guidance is NAG since spec 2.0.0
  (`nag_scale` 5 on every step of both passes, cfg 1.0; the graph: cfg 1.5; `docs/reference/native.md`); RIFE ×4 → 32 fps since spec 1.5.0, the graph ×3 → 24; context windows fused `gauss-sigma`, the graph flat, `pipeline.FUSE`, and spaced evenly, `pipeline.WINDOWS`; style borders: `style_softness` 0.2 + `style_blend` tokens since spec 2.1.0, the graph 0.1 + one attention per style). `parity` renders the lab with `pipeline.REFERENCE_EXP` (the graph's values); a new
  deliberate departure goes into that dict too. Known: `parity --only q1` misses at first-pass SSIM 0.981 since
  before batch 1 (deterministic; `docs/reference/pipeline.md` parity history) — compare against that, not 1.0.
- **Graph literal floats matter.** `FPS = 8.000000000000002` etc. are kept on purpose; "cleaning" them
  to `8.0` shifts frame timing and step boundaries and breaks pixel parity.
- **"No valid images" / a silently dropped style:** the Eden loaders only accept lowercase
  png/jpg/jpeg/bmp/webp; `contract.normalize` exists for that. Don't bypass `contract.stage_media`.

## Repo layout

- `tflab/pipeline.py` — **the pipeline**: `boot_comfy()` (ComfyUI loaded in-process as a node library; lab only),
  `node()` (run any node by its graph name), `texture_flow(**args)` (15 numbered steps, graph node ids in
  brackets, per-step seconds in `info["stage_s"]`). The file experiments edit. Leaf steps run `tflab/leaf.py`.
- `tflab/native/` — the diffusion steps 6–12 in plain PyTorch, bit-identical to the ComfyUI nodes; **the default
  since 2026-10-22**, so production never loads ComfyUI (the lab keeps the ComfyUI nodes for `exp={"native": False}`
  and the knobs only they implement); `docs/reference/native.md`.
- `tflab/manager.py` — `ModelManager`: the one registry of resident GPU models. `pipeline.job_needs` decides from
  the args what a job loads; missing models load in parallel from the start of the render; unneeded ones are evicted
  LRU past a VRAM budget. Trap: no load may run while the sampler draws noise (global RNG), hence `wait_all()`.
- `tflab/service.py` — **the render core** every backend wraps: `Renderer` (`boot`, `warmup`,
  `render(args, files, *, progress)` → the exact response dict WZRD reads, `interrupt`), `GpuPoisoned`,
  `link_weights`. Render logic belongs here, never in `deploy.py` / `lab.py` (those are Modal plumbing only).
- `tflab/spec.yaml` — **the arg contract**: every arg's type, default, range, choices and agent-facing
  description, plus a model summary and a semver `version`. `resolve_args` validates against it;
  `deploy.py::spec()` serves it, and WZRD builds its `texture_flow` tool from it. Change it under the
  breaking-change rule (load-bearing rule 8); `uv run tools/spec_check.py` after every edit.
- `tflab/drafts.py` — draft bundles (draft → pick → finish): `save` / `load` a render's first-pass latent + inputs
  under `<draft_dir>/<request_id>/`, the finish-arg rules, `sweep` (24 h). Plain files: Modal volume or local disk.
- `tflab/contract.py` — `load_spec()`, `resolve_args` (spec.yaml defaults + validation), media
  fetch/normalise, `inject` (api.yaml graph mapping, reference path only). Behaviour of the seeded args
  must stay identical to `comfyui_app/app.py`.
- `tflab/cases.py` — named test cases built from `test_inputs/`: `smoke`, the production arg matrix,
  `QUICK` (2 show-like cases from Xander's `test_inputs/style_images/` + `animations/`, juggernaut, upscale off — what `ab` and default `parity` render: q1 colour-region style masks + Canny + img2img from a GIF, q2 Scribble + 5 styles in moving stripes), `PARITY_FULL` (14), `bench_hd_15s`, the trace set.
- `tflab/stack.py` — the image's install layers (apt list, uv, the 3 install steps), read by `lab.py`, `deploy.py` and
  `tools/local_setup.py`. `tflab/local.py` + `tflab/weights.py` — the desktop backend (paths, GPU lock, CLI; weights
  fetch + sha256 verify). `tflab/server.py` + `jobstore.py` + `worker.py` — the desktop's job server (WZRD's
  `backend="local"`; systemd unit + install in `deploy/local/`, fake-renderer tests in `tests/`); `docs/reference/local-gpu.md`.
- `tflab/compare.py` — video decode + SSIM/PSNR/max-abs + the comparison sheet.
- `lab.py` — Modal app `textureflow-lab`: the image, class `Lab` (`render`, `render_ref`, `parity`, `touched`), entrypoints.
- `tflab/exp.py` + `experiments/` — lab-only experiment knobs (`texture_flow(exp=)`, unset = production) and batch
  plans; `lab.py::batch` renders them, `tools/batch_review.py` builds the review page (`docs/reference/lab.md`).
- `tools/look.py` — **how an agent looks at a render: one video → one contact-sheet image** (+ a stats line: brightness,
  black share, motion, jerk, loop seam). `uv run tools/look.py <video> [--frames N | --fps F] [--size 384] [--start/--end]
  [--cols]`, then Read the printed path; from Python `look(video, frames=, fps=, size=)`. One video per image, ≤ ~12
  frames (Xander: don't overload attention with many videos at once); `--fps 8 --frames 8` = 8 rendered frames in a row
  (motion, beat sync). `tools/frames.py`: several videos side by side, `--grid` one frame from each of many files.
  `tools/make_drive.py`: procedural, perfectly looping (optionally BPM-synced) driving clips for control_input /
  diffusion_mask at the pipeline's 8 fps.
- `tools/batch_review.py` + `batch_review.html` + `review_server.py` — **the review UI, Xander's standard way to judge
  renders; reuse it for any comparison he has to look at** (he asked to keep it): auto-playing grid, full-screen
  viewer (flip videos on one frozen frame, zoom, lossless stills), 1–5 ratings that re-sort live, render seconds vs
  today, a seconds-vs-rating chart, feedback autosaved to disk. Input contract: `docs/reference/lab.md` "Experiment
  batches" (reusing the review UI).
- `deploy.py` — **production**: Modal app `textureflow` (same heavy image layers as `lab.py`, code baked in),
  a thin wrapper around `tflab/service.py` (snapshot, cold-start timings, outputs volume, warmth).
  `tools/release.sh` releases it from the laptop; `.github/workflows/lint.yml` only lints.
- `comfyui_app/` — **the fallback**, Modal app `wzrd-textureflow`: the original ComfyUI-graph endpoint with its
  own frozen `workflow/`, `constraints.txt`, `requirements.lock` (reads the root `models.json` and
  `test_inputs/`). Not touched by CI; `docs/reference/comfyui-app.md`.
- `vendor/ComfyUI/` — ComfyUI core + the 8 node packs the pipeline calls, pruned to the files a render
  touches (480k → 215k Python lines). Plain files: edit freely, every edit is a normal diff. Copied into
  the container at start, so it must stay a valid ComfyUI tree.
- `reference/` — the original graph (`workflow_api.json`; `workflow.json` is its ComfyUI-UI twin), its
  parameter surface `api.yaml` (the frozen node mapping `inject` writes args through; no longer the live
  arg contract — that is `tflab/spec.yaml`) and `snapshot.json` (upstream hashes of the frozen reference).
- `tools/vendor.py`, `tools/prune.py` — rebuild `vendor/` from upstream; cut it down from a trace manifest.
  `tools/spec_check.py` — GPU-free: spec.yaml well-formed and in agreement with api.yaml.
  `tools/local_batch.py` — render a folder of config JSONs on the local GPU into one flat folder (mp4 + json each; resumable, `--budget-h`, `--dry-run`).
  `tools/q1_parity.py` — named parity variants + side-by-side videos (the VAE-chunking bisect).
- `native/` — lab-only Modal app `textureflow-lab-native` (CI never deploys it): ComfyUI-exit probes
  (line coverage, boot breakdown, ComfyUI-vs-native component benchmarks; `slices.py` = the native
  denoiser's latent gate); `docs/reference/lab.md`.
- `models.json` — every weight on the volume (ComfyUI-relative path, URL, sha256).
  `requirements.lock` + `constraints.txt` — the exact Python stack, shared with production.
- `test_inputs/` — style images, control/mask inputs, and `reference/` (Eden's 2026-03 renders).
  `results/` — gitignored outputs of every run.

## Load-bearing rules

1. **Parity is the gate for refactors; `ab` is the loop for experiments.** A behaviour-neutral change (cleanup, pruning, a speedup that
   shouldn't change pixels) must keep `first_pass_video` pixel-identical in `lab.py::parity`. A change
   meant to alter output is an experiment: report what moved (seconds per stage, quality evidence, a
   sheet) instead.
2. **Never edit the frozen reference** (`/root/ComfyUI-ref`, built from `reference/snapshot.json`) or
   `reference/`. They are the fixed point every experiment is measured against.
3. **Record every vendored-code patch** in `vendor/VENDOR.md` (file, what, why, commit) — that list is
   what a re-vendor at a newer upstream hash has to re-apply.
4. **Always work directly on `main`, in the shared tree, unless Xander says otherwise — no new branch or
   worktree.** Several agents work there at once (on this desktop and on other machines that push to `main`);
   that is the default workflow and it avoids merge conflicts. A branch is only for work Xander asks to keep out
   of `main`; merge or delete it when the task ends. **Leverage each other's work:** before starting and between
   steps, `git pull --rebase` and skim `git log` / `git status` for what others just landed or have in flight,
   then build on it (reuse a new helper, case, tool or measurement instead of writing your own; adapt to a changed
   signature instead of working around it) and don't redo or undo it. Commit after each meaningful step, then
   pull + push so the others build on it too (a push deploys nothing; the release is `tools/release.sh`: Blast radius). Stage your own files by path,
   never `git add -A`, never reset/stash/clean others' work; if their uncommitted edits block a `pull --rebase`,
   commit yours first and retry later rather than stashing theirs. An experiment's result goes into its commit
   message and the roadmap.
5. **Keep the image's heavy layers step-for-step identical** across `lab.py`, `deploy.py` and
   `comfyui_app/app.py` unless the experiment *is* a stack change — Modal reuses the cached layers; a changed
   layer costs a multi-minute rebuild.
6. `uv` for Python, `ruff check .` for lint (`vendor/` excluded).
7. **Always select the `wzrd` Modal environment explicitly — it is not Xander's default** (his `aixander`
   profile defaults to `gigabrain`). Every `modal` CLI call gets `--env wzrd` (or a `MODAL_ENVIRONMENT=wzrd`
   prefix; an `export` doesn't survive between agent shell calls); every `*.from_name(...)` in local code
   gets `environment_name="wzrd"`. Never run `modal config set-environment` — it changes his default for
   every other project. Without the env, lookups of the weights volume and the deployed app fail, and a
   deploy would land in the wrong environment.
8. **Breaking-change rule for `tflab/spec.yaml`** (WZRD's agents and saved recipes send these arg names):
   adding an arg or choice is free (minor `version` bump); renaming or removing one keeps an alias or
   ignore-with-warning in `contract.resolve_args` for at least one release, plus a major `version` bump;
   changing what an arg means updates its `description` in the same commit. Never write a default or range
   into a description. Details: `docs/reference/deploy.md` "The arg spec".
9. **Size the check to the change. Minor or narrow edits get one fast render:** `lab.py::ab --only q1
   --label <name>` (one case, ≈ 28 s, vs its stored baseline; `--only q2` when the edit only shows on q2's
   branch: Scribble, animated style mapping, > 3 styles). That covers an ffmpeg/codec arg, one pack bump on a leaf
   step (encode, RIFE, masks), a one-line fix, a log or flag change. Run the quick 2-render suite (plain
   `lab.py::ab` / `lab.py::parity`) only for changes to the diffusion steps (sampling, conditioning,
   models, VAE) or input handling, or when the single render shows something unexplained.
   **Never run the full suite** (`--suite full`, the 14-case `PARITY_FULL`, `--repeat`) unless Xander
   explicitly asks for it in this task. If a change touches a branch only the full suite covers, say so
   in your summary and offer the full run instead of starting it.
10. **An IO-contract change updates WZRD in the same task.** "IO contract" means a `tflab/spec.yaml` arg or
    choice added, renamed, removed or changed in meaning; a new output or response field; a new call flow such as
    draft → finish. Bring WZRD's MCP surface up to date in the WZRD repo (`~/Documents/GitHub/Gigabrain/VJ/WZRD`):
    - `wzrd_mcp/tools.py`: its hand-written logic, not the `spec()`-generated signature, e.g. required-arg checks,
      render records, Studio actions;
    - the craft skill `wzrd_mcp/skills/textureflow/SKILL.md`;
    - the docs that describe the contract.

    Follow WZRD's own `CLAUDE.md`, stage your files by path, commit, don't push. If it is too large for the task,
    write the hand-off into the plan's "WZRD side" section and say so in your summary. Xander, 2026-10-22: "always
    update the WZRD mcp surface / skills whenever there's changes in the IO contract".

## Definition of done

- `uv run ruff check .` clean.
- Experiment: `lab.py::ab --label <name>` vs the baselines (`--only q1` for a minor edit, rule 9), with its table (render seconds vs baseline,
  biggest stage moves, first-pass SSIM) and the `overview.png` path in your summary.
- Behaviour-neutral change (refactor, prune, re-vendor): `lab.py::parity` green — first pass
  pixel-identical vs the frozen reference, on the quick suite (`--only q1` for a minor edit, rule 9). If it touches input handling or a branch
  the quick suite doesn't cover (Depth / LineArt / OpenPose / `none`, diffusion masks, latent upscale, ESRGAN, other checkpoints),
  flag that and offer `--suite full` — don't run it unasked (rule 9).
- Experiment: the numbers (per-stage seconds from `info["stage_s"]`, quality comparison), the GPU cost
  spent, and the commit.
- Doc pass: durable findings into `docs/reference/`, the plan in `docs/TODO/` updated.
- IO contract changed (spec arg, output, call flow): WZRD's MCP surface + textureflow skill updated (rule 10).

## Invariants

- Two ComfyUI trees per container: `/root/ComfyUI` (lab, copied from the `vendor/` mount at start, ≈ 1 s)
  and `/root/ComfyUI-ref` (frozen, baked into the image). Both get the weights volume symlinked in
  (`link_weights`). The reference renders through a ComfyUI server subprocess on port 8188 in the same
  container, so both sides share one GPU and one seed (parity forces seed 1234).
- `texture_flow()` takes resolved args only; `contract.resolve_args` applies spec.yaml's defaults and
  validates. Media args are http(s) URLs or keys into `files` (bytes), exactly like production.
- `HF_HUB_OFFLINE=1`: every weight (incl. preprocessor annotators, RIFE) comes from the volume; a missing
  one fails loudly instead of downloading.

## Commands

Modal auth: the `aixander` workspace profile (`uv run modal profile current`), whose default env is
`gigabrain` — so **every call passes `--env wzrd`** (rule 7).

```bash
uv sync                                                          # local env: modal + pyyaml + ruff
cp .env.example .env                                             # optional CIVITAI_TOKEN / HF_TOKEN (gitignored; tflab/env.py loads it). Never commit a key
uv run modal run --env wzrd lab.py::run --case smoke             # one render → results/run/smoke/ (4 mp4s + result.json with stage_s)
uv run modal run --env wzrd lab.py::run --case pose_person --gpu H100   # any case in tflab/cases.py, any Modal GPU
uv run modal run --env wzrd lab.py::ab --label <what-changed>   # THE fast loop: quick suite (2 renders) on the lab only vs stored baselines → results/ab/<stamp>/overview.png
uv run modal run --env wzrd lab.py::ab --only q1 --label <what> # minor edit: ONE render vs its baseline (rule 9)
uv run modal run --env wzrd lab.py::ab --save                    # re-baseline every case (after merging a change you want to measure from)
uv run modal run --env wzrd lab.py::parity                       # quick suite, frozen reference vs lab (refactor gate: proves pixel parity)
uv run modal run --env wzrd lab.py::parity --suite full --repeat # all 14 cases + lab-vs-lab noise (≈ 15 min, ≈ $1) — ONLY when Xander explicitly asks (rule 9)
uv run modal run --env wzrd lab.py::versus                       # showcase: original ComfyUI graph (H100) vs lab (RTX PRO 6000), quick suite back to back → results/versus/<stamp>/ sbs.mp4 + summary.md
uv run modal run --env wzrd lab.py::bench --gpus L40S,H100       # tabulate speed / $ / VRAM per GPU on the 15 s HD case → results/bench/
uv run modal run --env wzrd lab.py::trace                        # file-access trace of every case → results/trace/touched.json
uv run modal run --env wzrd lab.py::rife_bench                   # RIFE alone at 1920 px, per dtype/batch/compile config → results/rife_bench/
uv run modal run --env wzrd lab.py::batch --stamp <S> --plan plan2 [--only Q8/]  # experiment batch (experiments/<plan>.py) → results/batch/<S>/, resumable; then tools/batch_review.py results/batch/<S>
uv run tools/batch_review.py results/batch/<S> && uv run tools/review_server.py   # review page → http://127.0.0.1:8931/<S>/review.html (Range + feedback autosave)
tools/release.sh                                                  # production release from the laptop: lint → smoke → deploy → check → rollback on failure (ask first)
uv run tools/spec_check.py                                        # GPU-free: spec.yaml well-formed + agrees with api.yaml
uv run modal run --env wzrd deploy.py::show_spec                 # this checkout's spec() in an ephemeral app (CPU only)
uv run modal run --env wzrd deploy.py::check                     # one small render through the deployed app (WZRD's call path)
uv run modal run --env wzrd lab.py::draft_finish                 # draft → finish gate: full vs draft + finish of q1-HD on one container (3 renders) → results/draft_finish/
uv run modal run --env wzrd deploy.py::draft_check               # this checkout (ephemeral): draft, finish on another container via the volume, sweep
uv run modal run --env wzrd deploy.py::progress_check            # this checkout (ephemeral): progress_key → Dict textureflow-progress, live
uv run modal run --env wzrd deploy.py::vs_deployed               # before merging a deploy.py/service change: this checkout (ephemeral) vs deployed, first pass must match
uv run modal app rollback textureflow --env wzrd                 # previous production version (ask first)
uv run tools/vendor.py [--only <pack>]                           # re-vendor from upstream at the pinned hashes
uv run tools/prune.py results/trace/touched.json                 # prune vendor/ to what the trace touched
```

From Python (another script or notebook): `modal.Cls.from_name` only works for deployed apps, so import
it instead — `from lab import app, Lab` and call `Lab().render.remote(args, files)` inside `with app.run():`.

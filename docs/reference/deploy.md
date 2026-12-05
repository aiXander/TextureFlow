# Production deploy (`deploy.py`, `tools/release.sh`)

How `main` of this repo becomes what WZRD renders with.

## The chain

| Piece | Role |
|---|---|
| `deploy.py` | Modal app **`textureflow`** (env `wzrd`): class `TextureFlow` (`render(args, files, progress_key=None)`), `set_warm(minutes)`, `cool_down()`, `spec()` (the arg contract, [below](#the-arg-spec-tflabspecyaml--spec)), `sweep_outputs()` (hourly cron: nothing on the outputs volume outlives 24 h, [below](#draft-bundles-draft--finish_from)), entrypoints `::check`, `::warm`, `::vs_deployed`, `::show_spec`, `::draft_check` and `::progress_check`. The production endpoint: Modal plumbing only, the render itself is `tflab/service.py`'s `Renderer` ([service.md](service.md)). |
| `tools/release.sh` | The production release, run on Xander's laptop with his own Modal login: refuses uncommitted or untracked changes in what the image contains (`deploy.py`, `tflab/`, `vendor/`, `reference/`, the lock/constraints, `pyproject.toml`/`uv.lock`; `modal deploy` bakes the working tree, not `HEAD`) → `ruff` → **gate** `lab.py::run --case smoke` (this commit, ephemeral lab app) → `modal deploy deploy.py` → `deploy.py::check` against the deployed app (asserts `spec()` = this commit's spec.yaml, then one render) → `modal app rollback textureflow` if the check fails. |
| `.github/workflows/lint.yml` | `ruff` on every push and PR. Holds no secrets, by design (below). |
| WZRD `wzrd_mcp/tools.py::_tf_target` | `TEXTUREFLOW_APP` default **`textureflow`**, env `WZRD_MODAL_ENV` default `wzrd`. `texture_flow` calls `modal.Cls.from_name(app, "TextureFlow").render.spawn`, `textureflow_warm` calls `set_warm`. Lookups by name always hit the latest deployed version: no WZRD change per release. The tool's own args are generated from `spec()` (WZRD `wzrd_mcp/tf_spec.py`). |
| `comfyui_app/app.py` (app `wzrd-textureflow`) | The old endpoint: the original ComfyUI graph on the frozen pins (= this repo's frozen reference). Stays deployed and idle as the fallback: `TEXTUREFLOW_APP=wzrd-textureflow` in WZRD's env switches back without any deploy. Not in CI's paths; moved here from WZRD 2026-10-21 — [comfyui-app.md](comfyui-app.md). |

So **a push to `main` deploys nothing**; the release is `tools/release.sh` and needs Xander's go-ahead. It ships whatever `HEAD` holds, other agents' commits included.

**Why not CI:** a Modal token cannot be limited to one environment, so the token CI needed could read every Secret in the workspace, other projects' included. It was stolen from this repo's Actions secrets in the November 2026 GitHub compromise, and the attacker's push triggered a production deploy. Never put a Modal token back into GitHub; automatic deploys would need a separate Modal workspace for WZRD first.

## What the app is

- **Same contract as the old app** (WZRD reads exactly these): `outputs` = `{output_video, first_pass_video, control_signal_preview, mapping_motion_preview}` → `{filename, bytes, mime}`; `params` (resolved args incl. the drawn `seed`); `request_id`; `timings` = `prep_s, queue_s, render_s, total_s, cold_start, boot_s, restore_s` (WZRD bills `total_s` + `restore_s` on cold starts at `_TF_USD_PER_S`). Plus `info` (the pipeline's `stage_s`, sizes, `app`, `gpu`, `peak_vram_gb`, `attention`; WZRD doesn't read it). The dict is built by `Renderer.render`; `TextureFlow.render` adds the three cold-start timings and writes the outputs volume (that write is counted in `total_s`, as it always was). Validation errors are `ValueError` from `contract.resolve_args` (against `tflab/spec.yaml`), before any GPU work.
- **Runs `tflab/pipeline.py` in-process**, not a ComfyUI server: the lab's code exactly. Since ComfyUI-exit phase 3 (2026-10-22) the diffusion runs `tflab/native` and **ComfyUI is never loaded** (`Renderer(comfy=False)`, the default; the vendored tree is still baked in for the preprocessors, `rife_arch`, the tokenizer files and the weights' ComfyUI-relative paths). `deploy.py::vs_deployed` on that change: this checkout boots + warms up in 10.9 s vs 15.2 s deployed, small render 1.45 vs 2.48 s, no ComfyUI module imported. Checked at first deploy (ComfyUI path): deployed `q1`/`q2` first passes pixel-identical to the lab's `ab` baselines on the same GPU type.
- **Image:** the heavy layers are step-for-step `lab.py`'s (cached), then `vendor/ComfyUI` baked to `/root/ComfyUI` (copy, so packs can write next to themselves and a deploy freezes its code), `reference/` (api.yaml, for the `CONTROLNETS` boot assert) and `tflab` (incl. `spec.yaml`: `add_local_python_source` skips non-`.py` files unless `ignore=` is overridden, as both apps do). No frozen reference tree (that's lab-only).
- **GPU memory snapshot:** `start` (snap=True) boots the `Renderer` and runs a 320² warm-up render (it loads the native weights into `pipeline._CACHE`), so a restore has every model resident; `restored` (snap=False) reseeds `random` (the RNG state is in the snapshot) and relinks weights. The first container after a deploy takes the snapshot (≈ 20 s boot + warm-up); CI's `::check` is that first call, so real renders after a deploy restore fast.
- **Volumes:** `textureflow-models` mounted **read-only** (`comfyui_app/app.py::download_models` is its only writer), `textureflow-outputs` (each render's mp4s + `params.json` under `<request_id>/`, shared with the fallback app, and draft bundles under `drafts/<request_id>/`; **everything deleted 24 h after it was written**, Xander 2026-10-22: the volume must never keep renders forever, he downloads the keepers; WZRD already saves every output locally, [below](#draft-bundles-draft--finish_from)).
- **`info.container`** = `MODAL_TASK_ID` of the container that rendered (since spec 2.2.0's branch): debugging, and the draft check's proof that a finish ran elsewhere.
- **Warmth:** `set_warm` keeps `min_containers=1` until a deadline in Dict `textureflow-app-warm`, `cool_down` resets it. A deploy resets autoscaling to zero; `::check` re-applies a still-running warm window, so a show-day push doesn't cool the GPU.
- `max_containers=3`, one render per container, `scaledown_window=300`, RTX PRO 6000.
- **Live progress (`progress_key`, 2026-10-24, for WZRD's render queue):** `render.spawn` is opaque, so a caller that
  passes `progress_key=<its own unique key>` can poll Modal Dict **`textureflow-progress`** (env `wzrd`) at that key.
  Entries (each with `t`, epoch s; the latest replaces the previous): `{stage: "started", cold_start, container}` →
  the `Renderer`'s progress events `{stage, step, total}` (a finished step's name with `step`/`total` null, or a tick
  of a running one: `KSampler` i/n in both sampling passes, `esrgan` and `rife` i/n over frames) → `saving` (outputs
  volume write) → `done` (+ `request_id`) or `failed` (+ `error`). Same-stage updates ≥ `PROGRESS_EVERY_S` (1 s) apart,
  stage changes always sent; a daemon thread writes (latest wins), so the Dict never slows the render and a failed
  write never fails it. The caller deletes its key when done (or leaves it: one small entry per render). Clients
  check `spec()["capabilities"]` for `"progress_dict"` before passing the kwarg: an older deploy or the fallback
  app rejects unknown kwargs. The response is unchanged with or without it. Checked 2026-10-24 with
  `::progress_check` (ephemeral): 7 distinct entries seen polling at 0.25 s on a 4 s 640×360 render (23 s wall incl.
  a cold boot), final `done`, same response shape as without a key, a bad arg ends `failed`; `::vs_deployed` same
  keys, first pass pixel-identical.

## The arg spec (`tflab/spec.yaml`) + `spec()`

**The endpoint owns its input spec.** `tflab/spec.yaml` is the live contract: per arg its type, default,
min/max/step, choices (+ `choice_notes`), min/max items, required, a UI `label` and an **agent-facing
`description`** (what it does visually, traps — never a default or range: clients render those from the
structured fields), plus a model-level `summary` and a semver `version`. `contract.resolve_args` validates
every production and lab render against it (`contract.load_spec()`; `Renderer.boot` loads it).
`reference/api.yaml` stays frozen and is now only the reference graph's mapping: the lab's parity path
resolves args with spec.yaml too and injects them through api.yaml's `comfyui` blocks (`self.api` in
`lab.py`; args api.yaml doesn't know never reach the frozen graph).

- **`spec()`** — a CPU function on the deployed app (debian-slim + pyyaml, the file baked in at deploy):
  `{app, git_sha, spec, capabilities}` (`capabilities`: optional features beyond the v1 render contract, today
  `["progress_dict"]`; added 2026-10-24, so a deploy without it has none). Part of the deployed code, so it matches what's running, even after a rollback.
  `git_sha` = local `git rev-parse HEAD` (`GITHUB_SHA` wins if set) (an uncommitted tree reports its HEAD).
  `::check` asserts its shape and that it equals the checkout's spec.yaml; `::show_spec` runs it ephemerally.
- **The client:** WZRD's hub builds `texture_flow` from it at start (cache of the last `spec()` reply under
  `~/WZRD/media/.wzrd/textureflow_spec/<app>.json`, else a committed snapshot `wzrd_mcp/textureflow_spec.json`;
  refreshed in the background, used from the next hub start). The fallback `wzrd-textureflow` has no
  `spec()`: WZRD falls back to the snapshot. Refresh WZRD's snapshot after a spec change:
  `uv run python -m wzrd_mcp.tf_spec --snapshot` in WZRD.
- **`tools/spec_check.py`** (GPU-free): spec.yaml is well-formed and agrees with api.yaml on every shared
  param's type/default/range/choices/required; spec-only args are listed in its `SPEC_ONLY`, deliberate
  drift in `ALLOWED_DRIFT` (with the reason); `preprocessor1` choices = `pipeline.CONTROLNETS` = api.yaml's
  remap; `output_codec` choices = `contract.OUTPUT_CODECS`. Seeded 2026-10-21: 21 args (api.yaml's 20 +
  `output_codec`, formerly `EXTRA_PARAMS`); the old and new resolver gave identical values, key order and
  error text on all 115 case/matrix/reject arg sets.

**Breaking-change rule** (WZRD's agents and saved style recipes send these arg names):
- **Adding an arg** (or a choice) is free: minor `version` bump.
- **Renaming or removing an arg** keeps an alias or ignore-with-warning in `contract.resolve_args` for at
  least one release (`contract.REMOVED_ARGS`; 2.0.0 removed `cfg` / `cfg_fraction` / `upscale_cfg` for NAG's `nag_scale`, and `width` / `height`, which
  `contract._legacy_size` translates into an output size; `tools/spec_check.py` accepts `contract.LEGACY_SIZE_ARGS`
  missing from the spec), plus a **major** `version` bump. (WZRD rebuilds its tool from the new spec only on its
  next hub start, so a running hub still sends the old name; saved recipes keep old names until re-saved —
  WZRD drops those with a warning.)
- **Changing what an arg means** updates its `description` in the same commit.
- Defaults/ranges change in spec.yaml only; api.yaml never moves (record the drift in `spec_check.py`).

## Draft bundles (`draft` + `finish_from`)

Draft → pick → finish (spec 2.2.0; pipeline side: [pipeline.md](pipeline.md) "Draft and finish"; decisions and the
WZRD hand-off: [../TODO/draft-pick-finish.md](../TODO/draft-pick-finish.md)).

- **Every native render saves a bundle** (`Renderer(draft_dir=DRAFTS)`, `DRAFTS = /outputs/drafts`), draft or
  full, so any render of the last 24 h can be finished or re-finished. Format and rules: `tflab/drafts.py`'s
  docstring (folder `<request_id>/` = `meta.json` + `latent.safetensors` fp32 + `inputs/` + `previews/`;
  `meta.json` written last). Size: the latent is frames × 4 × h/8 × w/8 × 4 B (≈ 4 MB for 6 s at 768×432), plus
  the staged inputs. The warm-up render saves none (`keep_draft=False`).
- **The response:** `info.draft = {id, expires_at, bytes, save_s}` (the bundle that can finish this render; on a
  finish: its source draft's `{id, expires_at}`), `info.finished_from` + `info.finish_warnings` on a finish,
  `info.stage` (`full` | `draft` | `finish`). Top-level keys unchanged; the id is the existing `request_id`.
- **A finish** is `render({"finish_from": <request_id>, ...finish-time args}, {})`: `TextureFlow.render` calls
  `outputs_vol.reload()` first (the draft was most likely written by another container; Modal volumes only show
  another container's commit after a reload), and the existing `outputs_vol.commit()` after each render also
  commits its bundle. Bad requests are `ValueError` before GPU work (unknown / expired id, schema, a first-pass arg
  changed, the first-pass size moved).
- **Expiry (the whole volume):** `sweep_outputs` (`schedule=modal.Period(hours=1)`, CPU image + the `tflab`
  sources) deletes every `/outputs/<request_id>/` render folder whose newest file is older than 24 h
  (`drafts.sweep_outputs`, by mtime, so the fallback app's folders too) and every bundle past `expires_epoch`
  plus half-written ones (`drafts.sweep`); `drafts.load` refuses an expired bundle even if the sweep hasn't run.
  `--dry-run` lists without deleting: `modal run --env wzrd deploy.py::sweep_outputs --dry-run` (ephemeral, CPU). Schedules only run on the deployed app. Cost: Modal volumes $0.09/GiB-month, first 1 TiB
  free (modal.com/pricing, 2026-10-22).
- **Commit stamp:** the image gets `TEXTUREFLOW_GIT_SHA` (`_git_sha()`, as `spec_image` does); bundles record it and
  a finish from another commit warns instead of refusing.
- **Checked** 2026-10-22 with `deploy.py::draft_check` (ephemeral app, this checkout): draft (1280×720 output,
  density 0.15 → 512×288 first pass, render 1.9 s) on one container, its finish on another (`with_options` gives a
  second container pool; render 6.5 s), first pass pixel-identical across the two, bundle 0.9 MB, unknown id
  refused, the sweep ran on Modal.

## Traps

- **Modal env:** the `aixander` profile defaults to env `gigabrain`. Every CLI call passes `--env wzrd`, every lookup `environment_name="wzrd"` (`tools/release.sh` also sets `MODAL_ENVIRONMENT=wzrd`).
- **A deploy restarts nothing in flight:** running renders finish on the old version; new calls get the new one.
- **The release's `::check` can hit an old-version container.** A container of the previous version still inside its
  `scaledown_window` (300 s) may answer the check (seen 2026-10-21: `cold_start: false`, 5.7 s wall), so a
  green check doesn't prove the new code renders. After a deploy that changes the render path, confirm with
  `deploy.py::vs_deployed` once old containers are gone (the new version reports `info.gpu`; a fresh container
  has `cold_start: true`). A durable fix would stamp the commit into the image and have `::check` assert it.
- **Rollback** (`uv run modal app rollback textureflow --env wzrd [vN]`) redeploys a previous version — the code on `main` stays as is, so fix forward on `main` afterwards or the next release redeploys the bad code.
- `deploy.py` duplicates `lab.py`'s heavy image layers on purpose (importing `lab.py` would pull in its app and frozen reference); change both together. Everything else they share lives in `tflab/service.py`.
- **A broken CUDA context** (`GpuPoisoned` from the core) makes the container stop taking inputs and re-raises the original `RuntimeError`; CUDA OOM doesn't (the container stays usable).
- **Before merging a change to `deploy.py` or `tflab/service.py`:** `deploy.py::vs_deployed` renders a case through this checkout's `TextureFlow` (ephemeral app, no snapshot) and the deployed app, and fails unless the response keys match and the first pass is pixel-identical. 2026-10-21 (render-core refactor): identical.

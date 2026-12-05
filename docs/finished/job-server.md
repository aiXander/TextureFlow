# TextureFlow job server on the desktop (RTX 3090)

**Status: spec only, nothing built (2026-10-21).** Phases 3 (job server) and 5 (track `main`) of
[local-gpu.md](local-gpu.md), the umbrella plan, which also holds the hardware, env and WZRD-client
design and Xander's binding decisions. This file is the one home for the server's design. The
**client contract below is frozen**: the WZRD client is built against it (WZRD `8c9f260`).

**Depends on:**
- phase 1 (local env, weights, a configurable `COMFY` root, `tflab/local.py`): **built 2026-10-22** — `tflab/local.py` has
  `STATE` / `WEIGHTS` / `COMFY`, `gpu_lock()`, `prepare_tree()`, `renderer()`; the venv is `tools/local_setup.py`
  ([../reference/local-gpu.md](../reference/local-gpu.md)). The worker reuses those instead of re-implementing them;
- phase 2 (`tflab/service.py::Renderer`, merged and live:
  [../reference/service.md](../reference/service.md)).

Steps 1–4 below need neither the desktop nor phase 1 (phase 2 is in, so step 4 is unblocked).

**Binding decisions (local-gpu.md, bottom):**
- The caller picks the backend; the server never routes or falls back.
- The desktop is usually off: never assume it is reachable, never block other work on it.
- 23.5 GB VRAM budget.
- Local renders the full spec.yaml range (`tflab/spec.yaml`).
- The desktop also runs lab A/B later (phase 6).

## Client contract (v1, frozen)

**Local TextureFlow job server — wire contract v1 (FROZEN: the WZRD client is built against it)**

Base URL `TEXTUREFLOW_LOCAL_URL` (e.g. `http://<desktop>.<tailnet>.ts.net:8790`). Every request sends
`Authorization: Bearer <TEXTUREFLOW_LOCAL_TOKEN>`; a missing/wrong token → 401 `{"error": "unauthorized"}`.
All JSON. Errors are always `{"error": "<text>"}` with a non-2xx status.

| Method + path | Request | Response |
|---|---|---|
| `GET /v1/health` | — | 200 `{"ok": true, "gpu": "NVIDIA GeForce RTX 3090", "busy": bool, "queue": int, "worker": "ready" \| "booting" \| "down", "commit": "<git sha>", "vram_free_gb": float}` |
| `POST /v1/render` | `multipart/form-data`: one part named `args` (`application/json`, the caller-set args dict, exactly what Modal's `render(args, files)` gets); one part per `files` entry, part name `file`, part **filename = the `files` key** (bytes) | 200 `{"job_id": str, "queue_position": int}` (0 = rendering next/now). 400 `{"error": ...}` = validation (`contract.resolve_args` ValueError text, same message Modal raises) — nothing queued |
| `GET /v1/jobs/{job_id}?wait=<seconds>` | `wait` optional (0–60): long-poll, return early when `state` or `stage` changes | 200 `{"job_id", "state": "queued" \| "running" \| "done" \| "error" \| "cancelled", "stage": str \| null, "step": int \| null, "total": int \| null, "queue_position": int \| null, "error": str \| null}`; 404 unknown job |
| `GET /v1/jobs/{job_id}/result` | — | 200 when `done`: the **exact Modal `render` response dict** (`request_id`, `params` incl. `seed`, `info`, `timings`) except each `outputs[name]` is `{"filename", "mime", "url": "/v1/jobs/{job_id}/files/{name}"}` instead of `bytes`. 409 `{"error": "not done", "state": ...}` otherwise |
| `GET /v1/jobs/{job_id}/files/{name}` | `name` ∈ `output_video`, `first_pass_video`, `control_signal_preview`, `mapping_motion_preview` | 200 the file bytes (`Content-Type` = its mime) |
| `POST /v1/jobs/{job_id}/cancel` | — | 200 `{"job_id", "state"}` (queued → `cancelled` at once; running → `cancelled` once the worker stops) |

`timings` in the result: `prep_s, queue_s` (real wait in the local queue), `render_s, total_s,
cold_start` (first render since the worker booted), `boot_s`, `restore_s` (always `null` locally).
`info` includes `"app": "textureflow-local"` and `"gpu": <device name>`. A client rebuilds Modal's
exact dict by downloading each `url` into `bytes`.

### Server-side detail (additive; changes no endpoint, field, status code or meaning above)

- **`queue_position`:**
  - a queued job gets the number of queued jobs ahead of it (the running job is not counted);
  - a running job gets 0;
  - a finished job gets `null`.
- **`ok`** is always `true` while the server answers; worker trouble shows in `worker`. `gpu` and
  `vram_free_gb` come from NVML in the API process (`pynvml`, in the lock), so health answers while the
  worker boots or is down. `commit` = `git rev-parse HEAD` of the service checkout at server start.
- **Cancel:**
  - running → the 200 says `"state": "running"`; the job ends `cancelled` even if it finishes in the
    meantime (its outputs are discarded);
  - a finished job → 200 with its unchanged state (idempotent);
  - unknown job → 404.
- **Files:** an unknown name, an expired file or an unknown job → 404, a job that isn't done → 409, both with
  `{"error"}`. Each part's filename is kept verbatim as the `files` key. On disk it gets a safe name
  (`inputs/<n>`), with a key→path map in the DB. Duplicate keys → 400.
- **`wait`** is clamped to 0–60. **Errors in the job record:** `error` = `"<ExceptionType>: <message>"` (one
  line); the full traceback goes to `jobs/<id>/error.txt` and the journal.
- **Uploads** are streamed to disk via `request.multipart()`, capped by `TFLAB_MAX_UPLOAD_MB` (default 1024).
  Trap: aiohttp's `client_max_size` is 1 MB by default; it only guards `post()`/`read()`, so the cap is
  enforced by hand while streaming.
- Any later change to this contract is a `/v2`, never an edit of v1.

## Module layout

No new dependencies: aiohttp, pynvml and psutil are already in `requirements.lock` (the GPU venv), and
everything else is stdlib (`sqlite3`, `asyncio`, `socket`).

| File | Role |
|---|---|
| `tflab/server.py` | aiohttp app + `python -m tflab.server`: auth middleware, routes, multipart → job dir, long-poll, the dispatcher task, cancel timers, the retention sweep, `/admin/*`. Never imports torch. Validates with `contract.resolve_args` against `contract.load_spec()` (`tflab/spec.yaml`, pure Python) and throws the result away: the worker resolves again, so the seed is drawn there. |
| `tflab/jobstore.py` | SQLite schema, compare-and-set state transitions, startup recovery, retention queries. The API process is the only writer. |
| `tflab/worker.py` | Child side: `main()` boots `Renderer`, holds the GPU lock and runs the IPC loop. API side: `WorkerProc`, which spawns, sends, kills and respawns the child and turns its events into job transitions. |
| `deploy/local/textureflow.service`, `env.example` | systemd user unit + EnvironmentFile template. Phase 1's setup script installs them. |
| `tools/local_update.py`, `deploy/local/textureflow-update.{service,timer}` | Follow main (last section). |
| `tests/fake_renderer.py`, `tests/test_server.py` | The desktop-free test suite (Testing section). |

Note: everything under `tflab/**` is in deploy.yml's `paths:`, so every server commit also redeploys the
Modal production app. That is harmless (it restarts nothing in flight) and costs one CI smoke.
`!tflab/server.py`-style negations could skip it later.

## Job table and state machine

```sql
CREATE TABLE jobs (
  id TEXT PRIMARY KEY,                -- uuid4 hex
  state TEXT NOT NULL,                -- queued | running | done | error | cancelled
  priority INTEGER NOT NULL DEFAULT 0, -- 1 = updater smoke: runs first, and also while held
  created_at REAL NOT NULL, started_at REAL, finished_at REAL,
  args_json TEXT NOT NULL,            -- caller-set args, as received
  files_json TEXT NOT NULL,           -- {files key: "inputs/<n>"}
  stage TEXT, step INTEGER, total INTEGER,
  cancel_requested INTEGER NOT NULL DEFAULT 0,
  request_id TEXT, error TEXT, commit TEXT, worker_pid INTEGER,
  purged INTEGER NOT NULL DEFAULT 0   -- outputs deleted by retention
);
CREATE INDEX jobs_queue ON jobs(state, priority DESC, created_at);   -- PRAGMA journal_mode=WAL, user_version=1
```

```
queued ──dispatch──▶ running ──▶ done | error | cancelled
   └──cancel──▶ cancelled        (terminal states never change)
```

- Every transition is `UPDATE … WHERE id=? AND state=?`, so a late worker event can't resurrect a
  cancelled job.
- `stage` is written on change. `step`/`total` live in memory only (written on every sampler step,
  they would hammer SQLite) and are persisted on stage change.
- Long-poll: one `asyncio.Event` per job, set on a state or stage change.

**Per-job dir** `$TFLAB_STATE/jobs/<id>/` holds:
- `inputs/` (deleted when the job ends);
- `outputs/<name><ext>`;
- `result.json` (the Modal dict without `bytes`);
- `error.txt`.

## Worker and IPC

One child process, started with `asyncio.create_subprocess_exec(sys.executable, "-m", "tflab.worker",
"--ipc-fd", "3")` and a `socket.socketpair()` end passed via `pass_fds`. It uses JSON lines over that
socket. stdout/stderr are inherited, so ComfyUI's prints land in the journal and never corrupt the
protocol.

```
API → worker   {"op": "render", "job_id", "job_dir"}    # worker reads args + files from the dir
               {"op": "interrupt", "job_id"}             # handled on a reader thread, not the render thread
               {"op": "exit"}
worker → API   {"ev": "ready", "boot_s", "gpu"}           # after boot + warmup
               {"ev": "progress", "job_id", "stage", "step", "total"}
               {"ev": "done", "job_id"}                   # result.json + outputs/ written
               {"ev": "failed", "job_id", "kind": "oom|interrupted|poisoned|error", "error"}
```

**Boot:**
1. `random.seed()`.
2. Take an `flock` on `$TFLAB_STATE/gpu.lock`, so `tflab/local.py run` and lab runs refuse to share the GPU.
3. Copy `vendor/ComfyUI` into `TFLAB_COMFY` (phase 1's helper).
4. `Renderer(comfy_root, weights_root, flags=TFLAB_FLAGS, app="textureflow-local")`, then `.boot()` and
   `.warmup()`.

The warm-up doesn't count as a render, so `cold_start` = the first real render since boot. `boot_s`
includes the warm-up. The worker state is `booting` until `ready`.

**Render:** call `Renderer.render(args, files, progress=…)`, write each output's `bytes` to
`outputs/`, then set the timings: `queue_s = started_at − created_at` (the API passes `created_at`),
`cold_start`, `boot_s`, `restore_s = None`.

**Failures:**

| What happens | Job ends | Worker |
|---|---|---|
| `InterruptProcessingException` | `cancelled` | keeps running, after `soft_empty_cache()` |
| CUDA OOM | `error` | keeps running, after `soft_empty_cache()` (as `deploy.py` does) |
| `GpuPoisoned` | `error` | sends `failed`, then exits; the API respawns it |
| child exits mid-job | `error: worker died (exit <code>)` | respawned |

The API stops dispatching while the worker isn't `ready`. After 3 boot failures in 10 min the worker is
`down`. Then queued and new jobs fail at once with `error: worker down: <reason>`, which keeps the
"submit → 200" contract. Boot is retried every 5 min.

**Interrupt seam:** the worker calls `renderer.interrupt()` (phase 2 ships it; probe-tested: raised
`InterruptProcessingException` mid-sampling, the next render was fine). The fake renderer needs it.

## Progress, cancel, timeouts

- **Progress:** whatever `stage`/`step`/`total` the `Renderer`'s `progress` callback reports (phase 2:
  `(step_name, None, None)` as each `stage_s` step finishes, `(class_type, i, n)` on node progress
  ticks such as `("KSampler", 3, 6)`). The server relays it and never invents
  stages. The worker throttles step events to ≤ 4/s.
- **Cancel, queued job:** → `cancelled` in the DB, inputs deleted.
- **Cancel, running job:**
  1. Set `cancel_requested`, send `interrupt`, start a `TFLAB_CANCEL_KILL_S` timer (20 s).
  2. ComfyUI checks the flag in op casts, VAE and AnimateDiff sampling, so diffusion stops within a
     step. RIFE and ESRGAN may not check it.
  3. If no `failed`/`done` arrives in time: SIGKILL, job → `cancelled`, respawn (≈ 11 s boot + warm-up;
     the next render reloads models).
- **Watchdog:** a job running longer than `TFLAB_JOB_TIMEOUT_S` (3600, Modal's `timeout`) goes the same
  way, but ends `error: timeout`.

## Crash recovery and retention

- **API start:**
  - every `running` row → `error: worker restarted`, never retried (an OOM would repeat);
  - `queued` rows survive and dispatch in order;
  - orphaned `inputs/` dirs of terminal jobs are deleted.
- **systemd:** `Restart=on-failure` brings the API back, and `KillMode=control-group` makes the worker
  die with it.
- **Retention sweep** (hourly + at start):
  - delete job dirs older than `TFLAB_RETAIN_HOURS` (24; Xander 2026-10-22: no backend keeps renders past
    24 h, he downloads the keepers) and expired draft bundles (`drafts.sweep(<server dir>/drafts)`; the worker's
    `Renderer(draft_dir=..., sweep_drafts=True)` also sweeps them at boot and per render, see
    [draft-pick-finish.md](draft-pick-finish.md));
  - then the oldest first until under `TFLAB_RETAIN_GB` (50);
  - set `purged=1` (files → 404);
  - drop DB rows after 90 days.
- WZRD downloads outputs right away, so the local dir is only a log, like Modal's `textureflow-outputs`.

## Auth, network, SSRF

- **Token:** every route (incl. `/v1/health` and `/admin/*`) checks `Authorization: Bearer $TFLAB_TOKEN`
  with `hmac.compare_digest`. The token lives in the EnvironmentFile `~/.config/textureflow/env`
  (`chmod 600`). The server refuses to start without one.
- **Bind:** `TFLAB_BIND` (default: the output of `tailscale ip -4`; at boot the server retries for ≤ 2 min
  because tailscaled may come up late) on `TFLAB_PORT` (8790). No TLS: WireGuard encrypts the tailnet. The server
  refuses `0.0.0.0`/`::` unless `TFLAB_ALLOW_ANY_BIND=1`. `/admin/*` additionally only answers
  127.0.0.1.
- **SSRF caveat:** `contract.fetch` downloads any http(s) URL from the worker, including
  `127.0.0.1:8790` and LAN devices. The tailnet + token are the only guard, so never expose the port beyond
  Tailscale. Don't "fix" `contract.fetch`: it must behave exactly like production's.

## Config, systemd, logging

The EnvironmentFile holds:

| Variable | Value |
|---|---|
| `TFLAB_TOKEN` | required |
| `TFLAB_BIND` | default: the Tailscale IPv4 |
| `TFLAB_PORT` | 8790 |
| `TFLAB_STATE` | `~/.local/share/textureflow` (`jobs.db`, `jobs/`, `gpu.lock`, `hold`, `last-good`, `venvs/`) |
| `TFLAB_WEIGHTS` | required |
| `TFLAB_COMFY` | `$TFLAB_STATE/ComfyUI` |
| `TFLAB_FLAGS` | `--highvram` unless phase 0 picks normal-vram |
| `TFLAB_CANCEL_KILL_S` | 20 |
| `TFLAB_JOB_TIMEOUT_S` | 3600 |
| `TFLAB_RETAIN_HOURS` | 24 (`tflab.drafts.TTL_H`) |
| `TFLAB_RETAIN_GB` | 50 |
| `TFLAB_MAX_UPLOAD_MB` | 1024 |
| `TFLAB_RENDERER` | `tflab.service:Renderer`; the tests point it at the fake |

```ini
# deploy/local/textureflow.service  →  ~/.config/systemd/user/
[Service]
WorkingDirectory=%h/textureflow-service
EnvironmentFile=%h/.config/textureflow/env
Environment=HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
ExecStart=%h/.local/share/textureflow/venv/bin/python -m tflab.server   # venv = symlink to venvs/<lock hash>
Restart=on-failure
RestartSec=5
KillMode=control-group
TimeoutStopSec=30
[Install]
WantedBy=default.target
```

Install: `loginctl enable-linger $USER` (the service runs with nobody logged in), then
`systemctl --user enable --now textureflow`. A user unit can't order itself after the system's
`tailscaled`, hence the bind retry.

**Logging:** journald (`journalctl --user -u textureflow -f`), `[api]`/`[worker]` prefixes.
- One line per request: method, path, status, ms. Never the token.
- One line per job transition: `job_id`, `request_id`, state, seconds.

## Testing without the desktop

1. **Fake renderer** (`tests/fake_renderer.py`, selected by `TFLAB_RENDERER`).
   - Same interface as `Renderer`: a fast boot, 3 stages × 4 steps of progress, tiny output bytes under
     the four names, honours `interrupt()`.
   - Its behaviour is keyed off `seed` (a valid arg, so it passes `resolve_args`): `1` OOM, `2`
     `GpuPoisoned`, `3` `os._exit` mid-render, `4` hangs ignoring interrupts, `5` slow (5 s).
   - No torch: it runs on the Mac and in CI.
2. **`tests/test_server.py`.** Stdlib `unittest` + `aiohttp.test_utils`, real worker subprocesses, run
   with `uv run --with aiohttp==3.13.3 --with pyyaml python -m unittest discover -s tests` (no dev-env
   change). It covers:
   - 401;
   - 400 with nothing queued;
   - submit → long-poll → result → files rebuilds the exact dict, with odd `files` keys round-tripping;
   - FIFO + `queue_position`;
   - long-poll early return and timeout;
   - cancel queued / running-soft / running-hard (seed 4, kill timer 1 s) with the next job rendering;
   - crash and poison → error + respawn;
   - OOM → same worker pid;
   - an API restart with a `running` row;
   - retention;
   - hold + `/admin/smoke` priority;
   - a 5 MB upload.

   Optional: a cheap `.github/workflows/server-tests.yml`, kept separate from deploy.yml so it never
   gates production.
3. **Modal smoke of the real worker:** a `lab.py::server_smoke --gpu A10` entrypoint. The A10 is the
   same GA102 chip with 24 GB. It starts `tflab.server` with the real `Renderer` inside a Lab container
   (`TFLAB_COMFY=/root/ComfyUI`, no copy) and drives it over localhost:
   - the smoke case;
   - a cancel mid-sample (record the stop latency);
   - a cancel during RIFE/ESRGAN (tunes the 20 s);
   - `kill -9` on the worker → the next job renders.

   ≈ 5 min of A10 time, ≈ $0.10.

## Steps

| # | Builds | Done when |
|---|---|---|
| 1 | `jobstore.py` | transitions, compare-and-set, recovery and retention covered by unit tests |
| 2 | `worker.py` + fake renderer | crash / poison / OOM / hang tests green against the fake |
| 3 | `server.py` (routes, auth, multipart, long-poll, cancel, dispatcher, hold/admin) | the full `test_server.py` list green on the Mac; `ruff check .` clean |
| 4 | `lab.py::server_smoke` | green on a Modal A10 with the real `Renderer`; cancel latencies written into this plan |
| 5 | unit + env + install on the desktop (when Xander says it's on) | local-gpu.md phase 3 criteria: curl from the Mac over Tailscale (submit / poll / result / cancel); cancel mid-sample stops within seconds; `kill -9` on the worker fails that job and the next one renders; a reboot brings the service back with queued jobs intact; all 14 `PARITY_FULL` cases render via the API |

Then the doc pass: a `docs/reference/local-server.md` + a CLAUDE.md map row; shrink this plan.

## What "correct" means for a local render

Pixel identity with Modal is not expected: across GPU types the first pass differs (SSIM ≈ 0.8
between L40S and RTX PRO 6000, same composition; benchmarks.md). Correct means:

1. **Contract:** the smoke check's shape assertions pass through the local API.
2. **Self-determinism:** the same args + seed twice on the 3090 give a pixel-identical `first_pass_video`
   (measured in phase 1; if it isn't identical, record the noise floor).
3. **Coverage:** all 14 `PARITY_FULL` cases render without error locally.
4. **Cross-backend sanity:** local vs Modal on the quick suite, same seed, has the same composition on the
   sheet and a first-pass SSIM in the cross-GPU band. A black or garbled render, or SSIM ≪ 0.8, is a bug.
5. **The refactor gate stays Modal's** `lab.py::parity`. Local `ab` baselines go in their own slot
   (`baselines/<name>/RTX-3090/`).

## Follow main (build after the server works on the desktop)

Production redeploys on every relevant push to main (`.github/workflows/deploy.yml`: ruff → lab smoke →
deploy → `deploy.py::check` → rollback). The desktop follows the same commits by pulling.

- **A dedicated service clone** `~/textureflow-service` (a read-only deploy key), never Xander's dev
  checkout.
- **A timer:** `textureflow-update.timer` (`OnBootSec=2min`, `OnUnitActiveSec=5min`, `Persistent=true`)
  runs the oneshot `tools/local_update.py`. It needs no inbound access, so it works behind NAT. While the
  desktop is off nothing happens; it catches up at boot.
- **One updater run:**
  1. `git fetch`. Act only if `git diff --name-only <running>..origin/main` matches deploy.yml's
     `paths:` (parsed from the file, so the two can't drift) ∪ the local-only paths
     (`deploy/local/**`, `tools/local_update.py`). Skip commits recorded in `bad-commits`.
  2. **Drain without refusing anyone:** `touch $TFLAB_STATE/hold`. The dispatcher then starts only
     priority-1 jobs, and new submissions still queue normally. Wait until `/v1/health` says
     `busy: false` (give up for this cycle after 60 min).
  3. `git checkout --detach <new>`. If the hash of `requirements.lock` + `constraints.txt` changed, build
     `venvs/<hash>` with the image's three install steps (`tflab/stack.py`) and swap the `venv` symlink
     only after the build succeeds. Then `systemctl --user restart textureflow`.
  4. **Smoke:** `POST /admin/smoke` enqueues `cases.all_cases()["pre_Scribble_XDoG_Preprocessor"]` at
     priority 1. The updater then polls and downloads through the `/v1` endpoints, asserting what
     `deploy.py::check` asserts (four non-empty outputs, the timings keys, `params.seed`,
     `info.app == "textureflow-local"`).
  5. **Pass:** write `last-good` (commit + venv hash) and remove `hold`.
  6. **Fail:** append the commit to `bad-commits`, check out `last-good`, swap the venv back, restart,
     smoke again, remove `hold`. If last-good also fails, remove `hold` anyway and log loudly: jobs then
     fail visibly instead of queueing forever.
- **Result:** queued client jobs never run on unverified code and are never refused. The running commit
  shows in `/v1/health` `commit`. `/admin/status` reports the last update (commit, smoke seconds,
  rollback).
- **Rejected:** a self-hosted GitHub Actions runner. It's simpler to trigger, but it puts a CI runner on a
  personal desktop and still needs the drain and rollback logic.
- **Done when:**
  - a push to main reaches the desktop in ≤ 10 min without interrupting a running render;
  - a deliberately broken commit is rolled back automatically and not retried;
  - a lock change builds a new venv while the old one keeps serving.

## Don't

- Don't render two jobs at once, add a second queue, or auto-retry a failed job.
- Don't let the worker write the DB, or the API import torch.
- Don't change a v1 endpoint, field, status code or meaning.
- Don't bind beyond Tailscale or run without a token.
- Don't restart or update the service mid-render.

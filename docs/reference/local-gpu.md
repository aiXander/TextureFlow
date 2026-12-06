# Local GPU backend (Xander's desktop `rednax-beast`, RTX 3090)

TextureFlow can render on a local CUDA box instead of Modal: same `requirements.lock`, same weights, same render core
(`tflab/service.py::Renderer`, [service.md](service.md)): the env, the weights, a CLI, and the HTTP job server
WZRD calls with `backend="local"` (bottom half of this doc). Open work: [../TODO/local-gpu.md](../TODO/local-gpu.md).
Every lab entrypoint still defaults to Modal.

## Files

| File | Role |
|---|---|
| `tflab/stack.py` | **the one home of the image's install layers**: `APT`, `UV`, `install_steps(target)` (torch + xformers → sageattention → `requirements.lock`), `lock_hash`. `lab.py` / `deploy.py` build their Modal layers from it (`target="--system"`, strings byte-identical to before: HEAD's `lab.py` reused the image built from it); `tools/local_setup.py` runs the same three with `--python <venv>`. No imports, so it loads during image builds. `comfyui_app/` keeps its own frozen copy on purpose. |
| `tools/local_setup.py` | builds `$TFLAB_STATE/venvs/<lock_hash>` (Python 3.11, uv) and atomically repoints `$TFLAB_STATE/venv` at it. A venv counts as built only with its `.complete` marker; a partial one is wiped and rebuilt. `--check` prints the hash. |
| `tflab/weights.py` | `fetch [--verify]` / `verify`: per missing file, a read-only `modal volume get --env wzrd textureflow-models <path>` (only when Modal is logged in), else its public `url` (civitai via `~/.civitai_key`), else for the two `url: generate` placeholders (black fallback control clip, white fallback mask) a local ffmpeg render; then sha256 against `models.json` (placeholders exempt). No Modal account needed. Never writes the volume. |
| `tflab/local.py` | paths (`STATE`, `WEIGHTS`, `COMFY`, env-overridable), `gpu_lock()` (exclusive flock on `$TFLAB_STATE/gpu.lock`: the future job-server worker and CLI runs refuse to share the GPU), `prepare_tree()` (fresh copy of `vendor/ComfyUI`, ≈ 1 s), `renderer()` (a booted `Renderer`, app `textureflow-local`, rid prefix `tfl`), `VramPeak` (NVML device peak, sampled every 50 ms), and the CLI `python -m tflab.local run --case a,b [--repeat N] [--args JSON] [--warmup]` → `results/<out>/<case>/` (4 mp4s + `result.json` with `peak_vram_reserved_gb` / `peak_vram_nvml_gb`). Importable without torch. |
| `tools/vram_fit.py` | the VRAM-fit measurement: one process, warm-up, then `bench_hd_15s`, `stress_max`, and 4 short renders switching base model × ControlNet (`--only bench,stress,switch`) → `results/vram_fit/<stamp>/report.json`. |
| `tools/local_batch.py` | batch runner for the desktop: a folder of config JSONs (`experiments/<plan>/make_configs.py`, e.g. `explore01`) → `<out>/<id>.mp4` + `<id>.json` + `ratings.csv`, one booted `Renderer`, resumable (id = key), OOM → `<id>.error.json` and carry on, `--budget-h` rescales the per-config estimates by the measured ratio, `--dry-run` validates against the spec on CPU. Yields the GPU to the job server on `gpu.want` (below, "Lifecycle from WZRD"); test `tests/test_local_batch.py`. |
| `tflab/cases.py::stress_max` | the 24 GB fit case: 24 s, density 1.0 (first pass 1328×752), 14 steps, latent upscale 1536 + ESRGAN, 6 styles, DepthAnythingV2. Output stays 1920×1080 at RIFE ×4: frames live in host RAM as float32 after ESRGAN, so the 3840 / ×6 ceilings test RAM (31 GB here), not the card. It can't finish on 31 GB anyway: RIFE + encode hold ≈ 100 GB of fp32 frame copies on the host (audit + fixes: [../TODO/memory-cuts.md](../TODO/memory-cuts.md)). |

## The desktop as set up (2026-10-22)

- Ubuntu 24.04, i7-9700K (8 cores), 31 GB RAM, RTX 3090 24 GB, driver 580.178.04 / CUDA 13.0, so the lock
  (torch 2.10.0+cu130) installs verbatim. Apt packages from `stack.APT`: `git-lfs` + `libcairo2-dev` were added
  by hand (pycairo builds from source); on 24.04 `libglib2.0-0` / `libmagic1` are the `t64` packages.
- `~/.local/share/textureflow` (the default `TFLAB_STATE`) is a **symlink to `~/SSD2TB/textureflow`** (NVMe):
  `weights/` (23 GB, 24/24 sha256-verified), `venvs/<hash>/`, `venv`, `ComfyUI/`, `gpu.lock`.
- Modal: the active profile is `aixander` (Eden's `edenartlab` profile is legacy); every call still passes
  `--env wzrd`. The volume pull took 7 min.
- uv 0.13.5 locally vs 0.12.19 in the image; the lock is fully pinned, so it doesn't matter.

```bash
uv run tools/local_setup.py                        # venv for the current lock (≈ 10 min the first time)
uv run python -m tflab.weights fetch --verify      # weights → $TFLAB_WEIGHTS, sha256 against models.json
~/.local/share/textureflow/venv/bin/python -m tflab.local run --case smoke
~/.local/share/textureflow/venv/bin/python tools/vram_fit.py [--only stress]
```

## Measured on the 3090 (2026-10-22, `results/vram_fit/20261022-180828`)

GB = 10⁹ bytes (the card is 25.8 GB = 24 GiB; torch reports a 23.56 GiB capacity).

| Render | s | alloc peak | reserved peak | NVML peak | resident after |
|---|---|---|---|---|---|
| smoke | 22 | 15.5 | 20.4 | 21.3 | 7.3 |
| `bench_hd_15s` | **409** (A10: 707) | 15.3 | 21.7 | 22.6 | 6.7 |
| switch juggernaut + Scribble (4 s, 1280×720, upscale 1024) | 62 | 16.9 | 22.3 | 23.2 | 8.7 |
| switch darkSushi + Depth | 66 | 16.9 | 23.5 | 24.4 | 8.7 (evicted juggernaut) |
| switch protogen + Canny | 63 | 17.0 | 24.3 | 25.2 | 9.5 |
| switch juggernaut + Depth | 62 | 16.9 | 23.5 | 24.4 | 9.5 |
| `stress_max` | — | GPU: past both former OOMs (style masks; `cn_once` fell back per window); stopped mid first pass | | | |

`bench_hd_15s` stages: sample 71, upscale pass 183, RIFE 48, **encode 87** (libx264 on 8 CPU cores, GPU idle:
the biggest local-only cost; NVENC would change pixels, so it's an `ab` experiment), VAE decode 9, ESRGAN 7.

Reading it:
- **Reserved / NVML ≫ allocated** is the caching allocator keeping freed blocks; it hands them back on an
  allocation miss, so the fit is set by **allocated** + ≈ 1 GB CUDA context, not by reserved.
- The checkpoint cap (`TEXTUREFLOW_MAX_CHECKPOINTS` 1) evicts the previous stack on a base-model switch, so
  switching doesn't accumulate checkpoints; ControlNets / detectors do accumulate (9.5 GB resident after 4 switches).
- The manager's default budget on this card is 24.0 GB with 8 GB headroom (≈ 16 GB of models before evicting).
- `--highvram` vs normal-vram only matters with `comfy=True` (the lab's ComfyUI path); production's native path
  never loads ComfyUI, so the manager budget is the real knob.

## Overnight batches (`tools/local_batch.py`; explore batch 01, 2026-10-22)

104 configs (12 steps, latent upscale 1024–1536, no ESRGAN, RIFE ×3, 8–16 s): **104 / 104 rendered, 0 failures,
6.9 h of render time** (mean 239 s vs 250 s estimated, ratio 0.955; a 12 s 1280×720 render ≈ 275 s, 6 s one-dial
sweeps ≈ 140 s, 16 s 6-style J-format ≈ 380 s). Peaks: 19.6 GB allocated / 25.7 GB NVML (the card's full
24 GiB, allocator cache — never an OOM). **Host RAM is the tight resource:** the 16 s renders took the batch
process to 30 GB RSS, 0.4 GB available, swap 10–12 GB, with no slowdown; RIFE's fp32 host frames
([../TODO/memory-cuts.md](../TODO/memory-cuts.md)). Recipe that worked:
- **Run from a `git archive HEAD` snapshot** (`$TFLAB_STATE/explore01_src`), not the shared tree: other agents'
  uncommitted `tflab/` edits would otherwise load mid-run. Output path absolute into the repo's `results/`.
- Launch `setsid nohup … < /dev/null &` so it survives the session; watch `_run.log` with a monitor that fires
  on `FAILED|Traceback|finished`, process exit and swap > 25 GB rather than polling.
- `--budget-h` counts from its own invocation; to lift it, kill right after a `done` line and relaunch without
  it: the resume skips every finished id, costing only ≈ 2 min of model reload.

## Fixes the 24 GB card forced (both behaviour-neutral, both only bite below ≈ 40 GB)

- **`leaf.kmeans_masks`** held frames × styles × H × W on the GPU plus padded / normalised copies (≈ 4×, a 7.2 GiB
  single allocation on `stress_max`). Now labels → blur → renormalise → combined run per ≈ 64 Mpx chunk of frames,
  written straight to the input's device. Bit-identical vs the old function (5 shapes: k 3–9, CPU / CUDA input,
  σ 0); Modal `parity --only q1` unchanged (first pass SSIM 0.9806, its known pre-existing miss).
- **`native/sampling.Denoiser._control_all` (`cn_once`)** stores every frame's ControlNet residuals for a step
  (≈ 50 MB per frame at 1 MP: 9.9 GB on `stress_max`). `_store_fits` checks it after the first chunk against free
  VRAM (driver free + allocator slack) minus `TEXTUREFLOW_CN_ONCE_HEADROOM_GB` (4); if it doesn't fit, `cn_once` turns
  off for that sampler and ControlNet runs per window (same pixels by design). Seen triggering on `stress_max`.

## The job server (`tflab/server.py`)

WZRD's `texture_flow(backend="local")` (client: WZRD `wzrd_mcp/textureflow_local.py`) submits here instead of Modal.
One aiohttp process (never imports torch, always running) + one GPU worker subprocess around `Renderer`, booted on
demand and exiting when idle + a SQLite queue that every client shares (WZRD's hub shows and reorders it).

| File | Role |
|---|---|
| `tflab/server.py` | routes, bearer-token middleware (`hmac.compare_digest`, every route incl. health), multipart → `jobs/<id>/inputs/<n>` streamed under `TFLAB_MAX_UPLOAD_MB`, validation with `contract.resolve_args` (result thrown away: the worker resolves again and draws the seed), dispatcher, long-poll (one `asyncio.Event` per job, set on state / stage change), cancel + job-timeout timers, the worker life cycle (boot on demand, idle exit, `waiting_gpu`, respawn / `down`; one loop, `_dispatcher`), `/v1/queue` + reorder, hourly retention. Bind: `TFLAB_BIND` or `tailscale ip -4` (retried ≤ 2 min at boot); refuses `0.0.0.0`. |
| `tflab/jobstore.py` | the `jobs` table; every transition is compare-and-set (`UPDATE … WHERE state IN (…)`), so a late worker event can't revive a cancelled job; `recover()` turns `running` rows into `error: worker restarted` at API start (never retried: an OOM would repeat). Dispatch order `priority` DESC, `rank` (NULL = `created_at`); `reorder` reuses the queued jobs' own sort keys in the new order, so a later job still lands last. Columns `rank`, `client`, `label` added in place (`user_version` 2). |
| `tflab/worker.py` | child: `random.seed()`, `local.gpu_lock()` (held by someone else → exit 75, which the API treats as `waiting_gpu`, not a boot failure), `TFLAB_RENDERER` (default `tflab.local:service_renderer`: drafts under `$TFLAB_STATE/drafts`, swept per render) → `warmup()` → `ready`; renders read `job.json` + inputs from the job dir and write `outputs/` + `result.json` (bytes stripped, timings completed: `queue_s`, `cold_start`, `boot_s`, `restore_s: null`). API side `WorkerProc`. IPC = JSON lines on a socketpair; stdout/stderr go to the journal. |
| `deploy/local/` | `textureflow.service` (systemd user unit, `KillMode=control-group`, `Restart=on-failure`, enabled at boot), `env.example` (every `TFLAB_*` knob), `install.sh` (`install` / `sync` / `token`), `textureflow-ctl` (`status` / `start` for WZRD's hub, below). |
| `tests/` | `fake_renderer.py` (torch-free; `seed` 1 OOM · 2 poisoned · 3 dies · 4 hangs · 5 slow) + `test_server.py` (20 tests, real worker subprocesses, real flocks: incl. boot on demand, idle exit, `waiting_gpu`, queue view + reorder) + `test_local_batch.py` (the `gpu.want` yield, stub torch): `uv run --with aiohttp==3.13.3 python -m unittest discover -s tests -t .` |

**Wire contract v1 (frozen: WZRD is built against it).** Changing a route, field, status code or meaning is a `/v2`;
**additions** (new optional parts, fields, values, routes; marked **+** below, 2026-10-24 for WZRD's render queue) are
allowed. Bearer token on every request, 401 `{"error": "unauthorized"}`; errors are always `{"error"}` with a non-2xx status.

| Method + path | Response |
|---|---|
| `GET /v1/health` | `{ok: true, gpu, busy, queue, worker: ready\|booting\|down` **+ `\|idle\|waiting_gpu`**`, commit, vram_free_gb` **+ `gpu_holder`**`}` (NVML in the API process, so it answers while the worker boots). `idle` = no worker loaded, boots on the next job (an up state); `waiting_gpu` = jobs wait because another process holds `gpu.lock`, `gpu_holder` = its command line (else null) |
| `POST /v1/render` | multipart: part `args` (JSON, the caller-set args), one part `file` per `files` entry with **filename = the key**, **+ optional part `meta`** (JSON `{client, label}`: who submitted it and what it is, shown in `/v1/queue`; other keys ignored). 200 `{job_id, queue_position}` (0 = next/now); 400 `{error}` = the `resolve_args` text, nothing queued; duplicate keys 400 |
| `GET /v1/jobs/{id}?wait=0..60` | `{job_id, state: queued\|running\|done\|error\|cancelled, stage, step, total, queue_position, error}`; returns early on a state or stage change (not on step ticks); 404 unknown |
| `GET /v1/jobs/{id}/result` | Modal's exact `render` dict, each `outputs[name]` = `{filename, mime, url}`; 409 `{error: "not done", state}`; 404 once retention purged it |
| `GET /v1/jobs/{id}/files/{name}` | the bytes, `Content-Type` = mime; name ∈ the four outputs |
| `POST /v1/jobs/{id}/cancel` | `{job_id, state}`: queued → `cancelled` now; running → `"running"`, ends `cancelled` even if it finishes meanwhile; finished → unchanged (idempotent) |
| **+** `GET /v1/queue` | `{running: entry\|null, queued: [entry] in dispatch order, worker, gpu_holder}`; entry = `{job_id, state, stage, step, total, queue_position, client, label, created_at, started_at}` (epoch seconds; `client`/`label` null without `meta`) |
| **+** `POST /v1/queue/order` | JSON `{order: [job ids]}`: the queued jobs in the new dispatch order; ids not queued are ignored, queued ones not listed follow in their current order; every queued job's priority becomes 0. → `{order}` (the full new order); 400 if `order` isn't a list of strings. Wakes the queued jobs' long-polls (their position moved) |

How it behaves, and the traps:
- **One job at a time**, priority then rank (FIFO unless reordered). `queue_position` = queued jobs ahead (the running
  one not counted). The queue is shared: WZRD's hub, an agent's script and anything else submit into the same one.
- **GPU life cycle (Q3/Q4 of WZRD's render-queue plan):** the worker boots when a job is queued and none runs, and exits
  after `TFLAB_WORKER_IDLE_S` (600; 0 = never) with an empty queue, releasing `gpu.lock` and its ≈ 8 GB of models
  (`worker: idle`; the next job pays the ≈ 14 s boot + warm-up). If another process holds `gpu.lock` when a worker is
  needed, the server touches `$TFLAB_STATE/gpu.want` and looks again every `TFLAB_GPU_POLL_S` (5) (`worker:
  waiting_gpu`); jobs stay queued and never fail for it, and it never counts toward the boot-failure rule.
  `tools/local_batch.py` yields to `gpu.want` between renders (below). `gpu.want` is removed when the worker exits
  idle, when the queue empties while waiting (all cancelled), and at server start / stop.
- **Cancel / timeout:** `interrupt` to the worker (stops at the next sampler step / RIFE or ESRGAN batch), SIGKILL
  after `TFLAB_CANCEL_KILL_S` (20) if it hasn't, then respawn (the next render reloads the models). A job past
  `TFLAB_JOB_TIMEOUT_S` (3600) goes the same way and ends `error: timeout`. An interrupt that arrives before the
  render starts is re-applied from the progress callback (the Renderer clears the flag at render start).
- **Failures:** OOM → `error`, same worker after `empty_cache`; `GpuPoisoned` → `error`, the worker exits and is
  respawned on the next job; a dead worker → `error: worker died (exit N)`. 3 boot failures in 10 min → `worker:
  down`: queued and new jobs fail at once with `error: worker down: …` (submit still answers 200); after 5 min the
  next job boots again. A CLI render (`tflab.local run`, `vram_fit.py`) holding `gpu.lock` makes the server wait
  (`waiting_gpu`) until it ends: they don't yield.
- **Filenames:** WZRD's client is httpx, which sends the raw key and %-escapes only `"` CR LF (HTML5 forms); the
  server undoes exactly that. aiohttp's *client* %-quotes everything, so the tests build the header by hand.
- **Draft finish** (`{"finish_from": "<request_id>"}`, no files) skips the server-side validation (its args only
  resolve against the bundle); the worker's `Renderer` validates it, so its errors come back as a job `error`.
- **Retention:** job dirs deleted after `TFLAB_RETAIN_HOURS` (24) or oldest-first past `TFLAB_RETAIN_GB` (50);
  rows dropped after 90 days. Every job's `error.txt` holds the full traceback.
- **Security:** no TLS (WireGuard encrypts the tailnet); the token + Tailscale bind are the only guard, and
  `contract.fetch` downloads any URL from the worker (SSRF on the LAN), so never expose the port beyond Tailscale.
- **Not built (Xander, 2026-10-22: "I can just sync manually"):** the auto-updater (timer, drain, smoke, rollback)
  and the `/admin` routes it needed. `install.sh sync` waits until no job runs, pulls, restarts.

```bash
deploy/local/install.sh            # service clone ~/textureflow-service, ~/.config/textureflow/env (fresh token), unit
                                   # (enable --now), ~/.local/bin/textureflow-ctl (symlink into the clone)
sudo loginctl enable-linger $USER  # once: keeps the user service running with nobody logged in (on since 2026-10-22)
deploy/local/install.sh sync       # pull the clone's branch + restart, once no job runs
journalctl --user -u textureflow -f
```

### Lifecycle from WZRD (`textureflow-ctl`, `gpu.want`)

The service always runs (light: no torch in the API process); the GPU is shared through the worker's life cycle above,
so nothing has to stop it. WZRD's hub (`TEXTUREFLOW_LOCAL_SSH=rednax-beast`) only needs SSH when the desktop answers
SSH but the server doesn't (crashed, stopped by hand): it runs `start`, at most once a minute while local jobs wait.

```bash
ssh rednax-beast '~/.local/bin/textureflow-ctl status'   # or start
```

Call it by that path: a non-interactive SSH command gets the system PATH only (Ubuntu's `.bashrc` returns early,
`~/.profile` isn't read), so bare `textureflow-ctl` is "command not found". The script needs nothing from PATH itself
(`/usr/bin/python3`, stdlib, absolute `systemctl` / `tailscale`) and sets `XDG_RUNTIME_DIR` / `DBUS_SESSION_BUS_ADDRESS`
for `systemctl --user` when the SSH session lacks them. No `stop` on purpose.

Output: one JSON line, exit 0 whenever it answered (2 = usage): `{result, service, gpu_lock, holder, want, health, detail}`.

| Field | Values |
|---|---|
| `result` | `ok` (status) · `started` · `already_running` · `error` (`detail` says why, e.g. unit not installed) |
| `service` | `systemctl --user is-active`: `active` · `activating` · `deactivating` · `inactive` · `failed`, or `not_installed` (no unit file) |
| `gpu_lock` | `free` · `service` (the holder is in `textureflow.service`'s cgroup: the worker) · `other` (a batch, a CLI run) |
| `holder` | `{pid, cmd}` from `/proc/locks` (the lock file's own pid line goes stale), null when free |
| `want` | `$TFLAB_STATE/gpu.want` exists (the server waits for the card) |
| `health` | the server's `/v1/health` reply when the unit is active (`{error}` while it isn't listening yet), else null |

Lab batches yield (WZRD wins at render boundaries, never mid-render): `tools/local_batch.py` (incl. `--watch`'s idle
loop) checks `gpu.want` before every render: it unloads its models (`free_gpu`; the CUDA context's ≈ 0.5 GB stays),
closes the lock, logs `gpu_yield`, waits for the file to go, re-takes the lock (retrying while the worker still shuts
down), logs `gpu_resume` and carries on; models reload on the next render. Yield time doesn't count against
`--budget-h`. A batch running from a `git archive` snapshot only gets this once relaunched from a snapshot that has it.
`tflab/local.py::lock_holder` is the shared "who holds the card" probe (the server's; the ctl has its own stdlib copy).

Verified on the 3090 (2026-10-22, the real `Renderer` through the API on localhost, httpx client like WZRD's):
smoke 12.9 s end to end (`boot_s` 9.9 incl. warm-up, `queue_s` 0.01, the four outputs, `info.app` textureflow-local);
a cancel mid-sampling stopped in 0.9 s, same worker; `kill -9` of the worker mid-render → `error: worker died (exit
-9)`, and the next job rendered in 23.5 s including the worker's re-boot. A draft then a finish reaches the
bundle (a finish that would change the first-pass size is refused with the full one-line message).

**Installed as a service 2026-10-24** (`~/textureflow-service`, unit enabled, linger on). Until the server commits reach
`origin/main` (they touch `tflab/`, so that push redeploys Modal: Xander's call), the service clone tracks branch
**`local-server`** (pushed from local `main`); `install.sh sync` pulls whichever branch the clone is on, so after the
push switch it back: `git -C ~/textureflow-service checkout main && deploy/local/install.sh sync`. Verified from the
Mac over Tailscale: health 23–62 ms (`worker: idle`), smoke render (`SMOKE_ARGS`, 384², 2.5 s, 4 steps) end to end
23.7 s = 9.7 s worker boot on demand + 13.9 s job (render 12.5 s; `meta` shown in `/v1/queue`), all four outputs.

WZRD side (written into WZRD's `.env` 2026-10-24): `TEXTUREFLOW_LOCAL_URL=http://<desktop-tailscale-ip>:8790` (the desktop's
Tailscale IP), `TEXTUREFLOW_LOCAL_TOKEN` = `install.sh token`, `TEXTUREFLOW_LOCAL_SSH=rednax-beast`; then
`backend="local"` per call (default stays Modal).

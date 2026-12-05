"""The local TextureFlow job server: WZRD's `backend="local"` renders on this machine's GPU.

    $TFLAB_STATE/venv/bin/python -m tflab.server        # systemd: deploy/local/textureflow.service

Wire contract v1 (frozen; WZRD's `wzrd_mcp/textureflow_local.py` is built against it; additions since are marked +):
bearer-token JSON over HTTP on the Tailscale IP, a SQLite queue (`tflab/jobstore.py`) and one GPU worker subprocess
(`tflab/worker.py`) around `service.Renderer`. Design + contract: docs/reference/local-gpu.md.

    GET  /v1/health                    → {ok, gpu, busy, queue, worker, commit, vram_free_gb, +gpu_holder}
    POST /v1/render  (multipart)       → {job_id, queue_position}; 400 {error} = validation, nothing queued
                                         (+ optional part `meta`: {client, label})
  + GET  /v1/queue                     → {running, queued: [...] in dispatch order, worker, gpu_holder}
  + POST /v1/queue/order {order}       → {order}: rewrites the queued jobs' dispatch order
    GET  /v1/jobs/{id}?wait=<s>        → {job_id, state, stage, step, total, queue_position, error} (long-poll)
    GET  /v1/jobs/{id}/result          → Modal's `render` dict, outputs as {filename, mime, url}; 409 not done
    GET  /v1/jobs/{id}/files/{name}    → the file bytes
    POST /v1/jobs/{id}/cancel          → {job_id, state}

Never imports torch: args are validated with `contract.resolve_args` (pure Python) and the worker resolves again.

GPU lifecycle: the server always runs; its worker boots when a job is queued and exits after `TFLAB_WORKER_IDLE_S` with
an empty queue (`worker: idle`, gpu.lock + VRAM released). If another process holds gpu.lock when a worker is needed,
the server touches `gpu.want` (lab batches yield to it between renders) and waits (`worker: waiting_gpu`); jobs stay
queued and the wait never counts as a boot failure. `gpu.want` goes when the worker exits idle or the queue empties.
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import os
import shutil
import subprocess
import time
import warnings
from pathlib import Path

from aiohttp import web

from tflab import contract, local
from tflab.jobstore import TERMINAL, JobStore
from tflab.worker import EXIT_GPU_BUSY, WorkerProc

ROOT = local.ROOT
SERVER = web.AppKey("server", object)
OUTPUTS = ("output_video", "first_pass_video", "control_signal_preview", "mapping_motion_preview")
BOOT_FAILS, BOOT_WINDOW_S, DOWN_RETRY_S = 3, 600, 300


def _env(name: str, default):
    v = os.environ.get(name)
    return type(default)(v) if v not in (None, "") else default


class Config:
    def __init__(self):
        self.token = os.environ.get("TFLAB_TOKEN", "")
        self.bind = os.environ.get("TFLAB_BIND", "")
        self.port = _env("TFLAB_PORT", 8790)
        self.state = Path(os.environ.get("TFLAB_STATE", local.STATE)).expanduser()
        self.cancel_kill_s = _env("TFLAB_CANCEL_KILL_S", 20.0)
        self.job_timeout_s = _env("TFLAB_JOB_TIMEOUT_S", 3600.0)
        self.retain_hours = _env("TFLAB_RETAIN_HOURS", 24.0)
        self.retain_gb = _env("TFLAB_RETAIN_GB", 50.0)
        self.max_upload_mb = _env("TFLAB_MAX_UPLOAD_MB", 1024)
        self.respawn_s = _env("TFLAB_RESPAWN_S", 1.0)
        self.worker_idle_s = _env("TFLAB_WORKER_IDLE_S", 600.0)  # 0 = the worker never exits idle
        self.gpu_poll_s = _env("TFLAB_GPU_POLL_S", 5.0)  # waiting_gpu: how often to look at gpu.lock again


def _err(status: int, text: str, **extra) -> web.Response:
    return web.json_response({"error": text, **extra}, status=status)


class Server:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.store = JobStore(cfg.state / "jobs.db")
        self.jobs_dir = cfg.state / "jobs"
        self.spec = contract.load_spec()
        self.commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                     text=True).stdout.strip()
        self.worker: WorkerProc | None = None
        self.worker_state = "idle"  # idle | waiting_gpu | booting | ready | down
        self.gpu_holder: dict | None = None  # {pid, cmd} of gpu.lock's holder while waiting_gpu
        self.spawning = self.retiring = False
        self.next_spawn_at = 0.0  # respawn back-off / gpu poll / down retry
        self.idle_since: float | None = None
        self.lock_path, self.want_path = cfg.state / "gpu.lock", cfg.state / "gpu.want"
        self.down_reason = ""
        self.worker_gpu = ""
        self.boot_fails: list[float] = []
        self.running: str | None = None
        self.progress: dict[str, tuple] = {}  # job_id → (step, total), in memory only
        self.ending: dict[str, tuple[str, str | None]] = {}  # job_id → forced end (cancel / timeout)
        self.timers: dict[str, list[asyncio.TimerHandle]] = {}
        self.events: dict[str, asyncio.Event] = {}
        self.kick = asyncio.Event()
        self.closing = False
        self.tasks: list[asyncio.Task] = []
        self.nvml = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import pynvml
            pynvml.nvmlInit()
            self.nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
        except Exception as e:  # noqa: BLE001 (health still answers; gpu comes from the worker)
            print(f"[api] NVML unavailable: {e}", flush=True)

    # ---- lifecycle -------------------------------------------------------------------------------------------

    async def start(self, _app=None) -> None:
        for job_id in self.store.recover():
            print(f"[api] job {job_id}: error (worker restarted)", flush=True)
        if self.jobs_dir.exists():  # inputs of jobs that can no longer run
            for d in self.jobs_dir.iterdir():
                row = self.store.get(d.name)
                if row is None or row["state"] in TERMINAL:
                    shutil.rmtree(d / "inputs", ignore_errors=True)
        self._drop_want()  # a previous run's: nothing waits for the GPU yet
        self.tasks += [asyncio.create_task(self._dispatcher()), asyncio.create_task(self._retention_loop())]
        self.kick.set()  # jobs still queued from before a restart boot the worker

    async def stop(self, _app=None) -> None:
        self.closing = True
        for t in self.tasks:
            t.cancel()
        if self.worker is not None:
            self.worker.send(op="exit")
            proc = self.worker.proc
            try:
                await asyncio.wait_for(proc.wait(), 10)
            except asyncio.TimeoutError:
                self.worker.kill()
        self._drop_want()

    def _touch_want(self) -> None:
        if not self.want_path.exists():
            self.want_path.parent.mkdir(parents=True, exist_ok=True)
            self.want_path.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} tflab.server pid {os.getpid()}\n")

    def _drop_want(self) -> None:
        self.want_path.unlink(missing_ok=True)

    def holder_text(self) -> str | None:
        h = self.gpu_holder if self.worker_state == "waiting_gpu" else None
        return (h.get("cmd") or f"pid {h.get('pid')}") if h else None

    async def _ensure_worker(self) -> None:
        """Boot a worker when jobs are queued and none runs, unless another process holds the GPU (then wait)."""
        if self.closing or self.worker is not None or self.spawning:
            return
        now = time.time()
        if self.worker_state == "down":
            if now < self.next_spawn_at:
                return
            self.worker_state = "idle"  # retry: boot again on the next job
        if not self.store.queued():
            if self.worker_state == "waiting_gpu":
                print("[api] queue empty: no longer waiting for the GPU", flush=True)
                self._drop_want()
            self.worker_state, self.gpu_holder = "idle", None
            return
        if now < self.next_spawn_at:
            return
        holder = local.lock_holder(self.lock_path)
        if holder:
            if self.worker_state != "waiting_gpu":
                print(f"[api] GPU held by pid {holder['pid']} ({holder['cmd']}): touched gpu.want, waiting", flush=True)
            self.worker_state, self.gpu_holder = "waiting_gpu", holder
            self._touch_want()
            self.next_spawn_at = now + self.cfg.gpu_poll_s
            return
        self.gpu_holder = None
        await self._spawn()

    def _retire_if_idle(self) -> None:
        """A ready worker with nothing to do for TFLAB_WORKER_IDLE_S exits: gpu.lock + VRAM go back to lab work."""
        if self.worker_state != "ready" or self.running or self.store.queued() or self.worker is None:
            self.idle_since = None
            return
        now = time.time()
        self.idle_since = self.idle_since or now
        if self.cfg.worker_idle_s > 0 and now - self.idle_since >= self.cfg.worker_idle_s:
            print(f"[worker] idle {now - self.idle_since:.0f} s: exiting (GPU released)", flush=True)
            self.retiring, self.worker_state, self.idle_since = True, "idle", None
            self.worker.send(op="exit")

    async def _spawn(self) -> None:
        if self.closing:
            return
        self.worker_state, self.spawning = "booting", True
        w = WorkerProc(self._on_event, self._on_exit)
        try:
            await w.start()
        except OSError as e:
            print(f"[api] worker spawn failed: {e}", flush=True)
            self.spawning = False
            self._on_exit(-1, booted=False)
            return
        self.worker, self.spawning = w, False
        print(f"[worker] spawned pid {w.pid}", flush=True)

    # ---- worker events ---------------------------------------------------------------------------------------

    def _notify(self, job_id: str) -> None:
        if ev := self.events.pop(job_id, None):
            ev.set()

    def _on_event(self, msg: dict) -> None:
        ev, job_id = msg["ev"], msg.get("job_id")
        if ev == "ready":
            self.worker_state, self.worker_gpu, self.boot_fails = "ready", msg.get("gpu", ""), []
            print(f"[worker] ready in {msg.get('boot_s')} s on {self.worker_gpu}", flush=True)
            self.kick.set()
        elif job_id != self.running:
            return  # a late event for a job already ended (killed / cancelled)
        elif ev == "progress":
            self.progress[job_id] = (msg.get("step"), msg.get("total"))
            row = self.store.get(job_id)
            if row["stage"] != msg.get("stage"):
                self.store.update(job_id, stage=msg.get("stage"), step=msg.get("step"), total=msg.get("total"))
                self._notify(job_id)
        elif ev == "done":
            self._end(job_id, "done", None, request_id=msg.get("request_id"))
        elif ev == "failed":
            self._end(job_id, "error", msg.get("error"))

    def _end(self, job_id: str, state: str, error: str | None, **fields) -> None:
        """The running job is over; a cancel / timeout overrides what the worker reported."""
        forced = self.ending.pop(job_id, None)
        if forced:
            state, error = forced
        if state == "done":
            self.store.cas(job_id, "running", "done", **fields)
        else:
            self.store.cas(job_id, "running", state, error=error, **fields)
            shutil.rmtree(self.jobs_dir / job_id / "outputs", ignore_errors=True)
            (self.jobs_dir / job_id / "result.json").unlink(missing_ok=True)
        row = self.store.get(job_id)
        step, total = self.progress.pop(job_id, (row["step"], row["total"]))
        self.store.update(job_id, step=step, total=total)
        for t in self.timers.pop(job_id, []):
            t.cancel()
        shutil.rmtree(self.jobs_dir / job_id / "inputs", ignore_errors=True)
        took = (row["finished_at"] or time.time()) - (row["started_at"] or row["created_at"])
        print(f"[api] job {job_id} {row['request_id'] or ''}: {row['state']} after {took:.1f} s"
              + (f" ({row['error']})" if row["error"] else ""), flush=True)
        self.running = None
        self._notify(job_id)
        self.kick.set()

    def _on_exit(self, rc: int, booted: bool | None = None) -> None:
        booted = self.worker_state == "ready" if booted is None else booted
        self.worker = None
        print(f"[worker] exited ({rc})", flush=True)
        if self.running:
            self._end(self.running, "error", f"worker died (exit {rc})")
        if self.closing:
            return
        self.kick.set()
        if self.retiring:  # idle exit: hand the GPU back
            self.retiring, self.worker_state = False, "idle"
            if not self.store.queued():
                self._drop_want()
            return
        now = time.time()
        if rc == EXIT_GPU_BUSY and not booted:  # someone took gpu.lock between our look and the worker's: wait
            self.worker_state, self.next_spawn_at = "waiting_gpu", now + self.cfg.gpu_poll_s
            return
        self.worker_state = "booting" if self.store.queued() else "idle"
        self.next_spawn_at = now + self.cfg.respawn_s
        if not booted:
            now = time.time()
            self.boot_fails = [t for t in self.boot_fails if now - t < BOOT_WINDOW_S] + [now]
            if len(self.boot_fails) >= BOOT_FAILS:
                self.worker_state = "down"
                self.down_reason = f"{len(self.boot_fails)} boot failures in {BOOT_WINDOW_S // 60} min (exit {rc})"
                print(f"[worker] down: {self.down_reason}; retry in {DOWN_RETRY_S} s", flush=True)
                for job_id in self.store.queued():
                    self._fail_down(job_id)
                self.next_spawn_at = now + DOWN_RETRY_S

    def _fail_down(self, job_id: str) -> None:
        if self.store.cas(job_id, "queued", "error", error=f"worker down: {self.down_reason}"):
            shutil.rmtree(self.jobs_dir / job_id / "inputs", ignore_errors=True)
            self._notify(job_id)

    # ---- dispatch, cancel, timeouts --------------------------------------------------------------------------

    async def _dispatcher(self) -> None:
        """One loop for the worker's life cycle and dispatch: wakes on a kick, and every tick for the timers."""
        tick = min(1.0, self.cfg.gpu_poll_s, self.cfg.respawn_s, self.cfg.worker_idle_s or 1.0)
        while True:
            try:
                await asyncio.wait_for(self.kick.wait(), max(tick, 0.02))
            except asyncio.TimeoutError:
                pass
            self.kick.clear()
            try:
                await self._ensure_worker()
                self._retire_if_idle()
                self._dispatch()
            except Exception as e:  # noqa: BLE001 (the loop must survive anything)
                print(f"[api] dispatcher: {type(e).__name__}: {e}", flush=True)

    def _dispatch(self) -> None:
        if self.running or self.worker_state != "ready" or self.worker is None:
            return
        for job_id in self.store.queued():
            row = self.store.get(job_id)
            if not self.store.cas(job_id, "queued", "running", worker_pid=self.worker.pid):
                continue
            self.running = job_id
            started = self.store.get(job_id)["started_at"]
            self.worker.send(op="render", job_id=job_id, job_dir=str(self.jobs_dir / job_id),
                             queue_s=started - row["created_at"])
            print(f"[api] job {job_id}: running (waited {started - row['created_at']:.1f} s)", flush=True)
            loop = asyncio.get_running_loop()
            self.timers[job_id] = [loop.call_later(self.cfg.job_timeout_s, self._stop_running, job_id,
                                                   ("error", "timeout"))]
            self._notify(job_id)
            break

    def _stop_running(self, job_id: str, end: tuple[str, str | None]) -> None:
        """Interrupt the running job, and SIGKILL the worker if it hasn't stopped after TFLAB_CANCEL_KILL_S."""
        if self.running != job_id or job_id in self.ending:
            return
        self.ending[job_id] = end
        if self.worker:
            self.worker.send(op="interrupt", job_id=job_id)

        def kill():
            if self.running == job_id and self.worker:
                print(f"[api] job {job_id}: worker didn't stop in {self.cfg.cancel_kill_s} s, killing it", flush=True)
                self.worker.kill()

        self.timers.setdefault(job_id, []).append(asyncio.get_running_loop().call_later(self.cfg.cancel_kill_s, kill))

    def cancel(self, job_id: str) -> str:
        row = self.store.get(job_id)
        if row["state"] == "queued" and self.store.cas(job_id, "queued", "cancelled"):
            shutil.rmtree(self.jobs_dir / job_id / "inputs", ignore_errors=True)
            print(f"[api] job {job_id}: cancelled (queued)", flush=True)
            self._notify(job_id)
            return "cancelled"
        if row["state"] == "running":
            self.store.update(job_id, cancel_requested=1)
            self._stop_running(job_id, ("cancelled", None))
        return self.store.get(job_id)["state"]

    # ---- views -----------------------------------------------------------------------------------------------

    def queue_position(self, row: dict) -> int | None:
        if row["state"] == "running":
            return 0
        if row["state"] == "queued":
            q = self.store.queued()
            return q.index(row["id"]) if row["id"] in q else None
        return None

    def status(self, row: dict) -> dict:
        step, total = self.progress.get(row["id"], (row["step"], row["total"]))
        return {"job_id": row["id"], "state": row["state"], "stage": row["stage"], "step": step, "total": total,
                "queue_position": self.queue_position(row), "error": row["error"]}

    def entry(self, row: dict, position: int) -> dict:
        """One job in `GET /v1/queue`."""
        step, total = self.progress.get(row["id"], (row["step"], row["total"]))
        return {"job_id": row["id"], "state": row["state"], "stage": row["stage"], "step": step, "total": total,
                "queue_position": position, "client": row["client"], "label": row["label"],
                "created_at": row["created_at"], "started_at": row["started_at"]}

    def queue_view(self) -> dict:
        run = self.store.get(self.running) if self.running else None
        return {"running": self.entry(run, 0) if run else None,
                "queued": [self.entry(self.store.get(j), i) for i, j in enumerate(self.store.queued())],
                "worker": self.worker_state, "gpu_holder": self.holder_text()}

    # ---- retention -------------------------------------------------------------------------------------------

    def sweep(self) -> None:
        now = time.time()
        purge = set(self.store.finished_before(now - self.cfg.retain_hours * 3600))
        size = {j: _du(self.jobs_dir / j) for j in self.store.unpurged_terminal()}
        total = sum(size.values())
        for j in size:  # oldest first, until under the cap
            if total <= self.cfg.retain_gb * 1e9:
                break
            if j not in purge:
                purge.add(j)
            total -= size[j]
        for j in purge:
            shutil.rmtree(self.jobs_dir / j, ignore_errors=True)
            self.store.update(j, purged=1)
        dropped = self.store.drop_older_than(now - 90 * 86400)
        if purge or dropped:
            print(f"[api] retention: purged {len(purge)} job dirs, dropped {dropped} rows", flush=True)

    async def _retention_loop(self) -> None:
        while True:
            try:
                self.sweep()
            except Exception as e:  # noqa: BLE001 (never take the server down)
                print(f"[api] retention failed: {e}", flush=True)
            await asyncio.sleep(3600)


def _meta_str(v, n: int) -> str | None:
    return str(v)[:n] if v not in (None, "") else None


def _du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


# ---- HTTP --------------------------------------------------------------------------------------------------------

def make_app(cfg: Config) -> web.Application:
    if not cfg.token:
        raise SystemExit("TFLAB_TOKEN is required (~/.config/textureflow/env)")
    srv = Server(cfg)
    want = f"Bearer {cfg.token}".encode()

    @web.middleware
    async def guard(request: web.Request, handler):
        t = time.time()
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), want):
            resp = _err(401, "unauthorized")
        else:
            try:
                resp = await handler(request)
            except web.HTTPException as e:
                resp = _err(e.status, e.reason)
        polled = request.path.startswith("/v1/jobs/") or request.path == "/v1/queue"
        if not (polled and request.method == "GET" and resp.status == 200):
            print(f"[api] {request.method} {request.path} {resp.status} {(time.time() - t) * 1000:.0f} ms", flush=True)
        return resp

    def job_or_404(request: web.Request) -> dict:
        row = srv.store.get(request.match_info["job_id"])
        if row is None:
            raise web.HTTPNotFound(reason="unknown job")
        return row

    async def health(_request):
        gpu, free = srv.worker_gpu, 0.0
        if srv.nvml:
            nv, h = srv.nvml
            gpu = nv.nvmlDeviceGetName(h)
            gpu = gpu.decode() if isinstance(gpu, bytes) else gpu
            free = nv.nvmlDeviceGetMemoryInfo(h).free / 1e9
        return web.json_response({"ok": True, "gpu": gpu, "busy": srv.running is not None,
                                  "queue": len(srv.store.queued()), "worker": srv.worker_state,
                                  "commit": srv.commit, "vram_free_gb": round(free, 2),
                                  "gpu_holder": srv.holder_text()})

    async def render(request: web.Request):
        import uuid

        if not request.content_type.startswith("multipart/"):
            return _err(400, f"want multipart/form-data, got {request.content_type!r}")
        job_id = uuid.uuid4().hex
        job_dir = srv.jobs_dir / job_id
        (job_dir / "inputs").mkdir(parents=True)
        cap, used = cfg.max_upload_mb * (1 << 20), 0
        args, files, meta = None, {}, {}
        try:
            reader = await request.multipart()
            while (part := await reader.next()) is not None:
                if part.name == "args":
                    raw = await part.read(decode=False)
                    used += len(raw)
                    args = json.loads(raw)
                elif part.name == "file":
                    # HTML5 form encoding (httpx, WZRD's client): only " CR LF are %-escaped in the filename
                    key = (part.filename or "").replace("%22", '"').replace("%0D", "\r").replace("%0A", "\n")
                    if not key:
                        return _err(400, "a 'file' part needs a filename (the files key)")
                    if key in files:
                        return _err(400, f"duplicate files key {key!r}")
                    rel = f"inputs/{len(files)}"
                    with open(job_dir / rel, "wb") as f:
                        while chunk := await part.read_chunk(1 << 20):
                            used += len(chunk)
                            if used > cap:
                                return _err(413, f"upload over TFLAB_MAX_UPLOAD_MB ({cfg.max_upload_mb})")
                            f.write(chunk)
                    files[key] = rel
                elif part.name == "meta":  # optional: who submitted it and what it is, for /v1/queue
                    raw = await part.read(decode=False)
                    used += len(raw)
                    meta = json.loads(raw)
                    if not isinstance(meta, dict):
                        return _err(400, "'meta' must be a JSON object {client, label}")
                else:
                    return _err(400, f"unexpected multipart part {part.name!r} (want 'args', 'meta' and 'file')")
            if not isinstance(args, dict):
                return _err(400, "missing 'args' part (a JSON object)")
            if not args.get("finish_from"):  # a finish resolves against its draft bundle: the worker checks it
                try:
                    contract.resolve_args(dict(args), srv.spec, dict.fromkeys(files, b""))
                except ValueError as e:
                    return _err(400, str(e))
            (job_dir / "job.json").write_text(json.dumps({"args": args, "files": files}))
            srv.store.create(args, files, commit=srv.commit, job_id=job_id,
                             client=_meta_str(meta.get("client"), 64), label=_meta_str(meta.get("label"), 300))
        except (ValueError, UnicodeDecodeError) as e:
            return _err(400, f"bad request: {e}")
        finally:
            if srv.store.get(job_id) is None:
                shutil.rmtree(job_dir, ignore_errors=True)  # rejected: nothing queued, nothing kept
        print(f"[api] job {job_id}: queued ({len(files)} files, {used / 1e6:.1f} MB)", flush=True)
        if srv.worker_state == "down":
            srv._fail_down(job_id)
        srv.kick.set()
        return web.json_response({"job_id": job_id, "queue_position": srv.queue_position(srv.store.get(job_id))})

    async def job(request: web.Request):
        row = job_or_404(request)
        try:
            wait = min(max(float(request.query.get("wait", 0)), 0.0), 60.0)
        except ValueError:
            wait = 0.0
        if wait and row["state"] not in TERMINAL:
            ev = srv.events.setdefault(row["id"], asyncio.Event())
            try:
                await asyncio.wait_for(ev.wait(), wait)
            except asyncio.TimeoutError:
                pass
            row = srv.store.get(row["id"])
        return web.json_response(srv.status(row))

    async def result(request: web.Request):
        row = job_or_404(request)
        if row["state"] != "done":
            return _err(409, "not done", state=row["state"])
        path = srv.jobs_dir / row["id"] / "result.json"
        if row["purged"] or not path.exists():
            return _err(404, "expired")
        res = json.loads(path.read_text())
        res["outputs"] = {name: {"filename": o["filename"], "mime": o["mime"],
                                 "url": f"/v1/jobs/{row['id']}/files/{name}"} for name, o in res["outputs"].items()}
        return web.json_response(res)

    async def file(request: web.Request):
        row, name = job_or_404(request), request.match_info["name"]
        if name not in OUTPUTS:
            return _err(404, f"unknown output {name!r}")
        if row["state"] != "done":
            return _err(409, "not done", state=row["state"])
        path = srv.jobs_dir / row["id"] / "result.json"
        if row["purged"] or not path.exists():
            return _err(404, "expired")
        o = json.loads(path.read_text())["outputs"].get(name)
        f = srv.jobs_dir / row["id"] / "outputs" / o["file"] if o else None
        if f is None or not f.exists():
            return _err(404, f"no {name} for this job")
        return web.FileResponse(f, headers={"Content-Type": o["mime"]})

    async def cancel(request: web.Request):
        row = job_or_404(request)
        return web.json_response({"job_id": row["id"], "state": srv.cancel(row["id"])})

    async def queue(_request):
        return web.json_response(srv.queue_view())

    async def queue_order(request: web.Request):
        try:
            order = (await request.json()).get("order")
        except (ValueError, AttributeError):
            order = None
        if not isinstance(order, list) or not all(isinstance(j, str) for j in order):
            return _err(400, "body must be {\"order\": [job ids]}")
        new = srv.store.reorder(order)
        for job_id in new:  # their queue_position moved: wake long-polls
            srv._notify(job_id)
        print(f"[api] queue reordered: {len(new)} queued", flush=True)
        return web.json_response({"order": new})

    app = web.Application(middlewares=[guard])
    app[SERVER] = srv
    app.router.add_get("/v1/health", health)
    app.router.add_post("/v1/render", render)
    app.router.add_get("/v1/jobs/{job_id}", job)
    app.router.add_get("/v1/jobs/{job_id}/result", result)
    app.router.add_get("/v1/jobs/{job_id}/files/{name}", file)
    app.router.add_post("/v1/jobs/{job_id}/cancel", cancel)
    app.router.add_get("/v1/queue", queue)
    app.router.add_post("/v1/queue/order", queue_order)
    app.on_startup.append(srv.start)
    app.on_cleanup.append(srv.stop)
    return app


def bind_address(cfg: Config) -> str:
    """TFLAB_BIND, else the Tailscale IPv4 (retried for ≤ 2 min: tailscaled may come up after us)."""
    host = cfg.bind
    for _ in range(24):
        if host:
            break
        r = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True)
        host = r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else ""
        if not host:
            print("[api] no Tailscale IPv4 yet, retrying in 5 s", flush=True)
            time.sleep(5)
    if not host:
        raise SystemExit("no bind address: set TFLAB_BIND or bring up Tailscale")
    if ipaddress.ip_address(host).is_unspecified and os.environ.get("TFLAB_ALLOW_ANY_BIND") != "1":
        raise SystemExit(f"refusing to bind {host}: the server must stay on the tailnet (TFLAB_ALLOW_ANY_BIND=1)")
    return host


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cfg = Config()
    app = make_app(cfg)
    host = bind_address(cfg)
    print(f"[api] TextureFlow job server on http://{host}:{cfg.port} (state {cfg.state})", flush=True)
    web.run_app(app, host=host, port=cfg.port, print=None, access_log=None,
                client_max_size=cfg.max_upload_mb * (1 << 20))


if __name__ == "__main__":
    main()

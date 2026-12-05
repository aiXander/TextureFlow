"""The local job server's GPU worker (`tflab/server.py`): one child process that boots a `Renderer` and renders
one job at a time, and `WorkerProc`, the API side that spawns, talks to and kills it.

IPC: JSON lines over a socketpair (the child's end is `--ipc-fd`); stdout / stderr are inherited, so render
logs land in the journal and never corrupt the protocol.

    API → worker   {"op": "render", "job_id", "job_dir", "queue_s"}   # args + inputs are read from job_dir
                   {"op": "interrupt", "job_id"}                      # handled on the reader thread
                   {"op": "exit"}
    worker → API   {"ev": "ready", "boot_s", "gpu"}                   # after boot + warm-up
                   (exit code 75 before ready: gpu.lock was held by another process)
                   {"ev": "progress", "job_id", "stage", "step", "total"}
                   {"ev": "done", "job_id", "request_id"}             # result.json + outputs/ written
                   {"ev": "failed", "job_id", "kind": "oom|interrupted|poisoned|error", "error"}

`TFLAB_RENDERER` = "module:callable" returning a booted renderer (default `tflab.local:service_renderer`; the
tests point it at `tests.fake_renderer:renderer`). A poisoned CUDA context exits the child; the API respawns it.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEP_EVERY_S = 0.25  # progress step events ≤ 4/s; stage changes and the last step always go out
EXIT_GPU_BUSY = 75  # gpu.lock held by another process at boot (EX_TEMPFAIL): the API waits for the GPU


# ---- child side ----------------------------------------------------------------------------------------------

def _factory():
    mod, _, fn = os.environ.get("TFLAB_RENDERER", "tflab.local:service_renderer").partition(":")
    return getattr(importlib.import_module(mod), fn)


def _kind(e: BaseException) -> str:
    name = type(e).__name__
    if name == "OutOfMemoryError":
        return "oom"
    if name in ("Interrupted", "InterruptProcessingException"):
        return "interrupted"
    if name == "GpuPoisoned":
        return "poisoned"
    return "error"


def _gpu_name() -> str:
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name()
    return os.environ.get("TFLAB_FAKE_GPU", "unknown")


def _empty_cache() -> None:
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class _Child:
    def __init__(self, sock: socket.socket):
        self.sock, self.wlock = sock, threading.Lock()
        self.current: str | None = None
        self.interrupted: set[str] = set()
        self.renderer = None
        self.boot_s = 0.0
        self.renders = 0

    def send(self, **msg) -> None:
        with self.wlock:
            self.sock.sendall((json.dumps(msg) + "\n").encode())

    def read_loop(self, todo: list, cv: threading.Condition) -> None:
        for line in self.sock.makefile("r", encoding="utf-8"):
            msg = json.loads(line)
            if msg["op"] == "interrupt":
                self.interrupted.add(msg["job_id"])
                if self.current == msg["job_id"] and self.renderer is not None:
                    self.renderer.interrupt()
                continue
            with cv:
                todo.append(msg)
                cv.notify()
            if msg["op"] == "exit":
                return
        with cv:  # API gone: exit
            todo.append({"op": "exit"})
            cv.notify()

    def render(self, msg: dict) -> None:
        job_id, job_dir = msg["job_id"], Path(msg["job_dir"])
        self.current = job_id
        last = {"stage": None, "t": 0.0}

        def progress(stage, step, total):
            if job_id in self.interrupted:  # an interrupt that came before the render cleared the flag
                self.renderer.interrupt()
            now = time.time()
            if stage == last["stage"] and step is not None and step != total and now - last["t"] < STEP_EVERY_S:
                return
            last.update(stage=stage, t=now)
            self.send(ev="progress", job_id=job_id, stage=stage, step=step, total=total)

        try:
            if job_id in self.interrupted:
                raise _Cancelled("cancelled before start")
            job = json.loads((job_dir / "job.json").read_text())
            files = {k: (job_dir / p).read_bytes() for k, p in job["files"].items()}
            res = self.renderer.render(job["args"], files, progress=progress)
            out_dir = job_dir / "outputs"
            out_dir.mkdir(exist_ok=True)
            outputs = {}
            for name, o in res["outputs"].items():
                fname = name + (Path(o["filename"]).suffix or ".mp4")
                (out_dir / fname).write_bytes(o["bytes"])
                outputs[name] = {"filename": o["filename"], "mime": o["mime"], "file": fname}
            self.renders += 1
            res["outputs"] = outputs
            res["timings"] = {**res["timings"], "queue_s": round(msg.get("queue_s", 0.0), 2),
                              "cold_start": self.renders == 1, "boot_s": round(self.boot_s, 2), "restore_s": None}
            tmp = job_dir / "result.json.part"
            tmp.write_text(json.dumps(res, default=str))
            tmp.rename(job_dir / "result.json")
            self.send(ev="done", job_id=job_id, request_id=res.get("request_id"))
        except BaseException as e:  # noqa: BLE001 (every failure becomes a job event)
            kind = "interrupted" if isinstance(e, _Cancelled) else _kind(e)
            (job_dir / "error.txt").write_text(traceback.format_exc())
            traceback.print_exc()
            one_line = " ".join(f"{type(e).__name__}: {e}".split())[:2000]
            self.send(ev="failed", job_id=job_id, kind=kind, error=one_line)
            if kind == "poisoned":
                os._exit(3)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            _empty_cache()
        finally:
            self.current = None
            self.interrupted.discard(job_id)


class _Cancelled(Exception):
    pass


def main(argv: list[str] | None = None) -> None:
    import argparse
    import random

    ap = argparse.ArgumentParser(prog="python -m tflab.worker")
    ap.add_argument("--ipc-fd", type=int, required=True)
    a = ap.parse_args(argv)
    child = _Child(socket.socket(fileno=a.ipc_fd))
    random.seed()  # the server draws seeds; never inherit RNG state

    from tflab import local

    try:
        lock = local.gpu_lock()  # noqa: F841 (held for the worker's life)
    except local.GpuBusy as e:  # another process took the card since the API looked: it waits, not a boot failure
        print(f"[worker] {e}", flush=True)
        sys.exit(EXIT_GPU_BUSY)
    t0 = time.time()
    child.renderer = _factory()()
    child.renderer.warmup()
    child.boot_s = time.time() - t0
    child.send(ev="ready", boot_s=round(child.boot_s, 2), gpu=_gpu_name())

    todo: list = []
    cv = threading.Condition()
    threading.Thread(target=child.read_loop, args=(todo, cv), daemon=True).start()
    while True:
        with cv:
            while not todo:
                cv.wait()
            msg = todo.pop(0)
        if msg["op"] == "exit":
            return
        child.render(msg)


# ---- API side ------------------------------------------------------------------------------------------------

class WorkerProc:
    """Spawns the child and turns its event lines into `on_event(msg)` calls; `on_exit(returncode)` once it's gone."""

    def __init__(self, on_event, on_exit):
        self.on_event, self.on_exit = on_event, on_exit
        self.proc: asyncio.subprocess.Process | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.task: asyncio.Task | None = None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    async def start(self) -> None:
        parent, child = socket.socketpair()
        try:
            self.proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "tflab.worker", "--ipc-fd", str(child.fileno()),
                pass_fds=(child.fileno(),), cwd=str(ROOT))
        finally:
            child.close()
        reader, self.writer = await asyncio.open_connection(sock=parent, limit=1 << 20)
        self.task = asyncio.create_task(self._read(reader))

    async def _read(self, reader: asyncio.StreamReader) -> None:
        proc = self.proc
        try:
            while line := await reader.readline():
                self.on_event(json.loads(line))
        except (ConnectionError, ValueError) as e:
            print(f"[api] worker IPC broke: {e}", flush=True)
        rc = await proc.wait()
        self.writer.close()
        self.on_exit(rc)

    def send(self, **msg) -> None:
        if self.writer is not None and not self.writer.is_closing():
            self.writer.write((json.dumps(msg) + "\n").encode())

    def kill(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            self.proc.kill()


if __name__ == "__main__":
    main()

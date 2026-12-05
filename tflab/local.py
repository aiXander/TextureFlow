"""TextureFlow on a local GPU (the desktop backend): paths, the runtime tree, the GPU lock, and a CLI that
renders named cases through `service.Renderer` without Modal.

    $TFLAB_STATE/venv/bin/python -m tflab.local run --case smoke         # → results/local/smoke/
    $TFLAB_STATE/venv/bin/python -m tflab.local run --case bench_hd_15s --repeat 2

Paths (env, defaults):
  TFLAB_STATE    ~/.local/share/textureflow   venvs/, venv (symlink), ComfyUI/, gpu.lock, jobs ...
  TFLAB_WEIGHTS  $TFLAB_STATE/weights         the textureflow-models volume's layout (tflab/weights.py)
  TFLAB_COMFY    $TFLAB_STATE/ComfyUI         runtime copy of vendor/ComfyUI, weights symlinked in

Importable without torch (tools/local_setup.py and the job server's API process read the paths).
"""

from __future__ import annotations

import fcntl
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = Path(os.environ.get("TFLAB_STATE", Path.home() / ".local/share/textureflow")).expanduser()
WEIGHTS = Path(os.environ.get("TFLAB_WEIGHTS", STATE / "weights")).expanduser()
COMFY = Path(os.environ.get("TFLAB_COMFY", STATE / "ComfyUI")).expanduser()
APP = "textureflow-local"


class GpuBusy(RuntimeError):
    pass


def gpu_lock():
    """Exclusive flock on $TFLAB_STATE/gpu.lock, held for the life of the returned file object: the job
    server's worker and local CLI runs refuse to share the GPU."""
    STATE.mkdir(parents=True, exist_ok=True)
    f = open(STATE / "gpu.lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise GpuBusy(f"GPU in use: {STATE / 'gpu.lock'} is held (job server worker or another run)") from None
    f.truncate(0)
    f.write(f"{os.getpid()}\n")
    f.flush()
    return f


def lock_holder(path: Path | None = None) -> dict | None:
    """Who holds the flock on gpu.lock: `{pid, cmd}`, or None when it's free. Linux: read-only from /proc/locks (the
    file's own pid line can be stale); elsewhere (tests on macOS) a non-blocking probe + the file's pid line."""
    path = path or STATE / "gpu.lock"
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    pid = None
    if Path("/proc/locks").exists():
        dev = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
        for line in Path("/proc/locks").read_text().splitlines():
            f = line.split()
            if len(f) >= 6 and f[1] == "FLOCK" and f[5] == dev:
                pid = int(f[4])
                break
        else:
            return None
    else:
        with open(path, "a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
                return None
            except BlockingIOError:
                f.seek(0)
                head = f.read().split()
                pid = int(head[0]) if head and head[0].isdigit() else None
    return {"pid": pid, "cmd": _cmdline(pid) if pid else None}


def _cmdline(pid: int) -> str | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        import subprocess

        raw = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return raw[:300] or None


def prepare_tree(src: Path = ROOT / "vendor" / "ComfyUI", dst: Path = COMFY) -> Path:
    """Fresh writable copy of the vendored tree (≈ 1 s), as lab.py does at container start; weights get linked
    by `Renderer.boot`. Replaces the previous copy, so a stale edit or symlink never survives."""
    shutil.rmtree(dst, ignore_errors=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return dst


def renderer(flags: tuple[str, ...] | None = None, comfy: bool = False, draft_dir: Path | None = None):
    """A booted `Renderer` on the local tree (not warmed up). `draft_dir`: draft bundles (swept on this disk)."""
    from tflab import service

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    prepare_tree()
    r = service.Renderer(str(COMFY), str(WEIGHTS), app=APP, rid_prefix="tfl", comfy=comfy,
                         draft_dir=str(draft_dir) if draft_dir else None, sweep_drafts=bool(draft_dir),
                         **({"flags": flags} if flags else {}))
    r.boot()
    return r


def service_renderer():
    """The job server worker's renderer (`tflab/worker.py`, `TFLAB_RENDERER` default): drafts under
    $TFLAB_STATE/drafts, so draft → finish works locally too."""
    return renderer(draft_dir=STATE / "drafts")


class VramPeak:
    """nvidia-smi-style peak of the device's used memory (NVML, all processes), sampled every 50 ms."""

    def __init__(self):
        import threading

        import pynvml

        pynvml.nvmlInit()
        self._nvml, self._h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("CUDA_VISIBLE_DEVICES",
                                                                                             "0").split(",")[0]))
        self.peak, self._stop = 0, threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def used(self) -> int:
        return self._nvml.nvmlDeviceGetMemoryInfo(self._h).used

    def _loop(self):
        while not self._stop.wait(0.05):
            self.peak = max(self.peak, self.used())

    def reset(self):
        self.peak = self.used()

    def close(self):
        self._stop.set()
        self._t.join()


def _run(a) -> None:
    import json
    import time

    import torch

    from tflab import cases

    table = cases.all_cases()
    names = [n.strip() for n in a.case.split(",") if n.strip()]
    missing = [n for n in names if n not in table]
    if missing:
        raise SystemExit(f"unknown case(s) {missing}; known: {sorted(table)}")
    lock = gpu_lock()  # noqa: F841 (held until exit)
    t0 = time.time()
    r = renderer(tuple(a.flags.split()) if a.flags else None, comfy=a.comfy)
    boot_s = time.time() - t0
    if a.warmup:
        r.warmup()
    nv = VramPeak()
    out_root = ROOT / "results" / a.out
    for name in names:
        for i in range(a.repeat):
            args, files = table[name]
            args = dict(args, **json.loads(a.args)) if a.args else args
            torch.cuda.reset_peak_memory_stats()
            nv.reset()
            t = time.time()
            res = r.render(args, files)
            d = out_root / (name if a.repeat == 1 else f"{name}-r{i}")
            d.mkdir(parents=True, exist_ok=True)
            for o, v in res["outputs"].items():
                (d / f"{o}.mp4").write_bytes(v["bytes"])
            info = {**res["info"], "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
                    "peak_vram_nvml_gb": round(nv.peak / 1e9, 2)}
            meta = {"case": name, "params": res["params"], "info": info, "timings": res["timings"],
                    "boot_s": round(boot_s, 1), "wall_s": round(time.time() - t, 1)}
            (d / "result.json").write_text(json.dumps(meta, indent=2, default=str))
            print(json.dumps({"case": name, "dir": str(d), "wall_s": meta["wall_s"],
                              "stage_s": info.get("stage_s"), "peak_vram_gb": info["peak_vram_gb"],
                              "reserved_gb": info["peak_vram_reserved_gb"], "nvml_gb": info["peak_vram_nvml_gb"],
                              "models": info.get("models")}, indent=2, default=str), flush=True)
    nv.close()


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m tflab.local")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="render named cases (tflab/cases.py) on this GPU → results/<out>/<case>/")
    p.add_argument("--case", default="smoke", help="comma-separated case names")
    p.add_argument("--out", default="local")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--args", default="", help="JSON dict merged over each case's args")
    p.add_argument("--warmup", action="store_true", help="the service's warm-up render first (not measured)")
    p.add_argument("--comfy", action="store_true", help="also load ComfyUI in-process (lab knobs)")
    p.add_argument("--flags", default="", help="ComfyUI flags with --comfy, e.g. '--normalvram'")
    sub.add_parser("paths", help="print the resolved paths")
    a = ap.parse_args(argv)
    if a.cmd == "paths":
        print(f"STATE {STATE}\nWEIGHTS {WEIGHTS}\nCOMFY {COMFY}")
    else:
        _run(a)


if __name__ == "__main__":
    main()

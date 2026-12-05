"""A torch-free stand-in for `service.Renderer` (TFLAB_RENDERER=tests.fake_renderer:renderer): fast boot, 3 stages
× 4 steps of progress, tiny outputs under the four names, honours `interrupt()`. Behaviour keyed off `seed`:
1 CUDA OOM · 2 GpuPoisoned · 3 the process dies mid-render · 4 hangs ignoring interrupts · 5 slow (≈ 5 s)."""

from __future__ import annotations

import os
import threading
import time

NAMES = ("output_video", "first_pass_video", "control_signal_preview", "mapping_motion_preview")


class OutOfMemoryError(RuntimeError):
    pass


class GpuPoisoned(RuntimeError):
    pass


class Interrupted(RuntimeError):
    pass


class FakeRenderer:
    def __init__(self):
        self.flag = threading.Event()
        self.n = 0

    def warmup(self):
        return {}

    def interrupt(self):
        self.flag.set()

    def render(self, args, files=None, *, progress=None):
        self.flag.clear()
        seed = args.get("seed", 0)
        step_s = 5.0 / 12 if seed == 5 else 0.02
        for stage in ("styles", "KSampler", "encode"):
            for i in range(1, 5):
                if seed == 4:
                    time.sleep(3600)
                if self.flag.is_set():
                    raise Interrupted("interrupted")
                time.sleep(step_s)
                if progress:
                    progress(stage, i, 4)
                if stage == "KSampler" and i == 2:
                    if seed == 1:
                        raise OutOfMemoryError("CUDA out of memory (fake)")
                    if seed == 2:
                        raise GpuPoisoned("CUDA error: an illegal memory access (fake)")
                    if seed == 3:
                        os._exit(7)
        self.n += 1
        return {"request_id": f"tfl-fake-{self.n}",
                "outputs": {k: {"filename": f"{k}.mp4", "bytes": f"{k}:{sorted(files or {})}".encode(),
                                "mime": "video/mp4"} for k in NAMES},
                "params": {**args, "seed": seed}, "info": {"app": "textureflow-local", "gpu": "fake"},
                "timings": {"prep_s": 0.0, "queue_s": 0.0, "render_s": 0.1, "total_s": 0.1}}


def renderer():
    if os.environ.get("FAKE_BOOT_FAIL") == "1":
        raise RuntimeError("fake boot failure")
    return FakeRenderer()

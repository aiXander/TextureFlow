"""`tools/local_batch.py` yields the GPU to the job server (`gpu.want`) between renders, never mid-render.
Fake renderer, a stub `torch`, real flocks on a temp `gpu.lock`; no GPU:

    uv run python -m unittest tests.test_local_batch
"""

from __future__ import annotations

import fcntl
import importlib.util
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from tests import fake_renderer
from tflab import local

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("local_batch", ROOT / "tools" / "local_batch.py")
lb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lb)


def held(path: Path) -> bool:
    """Does someone hold the flock on `path`? (probe with our own fd)"""
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True


def wait_for(cond, timeout: float = 5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class YieldTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name)
        self.want = self.state / "gpu.want"
        self.patch = mock.patch.object(local, "STATE", self.state)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_no_want_keeps_lock(self):
        lock = local.gpu_lock()
        freed = []
        self.assertIs(lb.yield_gpu(lock, self.want, local.gpu_lock, lambda: freed.append(1), poll_s=0.01), lock)
        self.assertEqual(freed, [])
        self.assertTrue(held(self.state / "gpu.lock"))
        lock.close()

    def test_yield_waits_for_want_then_for_the_lock(self):
        lock = local.gpu_lock()
        self.want.touch()
        out = {}
        t = threading.Thread(target=lambda: out.update(lock=lb.yield_gpu(lock, self.want, local.gpu_lock,
                                                                         lambda: {"reserved_gb": 0}, poll_s=0.01)))
        t.start()
        self.assertTrue(wait_for(lambda: not held(self.state / "gpu.lock")), "lock not released")
        server = local.gpu_lock()  # the job server's worker takes the card
        self.want.unlink()  # textureflow-ctl stop: unit stopping, want gone, but the worker still holds the lock
        time.sleep(0.1)
        self.assertTrue(t.is_alive(), "re-took the lock while the server still held it")
        server.close()  # the worker exits
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertTrue(held(self.state / "gpu.lock"))
        out["lock"].close()


class RunTest(unittest.TestCase):
    """`run()` end to end with the fake renderer: `gpu.want` appearing mid-render lets that render finish, then the
    batch frees + releases before the next one, and resumes when the file goes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "state"
        self.out = Path(self.tmp.name) / "out"
        self.want = self.state / "gpu.want"
        self.events: list[str] = []
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(reset_peak_memory_stats=lambda: None,
                                           OutOfMemoryError=fake_renderer.OutOfMemoryError)
        nv = types.SimpleNamespace(reset=lambda: None, close=lambda: None, peak=0)
        fake = fake_renderer.FakeRenderer()
        events, want = self.events, self.want

        class Renderer:
            def warmup(self):
                return {}

            def render(self, args, files=None, exp=None):
                def progress(stage, step, total):
                    if args["seed"] == 11 and stage == "KSampler" and step == 2:
                        want.touch()  # WZRD asks mid-render
                    events.append("tick")
                events.append(f"start {args['seed']}")
                res = fake.render(args, files, progress=progress)
                events.append(f"end {args['seed']}")
                return res

        def free():
            events.append("free")
            return {}

        self.patches = [mock.patch.dict(sys.modules, torch=torch), mock.patch.object(local, "STATE", self.state),
                        mock.patch.object(local, "renderer", lambda comfy=False: Renderer()),
                        mock.patch.object(local, "VramPeak", lambda: nv), mock.patch.object(lb, "free_gpu", free),
                        mock.patch.object(lb, "WANT_POLL_S", 0.01)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_yields_between_renders(self):
        cfgs = [{"id": f"c{s}", "est_s": 1, "group": "g", "intent": "", "varies": None, "anchor": None,
                 "files": {}, "args": {"seed": s}} for s in (11, 12)]

        def server():  # the job server takes the card once the batch lets go, renders, then ctl stop
            self.assertTrue(wait_for(lambda: "free" in self.events, 10))
            self.assertTrue(wait_for(lambda: not held(self.state / "gpu.lock")))
            self.events.append("server")
            self.want.unlink()

        t = threading.Thread(target=server)
        t.start()
        lb.run(cfgs, self.out, None, False)
        t.join(5)
        order = [e for e in self.events if e != "tick"]
        self.assertEqual(order, ["start 11", "end 11", "free", "server", "start 12", "end 12"])
        self.assertTrue((self.out / "c11.mp4").exists() and (self.out / "c12.mp4").exists())
        rows = [json.loads(x) for x in (self.out / "_log.jsonl").read_text().splitlines()]
        self.assertEqual([r.get("event") for r in rows if "event" in r], ["gpu_yield", "gpu_resume"])


if __name__ == "__main__":
    unittest.main()

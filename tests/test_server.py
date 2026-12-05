"""The local job server against the fake renderer (real worker subprocesses, no GPU, no torch; gpu.lock is a real
flock in a temp TFLAB_STATE):

    uv run --with aiohttp==3.13.3 python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import aiohttp
from aiohttp.test_utils import TestClient, TestServer

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ARGS = {"images": ["My Style.PNG"], "n_seconds": 4}


class ServerTest(unittest.IsolatedAsyncioTestCase):
    env = {}

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ.update(TFLAB_STATE=self.tmp.name, TFLAB_TOKEN=TOKEN, TFLAB_RENDERER="tests.fake_renderer:renderer",
                          TFLAB_CANCEL_KILL_S="1", TFLAB_RESPAWN_S="0.1", TFLAB_GPU_POLL_S="0.1", **self.env)
        os.environ.pop("FAKE_BOOT_FAIL", None) if "FAKE_BOOT_FAIL" not in self.env else None
        await self.start()

    async def start(self):
        from tflab import server

        self.app = server.make_app(server.Config())
        self.srv = self.app[server.SERVER]
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        await self.until(lambda: self.srv.worker_state != "booting")

    async def asyncTearDown(self):
        await self.client.close()
        self.tmp.cleanup()
        for k in self.env:
            os.environ.pop(k, None)

    async def until(self, cond, timeout=15.0):
        t = time.time()
        while not cond():
            if time.time() - t > timeout:
                raise AssertionError("timed out waiting")
            await asyncio.sleep(0.05)

    async def submit(self, args=None, files=None, headers=AUTH, meta=None):
        form = aiohttp.MultipartWriter("form-data")
        p = form.append(json.dumps(ARGS if args is None else args), {"Content-Type": "application/json"})
        p.set_content_disposition("form-data", name="args")
        if meta is not None:
            p = form.append(json.dumps(meta), {"Content-Type": "application/json"})
            p.set_content_disposition("form-data", name="meta")
        files = {"My Style.PNG": b"png-bytes"} if files is None else files
        for k, v in files.items() if isinstance(files, dict) else files:
            p = form.append(v, {"Content-Type": "application/octet-stream"})
            # what httpx (WZRD's client) sends: the raw filename, only " CR LF escaped (aiohttp would %-quote it)
            p.set_content_disposition("form-data", quote_fields=False, name="file", filename=k.replace('"', "%22"))
        r = await self.client.post("/v1/render", data=form, headers=headers)
        return r.status, await r.json()

    async def wait_done(self, job_id, timeout=20.0):
        t = time.time()
        while time.time() - t < timeout:
            r = await self.client.get(f"/v1/jobs/{job_id}", params={"wait": "5"}, headers=AUTH)
            st = await r.json()
            if st["state"] in ("done", "error", "cancelled"):
                return st
        raise AssertionError(f"job {job_id} never finished")


class Basics(ServerTest):
    async def test_auth(self):
        r = await self.client.get("/v1/health")
        self.assertEqual((r.status, await r.json()), (401, {"error": "unauthorized"}))
        r = await self.client.get("/v1/health", headers={"Authorization": "Bearer nope"})
        self.assertEqual(r.status, 401)

    async def test_health(self):
        r = await self.client.get("/v1/health", headers=AUTH)
        h = await r.json()
        self.assertEqual(set(h), {"ok", "gpu", "busy", "queue", "worker", "commit", "vram_free_gb", "gpu_holder"})
        # no job yet: the worker boots on demand
        self.assertEqual((h["ok"], h["busy"], h["queue"], h["worker"], h["gpu_holder"]), (True, False, 0, "idle", None))
        self.assertIsNone(self.srv.worker)

    async def test_validation_400_nothing_queued(self):
        status, body = await self.submit(args={"images": ["missing.png"], "bogus": 1})
        self.assertEqual(status, 400)
        self.assertIn("unknown arg 'bogus'", body["error"])
        self.assertEqual(self.srv.store.queued(), [])
        self.assertEqual(list((Path(self.tmp.name) / "jobs").iterdir()), [])

    async def test_not_multipart_400(self):
        r = await self.client.post("/v1/render", data={"args": "{}"}, headers=AUTH)  # urlencoded
        self.assertEqual(r.status, 400)
        self.assertIn("multipart", (await r.json())["error"])

    async def test_duplicate_keys_400(self):
        status, body = await self.submit(files=[("My Style.PNG", b"x"), ("My Style.PNG", b"y")])
        self.assertEqual((status, body), (400, {"error": "duplicate files key 'My Style.PNG'"}))

    async def test_roundtrip(self):
        files = {"My Style.PNG": b"png-bytes", 'dir/odd "name" (1).gif': b"x" * (5 << 20)}
        status, sub = await self.submit(args={**ARGS, "control_input": 'dir/odd "name" (1).gif'}, files=files)
        self.assertEqual(status, 200)
        self.assertEqual(sub["queue_position"], 0)
        st = await self.wait_done(sub["job_id"])
        self.assertEqual(st["state"], "done", st)
        r = await self.client.get(f"/v1/jobs/{sub['job_id']}/result", headers=AUTH)
        res = await r.json()
        self.assertEqual(set(res), {"request_id", "outputs", "params", "info", "timings"})
        self.assertEqual(set(res["timings"]), {"prep_s", "queue_s", "render_s", "total_s", "cold_start", "boot_s",
                                               "restore_s"})
        self.assertTrue(res["timings"]["cold_start"])
        self.assertIsNone(res["timings"]["restore_s"])
        for name, o in res["outputs"].items():
            self.assertEqual(o["url"], f"/v1/jobs/{sub['job_id']}/files/{name}")
            f = await self.client.get(o["url"], headers=AUTH)
            self.assertEqual(f.status, 200)
            self.assertEqual(f.headers["Content-Type"], "video/mp4")
            self.assertEqual(await f.read(), f"{name}:{sorted(files)}".encode())  # keys round-trip verbatim
        r = await self.client.get(f"/v1/jobs/{sub['job_id']}/files/nope", headers=AUTH)
        self.assertEqual(r.status, 404)
        _, sub2 = await self.submit()
        await self.wait_done(sub2["job_id"])
        r = await self.client.get(f"/v1/jobs/{sub2['job_id']}/result", headers=AUTH)
        self.assertFalse((await r.json())["timings"]["cold_start"])

    async def test_unknown_job_404(self):
        for path in ("/v1/jobs/x", "/v1/jobs/x/result", "/v1/jobs/x/files/output_video"):
            r = await self.client.get(path, headers=AUTH)
            self.assertEqual(r.status, 404, path)
        r = await self.client.post("/v1/jobs/x/cancel", headers=AUTH)
        self.assertEqual(r.status, 404)

    async def test_fifo_queue_position_and_409(self):
        ids = [(await self.submit(args={**ARGS, "seed": 5}))[1]["job_id"] for _ in range(3)]
        await self.until(lambda: self.srv.running == ids[0])
        pos = [(await (await self.client.get(f"/v1/jobs/{j}", headers=AUTH)).json())["queue_position"] for j in ids]
        self.assertEqual(pos, [0, 0, 1])
        r = await self.client.get(f"/v1/jobs/{ids[2]}/result", headers=AUTH)
        self.assertEqual((r.status, (await r.json())["state"]), (409, "queued"))
        for j in ids[1:]:
            await self.client.post(f"/v1/jobs/{j}/cancel", headers=AUTH)
        st = await self.wait_done(ids[0])
        self.assertEqual(st["state"], "done")
        self.assertIsNone(st["queue_position"])

    async def test_long_poll(self):
        _, sub = await self.submit(args={**ARGS, "seed": 5})
        await self.until(lambda: self.srv.running == sub["job_id"])
        t = time.time()
        r = await self.client.get(f"/v1/jobs/{sub['job_id']}", params={"wait": "30"}, headers=AUTH)
        self.assertLess(time.time() - t, 5)  # returned on the next stage change
        self.assertEqual((await r.json())["state"], "running")
        await self.client.post(f"/v1/jobs/{sub['job_id']}/cancel", headers=AUTH)

    async def test_cancel_queued_and_running_soft(self):
        _, a = await self.submit(args={**ARGS, "seed": 5})
        _, b = await self.submit()
        await self.until(lambda: self.srv.running == a["job_id"])
        r = await self.client.post(f"/v1/jobs/{b['job_id']}/cancel", headers=AUTH)
        self.assertEqual((await r.json())["state"], "cancelled")
        pid = self.srv.worker.pid
        r = await self.client.post(f"/v1/jobs/{a['job_id']}/cancel", headers=AUTH)
        self.assertEqual((await r.json())["state"], "running")
        st = await self.wait_done(a["job_id"])
        self.assertEqual(st["state"], "cancelled")
        self.assertEqual(self.srv.worker.pid, pid)  # soft: same worker
        r = await self.client.post(f"/v1/jobs/{a['job_id']}/cancel", headers=AUTH)
        self.assertEqual((await r.json())["state"], "cancelled")  # idempotent
        _, c = await self.submit()
        self.assertEqual((await self.wait_done(c["job_id"]))["state"], "done")

    async def test_cancel_running_hard(self):
        _, a = await self.submit(args={**ARGS, "seed": 4})  # ignores interrupts
        await self.until(lambda: self.srv.running == a["job_id"])
        pid = self.srv.worker.pid
        await self.client.post(f"/v1/jobs/{a['job_id']}/cancel", headers=AUTH)
        self.assertEqual((await self.wait_done(a["job_id"]))["state"], "cancelled")
        _, b = await self.submit()
        self.assertEqual((await self.wait_done(b["job_id"]))["state"], "done")
        self.assertNotEqual(self.srv.worker.pid, pid)

    async def test_oom_keeps_worker(self):
        _, a = await self.submit(args={**ARGS, "seed": 1})
        st = await self.wait_done(a["job_id"])
        self.assertEqual(st["state"], "error")
        self.assertTrue(st["error"].startswith("OutOfMemoryError: "), st["error"])
        self.assertTrue((Path(self.tmp.name) / "jobs" / a["job_id"] / "error.txt").exists())
        _, b = await self.submit()
        self.assertEqual((await self.wait_done(b["job_id"]))["state"], "done")
        pids = [self.srv.store.get(j["job_id"])["worker_pid"] for j in (a, b)]
        self.assertEqual(pids[0], pids[1])

    async def test_poison_and_crash_respawn(self):
        for seed, want in ((2, "GpuPoisoned: "), (3, "worker died (exit 7)")):
            _, a = await self.submit(args={**ARGS, "seed": seed})
            st = await self.wait_done(a["job_id"])
            self.assertEqual(st["state"], "error")
            self.assertTrue(st["error"].startswith(want), st["error"])
            _, b = await self.submit()
            self.assertEqual((await self.wait_done(b["job_id"]))["state"], "done")
            pids = [self.srv.store.get(j["job_id"])["worker_pid"] for j in (a, b)]
            self.assertNotEqual(pids[0], pids[1])

    async def test_api_restart_recovers(self):
        _, a = await self.submit(args={**ARGS, "seed": 4})
        _, b = await self.submit()
        await self.until(lambda: self.srv.running == a["job_id"])
        self.srv.worker.kill()  # what systemd's control-group kill does to the worker
        self.srv.closing = True
        await self.client.close()
        self.srv.store.db.execute("UPDATE jobs SET state='running' WHERE id=?", (a["job_id"],))
        await self.start()
        st = await self.wait_done(a["job_id"])
        self.assertEqual((st["state"], st["error"]), ("error", "worker restarted"))
        self.assertEqual((await self.wait_done(b["job_id"]))["state"], "done")

    async def test_retention(self):
        _, a = await self.submit()
        await self.wait_done(a["job_id"])
        self.srv.store.update(a["job_id"], finished_at=time.time() - 25 * 3600)
        self.srv.sweep()
        r = await self.client.get(f"/v1/jobs/{a['job_id']}/result", headers=AUTH)
        self.assertEqual(r.status, 404)
        self.assertFalse((Path(self.tmp.name) / "jobs" / a["job_id"]).exists())


class WorkerDown(ServerTest):
    env = {"FAKE_BOOT_FAIL": "1"}

    async def start(self):
        from tflab import server

        self.app = server.make_app(server.Config())
        self.srv = self.app[server.SERVER]
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()

    async def test_down_fails_jobs_at_once(self):
        status, a = await self.submit()  # boots the worker on demand: 3 boot failures → down → the queued job fails
        self.assertEqual(status, 200)
        st = await self.wait_done(a["job_id"], timeout=30)
        self.assertEqual(st["state"], "error")
        self.assertTrue(st["error"].startswith("worker down: "), st["error"])
        h = await (await self.client.get("/v1/health", headers=AUTH)).json()
        self.assertEqual((h["ok"], h["worker"]), (True, "down"))
        status, b = await self.submit()  # while down: accepted, failed at once
        self.assertEqual(status, 200)
        st = await self.wait_done(b["job_id"])
        self.assertTrue(st["error"].startswith("worker down: "), st["error"])


class Lifecycle(ServerTest):
    """Worker on demand, idle exit, waiting for a GPU held by another process (gpu.want), the queue view + reorder."""
    env = {"TFLAB_WORKER_IDLE_S": "0.5"}

    def hold_gpu(self):
        """Another process's gpu.lock (a lab batch): a flock on its own open file, which the worker can't take."""
        f = open(Path(self.tmp.name) / "gpu.lock", "a+")  # noqa: SIM115
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.truncate(0)
        f.write(f"{os.getpid()}\n")
        f.flush()
        return f

    async def health(self):
        return await (await self.client.get("/v1/health", headers=AUTH)).json()

    async def test_boot_on_demand_and_idle_exit(self):
        from tflab import local

        self.assertEqual((await self.health())["worker"], "idle")
        _, a = await self.submit()
        self.assertEqual((await self.wait_done(a["job_id"]))["state"], "done")
        await self.until(lambda: self.srv.worker is None and self.srv.worker_state == "idle", timeout=10)
        self.assertIsNone(local.lock_holder(Path(self.tmp.name) / "gpu.lock"))  # released with the worker
        self.assertEqual(self.srv.boot_fails, [])
        _, b = await self.submit()  # boots again
        self.assertEqual((await self.wait_done(b["job_id"]))["state"], "done")

    async def test_waiting_gpu_then_runs_and_drops_want(self):
        want = Path(self.tmp.name) / "gpu.want"
        lock = self.hold_gpu()
        _, a = await self.submit()
        await self.until(lambda: self.srv.worker_state == "waiting_gpu")
        self.assertTrue(want.exists())
        h = await self.health()
        self.assertEqual((h["worker"], h["queue"], h["busy"]), ("waiting_gpu", 1, False))
        self.assertIn("python", h["gpu_holder"])
        await asyncio.sleep(1.0)  # ≈ 10 polls: never a boot failure, never down, the job stays queued
        self.assertEqual((self.srv.worker_state, self.srv.boot_fails), ("waiting_gpu", []))
        self.assertEqual((await (await self.client.get(f"/v1/jobs/{a['job_id']}", headers=AUTH)).json())["state"],
                         "queued")
        lock.close()  # the batch yields
        self.assertEqual((await self.wait_done(a["job_id"]))["state"], "done")
        self.assertTrue(want.exists())  # kept while the worker holds the card
        await self.until(lambda: self.srv.worker is None, timeout=10)  # idle exit
        self.assertFalse(want.exists())

    async def test_waiting_gpu_cancelled_job_drops_want(self):
        want = Path(self.tmp.name) / "gpu.want"
        lock = self.hold_gpu()
        _, a = await self.submit()
        await self.until(lambda: want.exists())
        await self.client.post(f"/v1/jobs/{a['job_id']}/cancel", headers=AUTH)
        await self.until(lambda: not want.exists() and self.srv.worker_state == "idle")
        lock.close()

    async def test_lock_taken_after_the_look_is_not_a_boot_failure(self):
        from tflab import local

        lock = self.hold_gpu()
        with mock.patch.object(local, "lock_holder", lambda path=None: None):  # the API sees it free: worker exits 75
            _, a = await self.submit()
            await asyncio.sleep(1.0)
            self.assertEqual(self.srv.boot_fails, [])
            self.assertNotEqual(self.srv.worker_state, "down")
        lock.close()
        self.assertEqual((await self.wait_done(a["job_id"]))["state"], "done")

    async def test_queue_view_meta_and_order(self):
        lock = self.hold_gpu()  # nothing dispatches: the queue stays put
        ids = []
        for i in range(3):
            _, sub = await self.submit(meta={"client": "wzrd", "label": f"job {i}", "extra": 1})
            ids.append(sub["job_id"])
        q = await (await self.client.get("/v1/queue", headers=AUTH)).json()
        self.assertEqual(set(q), {"running", "queued", "worker", "gpu_holder"})
        self.assertIsNone(q["running"])
        self.assertEqual([j["job_id"] for j in q["queued"]], ids)
        self.assertEqual(set(q["queued"][0]), {"job_id", "state", "stage", "step", "total", "queue_position", "client",
                                               "label", "created_at", "started_at"})
        self.assertEqual([(j["queue_position"], j["client"], j["label"]) for j in q["queued"]],
                         [(0, "wzrd", "job 0"), (1, "wzrd", "job 1"), (2, "wzrd", "job 2")])
        self.assertEqual(q["worker"], "waiting_gpu")
        r = await self.client.post("/v1/queue/order", json={"order": [ids[2], "unknown", ids[0]]}, headers=AUTH)
        self.assertEqual((await r.json())["order"], [ids[2], ids[0], ids[1]])
        _, d = await self.submit()  # a later job still lands at the end
        self.assertIsNone(self.srv.store.get(d["job_id"])["client"])
        self.assertEqual(self.srv.store.queued(), [ids[2], ids[0], ids[1], d["job_id"]])
        st = await (await self.client.get(f"/v1/jobs/{ids[2]}", headers=AUTH)).json()
        self.assertEqual(st["queue_position"], 0)
        r = await self.client.post("/v1/queue/order", json={"order": "nope"}, headers=AUTH)
        self.assertEqual(r.status, 400)
        lock.close()
        for j in (ids[2], ids[0], ids[1], d["job_id"]):
            self.assertEqual((await self.wait_done(j))["state"], "done")
        started = [self.srv.store.get(j)["started_at"] for j in (ids[2], ids[0], ids[1], d["job_id"])]
        self.assertEqual(started, sorted(started))


if __name__ == "__main__":
    unittest.main()

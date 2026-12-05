"""Which weights a render loads, loaded in parallel, and evicted when the next job needs the room.

`ModelManager` is the one registry of the GPU models a render keeps between jobs: the native stack
(checkpoint + LCM LoRA + VAE + CLIP text + motion module), CLIP vision + IP-Adapter, ControlNets, the
preprocessor detectors with weights, ESRGAN and RIFE. Each model is a `Need`: a string key, a loader, the files
it reads. The job's needs come from its resolved args (`pipeline.job_needs`, which mirrors `texture_flow`'s own
conditions); `Models` (tflab/native/render.py) and the leaf steps fetch their model with `get(need)`.

Per job (`texture_flow` on the native path):

  begin(needs)   evict what the job doesn't need if the projection (resident + new + headroom) is over the budget,
                 LRU first, then start every missing load on a thread pool: the loads overlap each other and the
                 job's CPU steps 2–5 (file reads, unpickling and H2D copies release the GIL)
  get(need)      the model, waiting for its load (or loading it now, in this thread, if nobody started it)
  wait_all()     block until every started load is done (before the sampler: see below)
  finish()       close the pool (no idle threads left in a GPU snapshot) → the job's report for `info["models"]`

Without `begin` (native/slices.py, the ComfyUI path's leaf models) `get` simply loads on first use.

Budget: `budget_gb` / `headroom_gb` (constructor, env TEXTUREFLOW_MODEL_BUDGET_GB / TEXTUREFLOW_MODEL_HEADROOM_GB,
lab exp knobs model_budget_gb / model_headroom_gb). Default budget 95 % of the card, headroom (the render's own
working memory) max(8 GB, 25 % of the card); on the 96 GB RTX PRO 6000 that is ≈ 67 GB of models before anything
is evicted. A model's size is measured after it loads (its parameters + buffers on the GPU) and remembered by key;
before its first load the projection uses its files' size on disk. A model the current job needs is never evicted
(the job then runs over budget, with a warning). `caps` limits resident models per kind regardless of the budget:
default one checkpoint stack at a time (TEXTUREFLOW_MAX_CHECKPOINTS), as `Models.stack` always did.

Thread-safety (checked, 2026-10-22): `with torch.device(...)` (how the loaders build modules on the GPU) is a torch
function mode, and torch keeps that mode stack per thread, so each loader's device context stays in its own thread.
`torch.inference_mode` / grad mode are per thread too: the pool threads take the mode of the thread that called
`begin`. One future per key: a model is never built twice. The loaders' first imports (diffusers, transformers,
the detector packs) run in the calling thread first (`Need.pre`), not concurrently. Random init during loads draws
from torch's global generators, which `sample`'s `torch.manual_seed(seed)` noise also uses, so `texture_flow`
calls `wait_all()` before the first pass samples: no load is running while the noise is drawn.
"""

from __future__ import annotations

import contextlib
import gc
import itertools
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass
from typing import Any, Callable

GB = 1e9


@dataclass(frozen=True, eq=False)
class Need:
    """One model a job uses. `key` = "<kind>:<name>" (kind: stack, ipadapter, controlnet, detector, esrgan, rife)."""
    key: str
    load: Callable[[], Any]
    files: tuple[str, ...] = ()                     # what it reads: the size estimate before its first load
    pre: Callable[[], None] | None = None           # run in the calling thread before a background load (imports)
    drop: Callable[[Any], None] | None = None       # on eviction, besides forgetting it (a leaf cache entry)
    measure: Callable[[Any], Any] | None = None     # the objects whose GPU parameters + buffers count (default: all)

    @property
    def kind(self) -> str:
        return self.key.split(":", 1)[0]


@dataclass(eq=False)
class _Slot:
    need: Need
    future: Future
    nbytes: int = 0
    used: int = 0


def gpu_bytes(obj: Any) -> int:
    """Bytes of CUDA parameters + buffers of every nn.Module reachable from `obj` (attributes, lists, tuples,
    dicts; shared tensors counted once). Plain tensors (per-render state) don't count."""
    import torch

    seen, ptrs, total = set(), set(), 0
    todo = [(obj, 0)]
    while todo:
        o, depth = todo.pop()
        if o is None or isinstance(o, (str, bytes, int, float, bool, type)) or id(o) in seen or depth > 6:
            continue
        seen.add(id(o))
        if isinstance(o, torch.nn.Module):
            for t in itertools.chain(o.parameters(), o.buffers()):
                if t.is_cuda and t.data_ptr() not in ptrs:
                    ptrs.add(t.data_ptr())
                    total += t.numel() * t.element_size()
            continue
        if isinstance(o, torch.Tensor):
            continue
        if isinstance(o, dict):
            children = list(o.values()) if len(o) < 10_000 else []
        elif isinstance(o, (list, tuple, set)):
            children = list(o) if len(o) < 10_000 else []
        elif hasattr(o, "__dict__"):
            children = list(vars(o).values())
        else:
            continue
        todo.extend((c, depth + 1) for c in children)
    return total


def _env_gb(name: str) -> float | None:
    v = os.environ.get(name)
    return float(v) if v else None


class ModelManager:
    """The models resident in this process, keyed by `Need.key` (module docstring). `log`: one line per load /
    eviction (default print)."""

    def __init__(self, budget_gb: float | None = None, headroom_gb: float | None = None, workers: int = 8,
                 caps: dict[str, int] | None = None, log: Callable[[str], None] | None = None):
        self.budget_gb = budget_gb if budget_gb is not None else _env_gb("TEXTUREFLOW_MODEL_BUDGET_GB")
        self.headroom_gb = headroom_gb if headroom_gb is not None else _env_gb("TEXTUREFLOW_MODEL_HEADROOM_GB")
        self.workers = workers
        self.caps = caps if caps is not None else {"stack": int(os.environ.get("TEXTUREFLOW_MAX_CHECKPOINTS", 1))}
        self.log = log or (lambda s: print(s, flush=True))
        self._slots: dict[str, _Slot] = {}
        self._sizes: dict[str, int] = {}     # measured bytes by key, kept after eviction (the next estimate)
        self._lock = threading.RLock()
        self._tick = itertools.count(1)
        self._pool: ThreadPoolExecutor | None = None
        self._job: dict | None = None

    # -- state ---------------------------------------------------------------------------------------------------

    def resident(self) -> dict[str, int]:
        """key → measured GPU bytes of every loaded model."""
        with self._lock:
            return {k: s.nbytes for k, s in self._slots.items() if _ok(s.future)}

    def estimate(self, need: Need) -> int:
        """Projected GPU bytes of `need`: measured on an earlier load, else its files' size on disk."""
        if need.key in self._sizes:
            return self._sizes[need.key]
        return sum(os.path.getsize(f) for f in need.files if os.path.exists(f))

    def limits(self, budget_gb: float | None = None, headroom_gb: float | None = None) -> tuple[float, float]:
        """(budget, headroom) in bytes: the per-call override, else the manager's setting, else the card's default."""
        import torch

        total = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else 0
        budget = budget_gb if budget_gb is not None else self.budget_gb
        headroom = headroom_gb if headroom_gb is not None else self.headroom_gb
        budget = budget * GB if budget is not None else (0.95 * total if total else float("inf"))
        headroom = headroom * GB if headroom is not None else max(8 * GB, 0.25 * total) if total else 0.0
        return budget, headroom

    # -- a job ---------------------------------------------------------------------------------------------------

    def begin(self, needs: list[Need], *, prefetch: bool = True, budget_gb: float | None = None,
              headroom_gb: float | None = None) -> None:
        """Start a job that will use `needs`: make room (evict), then start every missing load in the background
        (`prefetch`; False = each loads at its first `get`, in the caller's thread, as before the manager)."""
        import torch

        self.finish()  # a job an exception left open
        uniq = list({n.key: n for n in needs}.values())
        budget, headroom = self.limits(budget_gb, headroom_gb)
        self._job = {"t0": time.perf_counter(), "t_end": None, "needed": [n.key for n in uniq], "prefetch": prefetch,
                     "loaded": [], "evicted": [], "unplanned": [], "waited_s": 0.0,
                     "budget_gb": round(budget / GB, 2), "headroom_gb": round(headroom / GB, 2)}
        with self._lock:
            for n in uniq:
                if n.key in self._slots:
                    self._slots[n.key].used = next(self._tick)
            missing = [n for n in uniq if n.key not in self._slots]
            self._make_room({n.key for n in uniq}, missing, budget, headroom)
            if not (prefetch and missing):
                return
            for n in missing:
                if n.pre:
                    n.pre()
            self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="tf-load")
            modes = (torch.is_inference_mode_enabled(), torch.is_grad_enabled())
            for n in missing:
                self._pool.submit(self._register(n, modes)[1])

    def get(self, need: Need) -> Any:
        """The loaded model: waits for a background load, or loads it now in this thread."""
        run = None
        with self._lock:
            slot = self._slots.get(need.key)
            if slot is None:
                if self._job is not None and need.key not in self._job["needed"]:
                    self._job["unplanned"].append(need.key)
                self._make_room({need.key}, [need], float("inf"), 0.0)  # caps only
                slot, run = self._register(need, None)
            slot.used = next(self._tick)
        if run is not None:
            run()  # outside the lock: a load takes seconds
        if not slot.future.done():
            t = time.perf_counter()
            slot.future.result()
            if self._job is not None:
                self._job["waited_s"] += time.perf_counter() - t
        return slot.future.result()

    def background(self, fn: Callable[[], Any]) -> Future:
        """`fn` in a thread of its own while a job prefetches (a loader's independent sub-load: the motion module
        beside its checkpoint), else run now. Its own thread, not the pool: a loader waiting on a pool task could
        starve it. Same inference / grad mode as the calling thread."""
        import torch

        fut: Future = Future()
        modes = (torch.is_inference_mode_enabled(), torch.is_grad_enabled())

        def run():
            try:
                with _modes(modes):
                    fut.set_result(fn())
            except BaseException as e:  # noqa: BLE001 — handed to whoever waits on it
                fut.set_exception(e)

        if self._pool is None:
            fut.set_result(fn())
        else:
            threading.Thread(target=run, name="tf-load-sub", daemon=True).start()
        return fut

    def wait_all(self) -> None:
        """Block until every started load has finished (successfully or not)."""
        with self._lock:
            pending = [s.future for s in self._slots.values() if not s.future.done()]
        if pending:
            t = time.perf_counter()
            wait_futures(pending)
            if self._job is not None:
                self._job["waited_s"] += time.perf_counter() - t

    def finish(self) -> dict:
        """End the job: wait for its loads, close the pool, re-measure what it used → its report (empty if none)."""
        if self._job is None:
            return {}
        self.wait_all()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        job, self._job = self._job, None
        with self._lock:
            for k in job["needed"]:
                s = self._slots.get(k)
                if s is not None and _ok(s.future):
                    s.nbytes = self._measure(s.need, s.future.result())
                    self._sizes[k] = s.nbytes
            resident = sum(s.nbytes for s in self._slots.values() if _ok(s.future))
        bg = [x for x in job["loaded"] if x["background"]]
        loaded = [{k: v for k, v in x.items() if k != "t_end"} for x in job["loaded"]]
        return {"prefetch": job["prefetch"], "needed": job["needed"], "loaded": loaded,
                "evicted": job["evicted"], "unplanned": job["unplanned"],
                "load_wall_s": round(max(x["t_end"] for x in bg) - job["t0"], 2) if bg else None,
                "load_sum_s": round(sum(x["s"] for x in loaded), 2),
                "waited_s": round(job["waited_s"], 2), "resident_gb": round(resident / GB, 2),
                "budget_gb": job["budget_gb"], "headroom_gb": job["headroom_gb"]}

    def clear(self) -> None:
        """Unload everything (lab.py's `_free_lab`) and hand the cached VRAM back to the driver."""
        import torch

        self.finish()
        with self._lock:
            for s in list(self._slots.values()):
                self._evict(s, "clear", log=False)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- internals -----------------------------------------------------------------------------------------------

    def _make_room(self, needed: set[str], missing: list[Need], budget: float, headroom: float) -> None:
        import torch

        evicted = False
        for kind, cap in self.caps.items():  # per-kind caps (one checkpoint stack), whatever the budget
            incoming = sum(n.kind == kind for n in missing)
            held = [s for k, s in self._slots.items() if s.need.kind == kind and _ok(s.future)]
            for s in sorted((s for s in held if s.need.key not in needed), key=lambda s: s.used):
                if len(held) + incoming <= cap:
                    break
                self._evict(s, f"cap {kind}={cap}")
                held.remove(s)
                evicted = True
        resident = sum(s.nbytes for s in self._slots.values() if _ok(s.future))
        projected = resident + sum(self.estimate(n) for n in missing) + headroom
        for s in sorted((s for s in self._slots.values() if s.need.key not in needed and _ok(s.future)),
                        key=lambda s: s.used):
            if projected <= budget:
                break
            projected -= s.nbytes
            self._evict(s, f"budget {budget / GB:.1f} GB")
            evicted = True
        if projected > budget:
            self.log(f"[models] over budget: {projected / GB:.1f} GB projected (incl. {headroom / GB:.1f} GB headroom)"
                     f" > {budget / GB:.1f} GB, nothing left this job doesn't need")
        if evicted:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _evict(self, slot: _Slot, why: str, log: bool = True) -> None:
        key = slot.need.key
        self._slots.pop(key, None)
        value = slot.future.result() if _ok(slot.future) else None
        if slot.need.drop and value is not None:
            slot.need.drop(value)
        if self._job is not None:
            self._job["evicted"].append({"key": key, "gb": round(slot.nbytes / GB, 2), "why": why})
        if log:
            self.log(f"[models] evicted {key} ({slot.nbytes / GB:.2f} GB, {why})")

    def _measure(self, need: Need, value: Any) -> int:
        return gpu_bytes(need.measure(value) if need.measure else value)

    def _register(self, need: Need, modes: tuple[bool, bool] | None) -> tuple[_Slot, Callable[[], None]]:
        """`need`'s slot (its future: one per key) + the function that loads it: on the pool with `modes`, or in
        the calling thread (`modes` None), where a failed load raises."""
        slot = _Slot(need, Future(), used=next(self._tick))
        self._slots[need.key] = slot
        background = modes is not None

        def run():
            t = time.perf_counter()
            try:
                with _modes(modes) if background else contextlib.nullcontext():
                    value = need.load()
                slot.nbytes = self._measure(need, value)
            except BaseException as e:  # noqa: BLE001 — handed to `get`; the key can be retried by a later job
                with self._lock:
                    if self._slots.get(need.key) is slot:
                        del self._slots[need.key]
                slot.future.set_exception(e)
                return
            t_end = time.perf_counter()
            self._sizes[need.key] = slot.nbytes
            if self._job is not None:
                self._job["loaded"].append({"key": need.key, "s": round(t_end - t, 2),
                                            "gb": round(slot.nbytes / GB, 2), "background": background, "t_end": t_end})
            self.log(f"[models] loaded {need.key}: {slot.nbytes / GB:.2f} GB in {t_end - t:.2f} s"
                     + (" (background)" if background else ""))
            slot.future.set_result(value)

        return slot, run


def _ok(f: Future) -> bool:
    return f.done() and not f.cancelled() and f.exception() is None


@contextlib.contextmanager
def _modes(modes: tuple[bool, bool]):
    """Enter (inference_mode, grad_enabled) in this thread: both are thread-local in torch."""
    import torch

    inference, grad = modes
    with torch.inference_mode() if inference else contextlib.nullcontext(), torch.set_grad_enabled(grad):
        yield

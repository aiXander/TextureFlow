"""Render a folder of config JSONs on the local GPU into one flat, downloadable folder: `<id>.mp4` (output_video)
+ `<id>.json` (the config, the resolved params incl. seed, info, timings) per render. Resumable: a config whose
mp4 + json exist is skipped, so re-running after a crash or Ctrl-C carries on. One process, one booted Renderer,
renders in filename order. Configs: `experiments/<plan>/make_configs.py` (schema in its docstring).

    PY=~/.local/share/textureflow/venv/bin/python
    $PY tools/local_batch.py experiments/explore01/configs results/explore01 --dry-run   # validate + estimate (CPU)
    $PY tools/local_batch.py experiments/explore01/configs results/explore01 --budget-h 6

`--budget-h`: stop starting renders once the next one's estimate, rescaled by the measured/estimated ratio of the
renders so far, would end past the budget (counted from this invocation's start). Configs are tier-sorted, so the
budget cuts tier 3 first. OOM: logged to `<id>.error.json`, cache emptied, carry on. A poisoned CUDA context
exits 3 (re-run to resume; the failed config is retried once, then skipped via its error file).

Optional config keys beyond the explore01 schema: `exp` (lab-only knobs, `tflab/exp.py`; `--comfy` boots the ComfyUI
nodes for knobs outside `pipeline.NATIVE_KNOBS`), `subdir` (output goes to `<out>/<subdir>/`). `files` paths may be
absolute (so a `git archive` snapshot can render media from the live tree). `--watch`: keep the booted renderer and
poll the configs folder (recursively) for new configs, for live iteration (Ctrl-C to stop).

Yields the GPU to the job server: whenever `$TFLAB_STATE/gpu.want` exists (WZRD's hub wants the desktop:
`deploy/local/textureflow-ctl start` touches it), the batch finishes the render it is on, unloads its models, releases
`gpu.lock`, and waits until the file is gone (`textureflow-ctl stop`), then re-takes the lock and carries on (models
reload on the next render). Checked between renders and in `--watch`'s idle loop, never mid-render.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


WANT_POLL_S = 5.0


def free_gpu() -> dict:
    """Unload every model this process holds (lab.py's `_free_lab` without ComfyUI's own manager unless loaded) and
    hand the cached VRAM back, so the job server's worker gets the card. The CUDA context itself stays (≈ 0.5 GB)."""
    import gc

    import torch

    from tflab import pipeline

    pipeline.model_manager().clear()
    pipeline._CACHE.clear()
    for m in list(sys.modules.values()):  # the vendored controlnet_aux detector cache
        detectors = getattr(m, "_DETECTORS", None)
        if isinstance(detectors, dict):
            detectors.clear()
    if "comfy.model_management" in sys.modules:
        sys.modules["comfy.model_management"].unload_all_models()
    gc.collect()
    torch.cuda.empty_cache()
    return {"reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
            "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2)}


def yield_gpu(lock, want: Path, take_lock, free=None, log=None, poll_s: float | None = None):
    """If `want` exists: `free()`, close (= release) `lock`, wait until `want` is gone, then `take_lock()` again
    (retrying while someone else still holds it) and return the new lock. Otherwise return `lock` unchanged."""
    if not want.exists():
        return lock
    poll_s = WANT_POLL_S if poll_s is None else poll_s
    t0 = time.time()
    vram = free() if free else None
    lock.close()
    _note(log, {"event": "gpu_yield", "vram_after_free": vram, "at": time.strftime("%H:%M:%S")},
          f"gpu.want: GPU handed to the job server (lock released, VRAM after free {vram}); waiting for {want} to go")
    told = False
    while True:
        while want.exists():
            time.sleep(poll_s)
        try:
            lock = take_lock()
            break
        except Exception as e:  # noqa: BLE001 (local.GpuBusy: the server is still shutting down)
            if not told:
                print(f"gpu.want gone but {e}; retrying until it is free", flush=True)
                told = True
            time.sleep(poll_s)
    _note(log, {"event": "gpu_resume", "waited_s": round(time.time() - t0, 1), "at": time.strftime("%H:%M:%S")},
          f"gpu.want gone: lock re-taken after {time.time() - t0:.0f}s, resuming")
    return lock


def _note(log, row: dict, msg: str) -> None:
    print(msg, flush=True)
    if log:
        log.write(json.dumps(row, default=str) + "\n")
        log.flush()


def load(cfg_dir: Path) -> list[dict]:
    """A minimal config is `{"args": {...}, "files": {name: path}}`; the bookkeeping keys get defaults."""
    cfgs = []
    for p in sorted(cfg_dir.rglob("*.json")):
        c = json.loads(p.read_text())
        for k, v in {"id": p.stem, "group": "", "intent": "", "varies": {}, "anchor": None, "est_s": 120,
                     "files": {}}.items():
            c.setdefault(k, v)
        cfgs.append(c)
    return cfgs


def dest(out: Path, c: dict) -> Path:
    return out / c["subdir"] if c.get("subdir") else out


def files_of(c: dict) -> dict[str, bytes]:
    return {k: (ROOT / p).read_bytes() for k, p in c["files"].items()}


def dry_run(cfgs: list[dict]) -> None:
    from tflab import contract

    spec = contract.load_spec()
    bad = 0
    for c in cfgs:
        try:
            v = contract.resolve_args(dict(c["args"]), spec, files_of(c))
            fw, fh = contract.first_pass_size(**v)
            print(f"ok  {c['id']:<55} first {fw}x{fh} → out {v['output_width']}x{v['output_height']} "
                  f"{v['n_seconds']:>4}s  est {c['est_s']:>4}s")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"BAD {c['id']}: {e}")
    tot = sum(c["est_s"] for c in cfgs)
    print(f"\n{len(cfgs)} configs, {bad} invalid, est {tot / 3600:.2f} h")
    sys.exit(1 if bad else 0)


def write_index(out: Path, cfgs: list[dict]) -> None:
    """ratings.csv (one row per finished render, rating/tags left blank for Xander) — never overwrites ratings."""
    rows = []
    for c in cfgs:
        j = dest(out, c) / f"{c['id']}.json"
        if j.exists():
            r = json.loads(j.read_text())
            rows.append({"id": c["id"], "group": c["group"], "intent": c["intent"],
                         "varies": json.dumps(c["varies"]) if c["varies"] else "", "anchor": c["anchor"] or "",
                         "render_s": r.get("wall_s"), "rating": "", "tags": "", "notes": ""})
    path = out / "ratings.csv"
    if path.exists():  # keep anything already typed in
        old = {r["id"]: r for r in csv.DictReader(path.open())}
        for r in rows:
            for k in ("rating", "tags", "notes"):
                r[k] = old.get(r["id"], {}).get(k, "")
    if rows:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def pending(cfgs: list[dict], out: Path, retry_errors: bool) -> list[dict]:
    todo = [c for c in cfgs if not ((dest(out, c) / f"{c['id']}.mp4").exists()
                                    and (dest(out, c) / f"{c['id']}.json").exists())]
    if not retry_errors:
        todo = [c for c in todo if not (dest(out, c) / f"{c['id']}.error.json").exists()
                or json.loads((dest(out, c) / f"{c['id']}.error.json").read_text()).get("attempts", 1) < 2]
    return todo


def run(cfgs: list[dict], out: Path, budget_h: float | None, retry_errors: bool, cfg_dir: Path | None = None,
        comfy: bool = False) -> None:
    import torch

    from tflab import local, service

    out.mkdir(parents=True, exist_ok=True)
    log = (out / "_log.jsonl").open("a")
    todo = pending(cfgs, out, retry_errors)
    print(f"{len(cfgs) - len(todo)} done/skipped, {len(todo)} to render "
          f"(est {sum(c['est_s'] for c in todo) / 3600:.2f} h)", flush=True)
    if not todo and not cfg_dir:
        write_index(out, cfgs)
        return
    lock = local.gpu_lock()  # held until exit, except while yielding to gpu.want
    want = local.STATE / "gpu.want"
    t_start = time.time()
    r = local.renderer(comfy=comfy)
    r.warmup()
    nv = local.VramPeak()
    est_sum = real_sum = 0.0
    i = 0
    while True:
        t_y = time.time()
        lock = yield_gpu(lock, want, local.gpu_lock, free_gpu, log)  # between renders only
        t_start += time.time() - t_y  # time handed to the job server doesn't count against --budget-h
        if i >= len(todo):
            if not cfg_dir:  # --watch: wait for new configs
                break
            time.sleep(3)
            try:
                cfgs = load(cfg_dir)
            except json.JSONDecodeError:  # a config mid-write
                continue
            todo, i = pending(cfgs, out, retry_errors), 0
            if todo:
                print(f"watch: {len(todo)} new config(s)", flush=True)
            continue
        c = todo[i]
        i += 1
        ratio = real_sum / est_sum if est_sum else 1.0
        elapsed = time.time() - t_start
        if budget_h and elapsed + c["est_s"] * ratio > budget_h * 3600:
            print(f"budget {budget_h} h reached after {elapsed / 3600:.2f} h: stopping before {c['id']} "
                  f"({len(todo) - i + 1} left)", flush=True)
            break
        left = sum(x["est_s"] for x in todo[i - 1:]) * ratio
        print(f"[{i}/{len(todo)}] {c['id']}  est {c['est_s'] * ratio:.0f}s  "
              f"elapsed {elapsed / 3600:.2f} h  remaining≈{left / 3600:.2f} h", flush=True)
        torch.cuda.reset_peak_memory_stats()
        nv.reset()
        t = time.time()
        try:
            res = r.render(dict(c["args"]), files_of(c), exp=c.get("exp"))
        except torch.cuda.OutOfMemoryError as e:
            _error(out, c, e, "oom", log)
            torch.cuda.empty_cache()
            continue
        except service.GpuPoisoned as e:
            _error(out, c, e, "gpu_poisoned", log)
            sys.exit(3)
        except Exception as e:  # noqa: BLE001 (a bad config must not end the night)
            _error(out, c, e, "error", log)
            continue
        wall = time.time() - t
        est_sum, real_sum = est_sum + c["est_s"], real_sum + wall
        d = dest(out, c)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{c['id']}.mp4").write_bytes(res["outputs"]["output_video"]["bytes"])
        meta = {**c, "params": res["params"], "wall_s": round(wall, 1),
                "info": {**res["info"], "peak_vram_nvml_gb": round(nv.peak / 1e9, 2)},
                "timings": res["timings"]}
        (d / f"{c['id']}.json").write_text(json.dumps(meta, indent=2, default=str))
        (d / f"{c['id']}.error.json").unlink(missing_ok=True)
        row = {"id": c["id"], "ok": True, "wall_s": round(wall, 1), "est_s": c["est_s"],
               "stage_s": res["info"].get("stage_s"), "peak_vram_gb": res["info"].get("peak_vram_gb"),
               "nvml_gb": meta["info"]["peak_vram_nvml_gb"], "at": time.strftime("%H:%M:%S")}
        log.write(json.dumps(row, default=str) + "\n")
        log.flush()
        print(f"    done {wall:.0f}s (est {c['est_s']}s), peak {row['peak_vram_gb']} GB alloc / {row['nvml_gb']} "
              "GB nvml", flush=True)
        write_index(out, cfgs)
    nv.close()
    write_index(out, cfgs)
    print(f"finished: {time.time() - t_start:.0f}s this invocation", flush=True)


def _error(out: Path, c: dict, e: BaseException, kind: str, log) -> None:
    dest(out, c).mkdir(parents=True, exist_ok=True)
    p = dest(out, c) / f"{c['id']}.error.json"
    attempts = json.loads(p.read_text()).get("attempts", 0) + 1 if p.exists() else 1
    p.write_text(json.dumps({"id": c["id"], "kind": kind, "error": str(e)[:2000], "attempts": attempts,
                             "traceback": traceback.format_exc()}, indent=2))
    log.write(json.dumps({"id": c["id"], "ok": False, "kind": kind, "error": str(e)[:300],
                          "at": time.strftime("%H:%M:%S")}) + "\n")
    log.flush()
    print(f"    FAILED ({kind}): {str(e)[:300]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="validate every config against the spec (no GPU)")
    ap.add_argument("--budget-h", type=float, default=None)
    ap.add_argument("--only", default="", help="comma-separated id substrings")
    ap.add_argument("--watch", action="store_true", help="keep running; render configs as they appear")
    ap.add_argument("--comfy", action="store_true", help="boot the ComfyUI nodes too (exp knobs outside NATIVE_KNOBS)")
    ap.add_argument("--retry-errors", action="store_true", help="also retry configs that failed twice")
    a = ap.parse_args()
    cfgs = load(a.configs)
    if a.only:
        cfgs = [c for c in cfgs if any(k in c["id"] for k in a.only.split(","))]
    if a.dry_run:
        dry_run(cfgs)
    else:
        run(cfgs, a.out, a.budget_h, a.retry_errors, a.configs if a.watch else None, a.comfy)


if __name__ == "__main__":
    main()

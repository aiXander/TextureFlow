"""TextureFlow production endpoint, deployed from this repo: Modal app `textureflow`, env `wzrd`.

WZRD's MCP tools (`texture_flow`, `textureflow_warm`) call it by name, exactly like the old
`wzrd-textureflow` (now `comfyui_app/app.py`, the fallback) whose contract it keeps:

    TextureFlow.render(args: dict, files: dict[str, bytes]) -> dict   # 4 mp4s as bytes + params + timings
        + progress_key: str | None = None   # live progress → Dict `textureflow-progress`[progress_key]
    set_warm(minutes) / cool_down()                                    # show-day warmth
    spec() -> {app, git_sha, spec, capabilities}                       # the arg contract this deploy accepts
    sweep_outputs()                                                    # hourly: drop renders + drafts past 24 h

The difference: it renders with `tflab/pipeline.py` over the vendored `vendor/ComfyUI/` tree (whatever
`main` holds), in-process, instead of the original ComfyUI graph on the frozen upstream pins. It is released
from Xander's laptop with `tools/release.sh` (lint → a lab smoke render → deploy → `::check` against the
deployed app, rollback on failure); a push to `main` deploys nothing. The render itself
is `tflab/service.py`'s `Renderer` (the core every backend shares); this file is only Modal plumbing.

    uv run modal deploy --env wzrd deploy.py          # what tools/release.sh runs
    uv run modal run    --env wzrd deploy.py::check   # render through the *deployed* app, primes its GPU snapshot
    uv run modal run    --env wzrd deploy.py::warm --minutes 120
    uv run modal run    --env wzrd deploy.py::vs_deployed     # this checkout (ephemeral) vs the deployed app
    uv run modal run    --env wzrd deploy.py::show_spec       # this checkout's spec() (ephemeral, CPU only)
    uv run modal run    --env wzrd deploy.py::draft_check     # this checkout: draft → finish across containers
    uv run modal run    --env wzrd deploy.py::progress_check  # this checkout: progress_key → the Dict, live

Reference: docs/reference/deploy.md.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal
import modal.exception
import modal.experimental

ROOT = Path(__file__).resolve().parent
if modal.is_local():
    sys.path.insert(0, str(ROOT))
try:  # the image's install layers (tflab/stack.py; the local desktop setup runs the same)
    from tflab import stack
except ImportError:  # the slim ctl / spec containers carry no tflab: the strings only matter locally
    stack = None
APT, UV, STEPS = (stack.APT, stack.UV, stack.install_steps()) if stack else (("git",), "uv", ["true"] * 3)
APP_NAME = "textureflow"
ENV = "wzrd"
COMFY = "/root/ComfyUI"
WEIGHTS = "/weights"
OUTPUTS = "/outputs"
DRAFTS = f"{OUTPUTS}/drafts"  # draft bundles (tflab/drafts.py): <request_id>/; like the outputs, kept drafts.TTL_H
GPU = "RTX-PRO-6000"  # same card as lab.py's default and the old production app (docs/reference/benchmarks.md)
MAX_WARM_MIN = 12 * 60

app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name("textureflow-models").read_only()  # owned by comfyui_app/app.py; never written here
# each render's outputs + its draft bundle, both deleted after 24 h (`sweep_outputs`); also the fallback app's log
outputs_vol = modal.Volume.from_name("textureflow-outputs", create_if_missing=True)
warm_state = modal.Dict.from_name("textureflow-app-warm", create_if_missing=True)  # {"until": epoch}
# Live progress of a render called with `progress_key` (Q5 of WZRD's render-queue plan): `spawn` is opaque, so the
# client polls this Dict at its key. {stage, step, total, t} (+ start/end entries); written off the render thread.
PROGRESS_DICT = "textureflow-progress"
PROGRESS_EVERY_S = 1.0  # same-stage updates at most once a second; a stage change always goes out
CAPABILITIES = ["progress_dict"]  # what clients may use beyond the v1 render contract (served by spec())
progress_dict = modal.Dict.from_name(PROGRESS_DICT, create_if_missing=True, environment_name=ENV)


def _git_sha() -> str:
    """The commit being deployed (CI: GITHUB_SHA). Evaluated locally at deploy time only."""
    if not modal.is_local():
        return ""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        sha = ""
    return os.environ.get("GITHUB_SHA") or sha


# Heavy layers: step-for-step lab.py's `image` (and WZRD's), so Modal reuses the cached layers. Then the
# code, baked in (copy=True): the vendored tree must be a real writable directory (packs write next to
# themselves), and a deploy must freeze exactly the code it was made from.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(*APT)
    .pip_install(UV)
    .add_local_file(ROOT / "constraints.txt", "/root/constraints.txt", copy=True)
    .run_commands(*STEPS[:2])  # tflab/stack.py: torch + xformers, sageattention
    .add_local_file(ROOT / "requirements.lock", "/root/requirements.lock", copy=True)
    .run_commands(STEPS[2])  # requirements.lock
    .env({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})  # every weight is on the volume; never lazy-download
    .add_local_dir(ROOT / "vendor" / "ComfyUI", COMFY, copy=True, ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(ROOT / "reference", "/root/reference", copy=True)
    .add_local_python_source("tflab", copy=True, ignore=["**/__pycache__", "**/*.pyc"])  # + spec.yaml
    .env({"TEXTUREFLOW_GIT_SHA": _git_sha()})  # Renderer stamps it into draft bundles (finish warns on a mismatch)
)

class _Progress:
    """`Renderer.render(progress=...)` callback → `progress_dict[key]`. A daemon thread does the writes (latest value
    wins, so a slow Dict never slows the render); every failure is swallowed (logged twice at most): progress must
    never fail a render."""

    def __init__(self, key: str):
        self.key, self.stage, self.t, self.fails = key, None, 0.0, 0
        self.pending: dict | None = None
        self.closed = False
        self.cv = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            with self.cv:
                while self.pending is None and not self.closed:
                    self.cv.wait()
                value, self.pending = self.pending, None
            if value is None:
                return
            try:
                progress_dict.put(self.key, value)
            except Exception as e:  # noqa: BLE001
                self.fails += 1
                if self.fails <= 2:
                    print(f"[textureflow] progress write failed (ignored): {type(e).__name__}: {e}", flush=True)

    def send(self, **value) -> None:
        with self.cv:
            self.pending = {**value, "t": round(time.time(), 3)}
            self.cv.notify()

    def __call__(self, stage, step, total) -> None:
        now = time.time()
        if stage == self.stage and now - self.t < PROGRESS_EVERY_S:
            return
        self.stage, self.t = stage, now
        self.send(stage=stage, step=step, total=total)

    def close(self, **final) -> None:
        """The last entry (`done` / `failed`), written before the call returns (≤ 10 s, then given up)."""
        self.send(**final)
        with self.cv:
            self.closed = True
            self.cv.notify()
        self.thread.join(10)


@app.cls(
    image=image,
    gpu=GPU,
    volumes={WEIGHTS: models_vol, OUTPUTS: outputs_vol},
    timeout=3600,
    startup_timeout=600,
    scaledown_window=300,
    min_containers=0,
    max_containers=3,
    # GPU memory snapshot: boot + warm-up once per deploy; later cold starts restore with every model in VRAM.
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=1)
class TextureFlow:
    """Modal plumbing around `tflab.service.Renderer` (which holds the render contract): snapshot,
    cold-start timings, the outputs volume, and dropping a container whose CUDA context broke."""

    @modal.enter(snap=True)
    def start(self):
        from tflab.service import Renderer

        t0 = time.time()
        # No ComfyUI: steps 6–12 run tflab/native, whose models stay on the GPU → the snapshot holds them
        self.renderer = Renderer(COMFY, WEIGHTS, app=APP_NAME, rid_prefix="tf", draft_dir=DRAFTS)
        self.renderer.boot()
        self.served = 0
        w = self.renderer.warmup()
        print(f"[textureflow] booted + warm-up render {w['timings']['render_s']}s", flush=True)
        self.boot_s = round(time.time() - t0, 2)
        self.restore_s = None

    @modal.enter(snap=False)
    def restored(self):
        """Every container start, after a snapshot restore (or right after `start` without one)."""
        from tflab.service import link_weights

        t0 = time.time()
        random.seed()  # the RNG state is in the snapshot: unseeded, every restore draws the same "random" seeds
        link_weights(WEIGHTS, COMFY)
        self.restore_s = round(time.time() - t0, 2)

    @modal.method()
    def render(self, args: dict, files: dict | None = None, progress_key: str | None = None) -> dict:
        """`progress_key` (optional, additive): live progress into Dict `textureflow-progress`[progress_key]:
        `{stage: "started", cold_start, container}`, then `{stage, step, total}` as the render runs (the
        `Renderer`'s progress events: a finished step's name with step/total null, or a tick of a running one,
        e.g. `KSampler` 3/12), then `saving`, then `done` / `failed` (+ `error`). Every entry has `t` (epoch s).
        The response is the same with or without it."""
        cold, self.served = self.served == 0, self.served + 1
        prog = _Progress(progress_key) if progress_key else None
        if prog:
            prog.send(stage="started", step=None, total=None, cold_start=cold,
                      container=os.environ.get("MODAL_TASK_ID"))
        try:
            res = self._render(args, files, cold, prog)
        except BaseException as e:
            if prog:
                prog.close(stage="failed", step=None, total=None, error=f"{type(e).__name__}: {e}"[:500])
            raise
        if prog:
            prog.close(stage="done", step=None, total=None, request_id=res["request_id"])
        return res

    def _render(self, args: dict, files: dict | None, cold: bool, prog) -> dict:
        from tflab.service import GpuPoisoned

        if (args or {}).get("finish_from"):  # its draft was most likely written by another container
            outputs_vol.reload()
        try:
            res = self.renderer.render(args, files or {}, progress=prog)
        except GpuPoisoned as e:  # a broken CUDA context poisons every later render on this container
            modal.experimental.stop_fetching_inputs()
            raise e.__cause__ from None  # the original RuntimeError: the type WZRD has always seen
        if prog:
            prog.send(stage="saving", step=None, total=None)
        t0 = time.time()
        d = Path(OUTPUTS) / res["request_id"]
        d.mkdir(parents=True, exist_ok=True)
        for name, o in res["outputs"].items():
            (d / f"{name}{Path(o['filename']).suffix}").write_bytes(o["bytes"])
        (d / "params.json").write_text(json.dumps(res["params"], indent=2))
        outputs_vol.commit()
        t = res["timings"]
        t["total_s"] = round(t["total_s"] + time.time() - t0, 2)  # total_s has always included this write
        t.update(cold_start=cold, boot_s=self.boot_s, restore_s=self.restore_s)
        res["info"]["container"] = os.environ.get("MODAL_TASK_ID")
        return res


# ---------------------------------------------------------------------------
# Show-day warmth (same contract as the old app): keep one container up for N minutes, then cool down
# ---------------------------------------------------------------------------

ctl_image = modal.Image.debian_slim(python_version="3.11")


@app.function(image=ctl_image, timeout=60)
def set_warm(minutes: float) -> dict:
    """Keep one TextureFlow container running for `minutes` from now (0 = cool down now). Calling again
    moves the deadline. The timer runs on Modal, so a closed laptop can't leave a GPU on. A redeploy
    resets to scale-to-zero; CI's `::check` re-applies a still-running warm window afterwards."""
    minutes = max(0.0, min(float(minutes), MAX_WARM_MIN))
    until = time.time() + minutes * 60 if minutes else 0.0
    warm_state["until"] = until
    TextureFlow().update_autoscaler(min_containers=1 if until else 0)
    if until:
        cool_down.spawn()
    return {"warm": bool(until), "until_epoch": until, "minutes": minutes}


@app.function(image=ctl_image, timeout=MAX_WARM_MIN * 60 + 600)
def cool_down() -> None:
    """Sleep until the (possibly extended) deadline, then back to scale-to-zero."""
    while (left := warm_state.get("until", 0.0) - time.time()) > 0:
        time.sleep(min(left, 60))
    TextureFlow().update_autoscaler(min_containers=0)


# ---------------------------------------------------------------------------
# Retention: nothing on the outputs volume lives past drafts.TTL_H (24 h): not the renders' mp4s, not the drafts.
# Clients keep what they want (WZRD downloads every render into its media library). A finish also refuses an
# expired draft before the sweep has run.
# ---------------------------------------------------------------------------

sweep_image = ctl_image.add_local_python_source("tflab", ignore=["**/__pycache__", "**/*.pyc"])


@app.function(image=sweep_image, volumes={OUTPUTS: outputs_vol}, timeout=600, schedule=modal.Period(hours=1))
def sweep_outputs(dry_run: bool = False) -> dict:
    """Delete every render folder (/outputs/<request_id>/: mp4s + params.json, the fallback app's too) whose newest
    file is older than 24 h, and every expired draft bundle (/outputs/drafts/). CPU, seconds. `dry_run`: list only."""
    from tflab import drafts

    outputs_vol.reload()
    gone = {"outputs": drafts.sweep_outputs(OUTPUTS, dry_run=dry_run), "drafts": drafts.sweep(DRAFTS, dry_run=dry_run)}
    if not dry_run and (gone["outputs"] or gone["drafts"]):
        outputs_vol.commit()
    print(f"[sweep_outputs] {'would remove' if dry_run else 'removed'} {len(gone['outputs'])} render folder(s), "
          f"{len(gone['drafts'])} draft(s)", flush=True)
    return {"dry_run": dry_run, "removed": {k: len(v) for k, v in gone.items()},
            "sample": {k: v[:3] for k, v in gone.items()}}


# ---------------------------------------------------------------------------
# The arg contract, served: clients (WZRD's texture_flow tool) build themselves from it
# ---------------------------------------------------------------------------

spec_image = (
    ctl_image.pip_install("pyyaml==6.0.3")
    .env({"TEXTUREFLOW_GIT_SHA": _git_sha()})
    .add_local_file(ROOT / "tflab" / "spec.yaml", "/root/tflab/spec.yaml", copy=True)
)


@app.function(image=spec_image, timeout=60)
def spec() -> dict:
    """The arg contract this deployment validates `render` against: `tflab/spec.yaml` as it was at deploy
    time (so it follows a `modal app rollback`), plus the app name and the deployed commit. CPU only."""
    import yaml

    return {"app": APP_NAME, "git_sha": os.environ.get("TEXTUREFLOW_GIT_SHA") or None,
            "spec": yaml.safe_load(Path("/root/tflab/spec.yaml").read_text()), "capabilities": CAPABILITIES}


def _check_spec(res: dict) -> dict:
    """`spec()`'s reply has the shape clients read, and is this checkout's spec.yaml."""
    from tflab import contract

    s = res.get("spec") or {}
    params = s.get("parameters") or {}
    bad = [k for k in ("app", "git_sha", "spec", "capabilities") if k not in res]
    bad += [k for k in ("name", "version", "summary") if not s.get(k)]
    bad += [f"parameters.{n}" for n, p in params.items()
            if not p.get("description") or not ("type" in p or "anyOf" in p)]
    if not params or bad or s != contract.load_spec():
        raise SystemExit(f"spec() reply is malformed or not this checkout's spec.yaml: {bad or 'differs'}")
    return {"app": res["app"], "git_sha": res["git_sha"], "version": s["version"], "params": len(params)}


# ---------------------------------------------------------------------------
# Local entrypoints: `check` and `warm` target the *deployed* app
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def check():
    """Post-deploy check: one small render through the deployed app, exactly the way WZRD's MCP tool
    calls it (from_name + render), asserting the response shape WZRD reads. The first call after a deploy
    also takes the GPU snapshot, so real renders start fast. Re-applies a warm window a deploy reset."""
    from tflab import cases

    print(json.dumps(_check_spec(modal.Function.from_name(APP_NAME, "spec", environment_name=ENV).remote())))
    args, files = cases.all_cases()["pre_Scribble_XDoG_Preprocessor"]  # 320², 4 steps, committed inputs only
    tf = modal.Cls.from_name(APP_NAME, "TextureFlow", environment_name=ENV)()
    t0 = time.time()
    res = tf.render.remote(args, files)
    missing = [k for k in ("output_video", "first_pass_video", "control_signal_preview", "mapping_motion_preview")
               if k not in res["outputs"] or not res["outputs"][k]["bytes"]]
    for k in ("total_s", "render_s", "cold_start", "restore_s", "boot_s"):
        if k not in res["timings"]:
            missing.append(f"timings.{k}")
    if missing or "seed" not in res["params"]:
        raise SystemExit(f"deployed render is missing {missing or ['params.seed']}")
    print(json.dumps({"request_id": res["request_id"], "timings": res["timings"],
                      "wall_s": round(time.time() - t0, 1)}, indent=2))
    state = modal.Dict.from_name("textureflow-app-warm", environment_name=ENV, create_if_missing=True)
    left = state.get("until", 0.0) - time.time()
    if left > 60:
        print(modal.Function.from_name(APP_NAME, "set_warm", environment_name=ENV).remote(left / 60))


@app.local_entrypoint()
def warm(minutes: float = 60):
    """`modal run --env wzrd deploy.py::warm --minutes 120` (0 = cool down now)."""
    print(modal.Function.from_name(APP_NAME, "set_warm", environment_name=ENV).remote(minutes))


# ---------------------------------------------------------------------------
# Release check before merging: this checkout's TextureFlow (ephemeral) vs the deployed app
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def vs_deployed(case: str = "pre_Scribble_XDoG_Preprocessor"):
    """Release check without deploying: render `case` (its fixed seed) through *this checkout's*
    TextureFlow (an ephemeral app: no GPU snapshot, same GPU type) and through the deployed app, assert
    both responses have the shape WZRD reads and the same keys, and compare the first passes pixel by
    pixel (decoded with the local ffmpeg). Identical unless the render path changed."""
    import hashlib
    import subprocess
    import tempfile

    from tflab import cases, contract

    args, files = cases.all_cases()[case]
    deployed = modal.Cls.from_name(APP_NAME, "TextureFlow", environment_name=ENV)()
    calls = {"this": TextureFlow().render.spawn(args, files), "deployed": deployed.render.spawn(args, files)}
    res = {k: c.get() for k, c in calls.items()}

    def pixels(data: bytes) -> str:
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            f.write(data)
            f.flush()
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                 capture_output=True, check=True).stdout
        return f"{hashlib.sha256(raw).hexdigest()[:16]} ({len(raw)} B)"

    def missing(r: dict) -> list[str]:  # the shape check `check` asserts
        out = [k for k in contract.OUTPUT_NODES.values() if not r["outputs"].get(k, {}).get("bytes")]
        out += [f"timings.{k}" for k in ("total_s", "render_s", "cold_start", "restore_s", "boot_s")
                if k not in r["timings"]]
        return out + ([] if "seed" in r["params"] else ["params.seed"])

    report = {k: {"missing": missing(r), "request_id": r["request_id"], "timings": r["timings"],
                  "keys": {"top": sorted(r), **{part: sorted(r[part]) for part in ("outputs", "timings", "params")}},
                  "info_keys": sorted(r["info"]),
                  "first_pass": pixels(r["outputs"]["first_pass_video"]["bytes"])} for k, r in res.items()}
    same_keys = report["this"]["keys"] == report["deployed"]["keys"]
    identical = report["this"]["first_pass"] == report["deployed"]["first_pass"]
    print(json.dumps(report, indent=2))
    print(f"same keys: {same_keys}  first pass pixel-identical: {identical}  "
          f"(gpu: {res['this']['info'].get('gpu')} vs {res['deployed']['info'].get('gpu', '?')})")
    if report["this"]["missing"] or report["deployed"]["missing"] or not same_keys or not identical:
        raise SystemExit("this checkout's TextureFlow differs from the deployed one")


@app.local_entrypoint()
def show_spec():
    """`modal run --env wzrd deploy.py::show_spec`: `spec()` of *this checkout* in an ephemeral app (no GPU)."""
    res = spec.remote()
    print(json.dumps(_check_spec(res)))
    print(json.dumps(res, indent=1))


@app.local_entrypoint()
def draft_check(case: str = "pre_Scribble_XDoG_Preprocessor"):
    """Draft → finish through *this checkout's* TextureFlow (ephemeral app, no deploy): a `draft` of `case` (latent
    pass + ESRGAN on, small), then `finish_from` its request id on a *different* container (a second class variant
    has its own containers), so the bundle crosses containers through the outputs volume; then an unknown id
    (must be refused) and a dry run of `sweep_outputs`. Asserts the response shape WZRD reads on both renders."""
    import hashlib
    import subprocess
    import tempfile

    from tflab import cases, contract

    args, files = cases.all_cases()[case]
    args = {**args, "use_upscale": True, "upscale_esrgan": True, "output_width": 1280, "output_height": 720,
            "density": 0.15, "draft": True}
    t0 = time.time()
    draft = TextureFlow().render.remote(args, files)
    t1 = time.time()
    finish = TextureFlow.with_options(scaledown_window=60)().render.remote({"finish_from": draft["request_id"]}, {})
    t2 = time.time()
    try:
        TextureFlow.with_options(scaledown_window=60)().render.remote({"finish_from": "tf-nope"}, {})
        refused = "NOT refused"
    except ValueError as e:
        refused = str(e).splitlines()[-1]

    def pixels(data: bytes) -> str:
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            f.write(data)
            f.flush()
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                 capture_output=True, check=True).stdout
        return hashlib.sha256(raw).hexdigest()[:16]

    missing = {k: [n for n in contract.OUTPUT_NODES.values() if not r["outputs"].get(n, {}).get("bytes")]
               for k, r in (("draft", draft), ("finish", finish))}
    report = {
        "containers": [draft["info"].get("container"), finish["info"].get("container")],
        "wall_s": {"draft": round(t1 - t0, 1), "finish": round(t2 - t1, 1)},
        "timings": {"draft": draft["timings"], "finish": finish["timings"]},
        "stage_s": {"draft": draft["info"]["stage_s"], "finish": finish["info"]["stage_s"]},
        "sizes": {"draft": draft["info"]["final_size"], "finish": finish["info"]["final_size"]},
        "draft_bundle": draft["info"]["draft"], "finish_info": {k: finish["info"].get(k) for k in
                                                                ("draft", "finished_from", "finish_warnings", "stage")},
        "first_pass_identical": pixels(draft["outputs"]["first_pass_video"]["bytes"])
        == pixels(finish["outputs"]["first_pass_video"]["bytes"]),
        "missing": missing, "unknown_id": refused, "sweep_dry_run": sweep_outputs.remote(dry_run=True),
    }
    print(json.dumps(report, indent=2))
    out = ROOT / "results" / "draft_check" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    for k, r in (("draft", draft), ("finish", finish)):
        for name, o in r["outputs"].items():
            (out / f"{k}_{name}.mp4").write_bytes(o["bytes"])
    (out / "report.json").write_text(json.dumps(report, indent=2))
    bad = (report["containers"][0] == report["containers"][1] or any(missing.values())
           or finish["info"].get("finished_from") != draft["request_id"] or refused == "NOT refused")
    print(f"-> {out}")
    if bad:
        raise SystemExit("draft → finish check failed")


@app.local_entrypoint()
def progress_check(case: str = "pre_Scribble_XDoG_Preprocessor", seconds: float = 4.0):
    """Q5's side channel through *this checkout's* TextureFlow (ephemeral app, no deploy): `spec()` lists the
    capability; a render of `case` (lengthened to `seconds`, 640×360) spawned with a `progress_key` while this polls
    `textureflow-progress` at that key every 0.25 s; the same render without a key on the same container (the
    response must have the same shape); a bad arg with a key (must end `failed`). Prints the observed entries."""
    import uuid

    from tflab import cases

    sp = spec.remote()
    assert "progress_dict" in sp.get("capabilities", []), sp.get("capabilities")
    args, files = cases.all_cases()[case]
    args = {**args, "n_seconds": seconds, "output_width": 640, "output_height": 360}
    d = modal.Dict.from_name(PROGRESS_DICT, environment_name=ENV, create_if_missing=True)
    tf = TextureFlow()
    key = f"progress-check-{uuid.uuid4().hex[:8]}"
    t0 = time.time()
    call = tf.render.spawn(args, files, progress_key=key)
    seen, last = [], None
    while True:
        v = d.get(key)
        if v is not None and v != last:
            seen.append({**v, "at_s": round(time.time() - t0, 2)})
            last = v
        if v is not None and v.get("stage") in ("done", "failed"):
            break
        try:
            res = call.get(timeout=0.25)
        except (TimeoutError, modal.exception.TimeoutError):
            continue
        if (v := d.get(key)) is not None and v != last:  # the final entry lands before the call returns
            seen.append({**v, "at_s": round(time.time() - t0, 2)})
        break
    res = call.get()
    wall = round(time.time() - t0, 1)
    plain = tf.render.remote(args, files)

    def shape(r):
        return {"top": sorted(r), **{k: sorted(r[k]) for k in ("outputs", "timings", "params", "info")},
                "out": {n: sorted(o) for n, o in r["outputs"].items()}}

    bad_key = f"{key}-bad"
    try:
        tf.render.remote({**args, "bogus_arg": 1}, files, progress_key=bad_key)
        refused = "NOT refused"
    except ValueError as e:
        refused = str(e).splitlines()[-1][:120]
    report = {"capabilities": sp["capabilities"], "wall_s": wall, "timings": res["timings"],
              "stage_s": res["info"]["stage_s"], "n_entries_seen": len(seen), "seen": seen,
              "final": d.get(key), "same_shape": shape(res) == shape(plain),
              "bad_arg": {"refused": refused, "final": d.get(bad_key)}}
    for k in (key, bad_key):
        try:
            d.pop(k)
        except KeyError:
            pass
    print(json.dumps(report, indent=1, default=str))
    ok = (report["same_shape"] and (report["final"] or {}).get("stage") == "done"
          and (report["bad_arg"]["final"] or {}).get("stage") == "failed" and refused != "NOT refused"
          and any(e.get("step") for e in seen))
    if not ok:
        raise SystemExit("progress check failed")

"""ComfyUI-exit probes (branch exp/comfyui-native; never merged to main).

A separate Modal app, `textureflow-lab-native`, on the lab's heavy image layers (step-for-step `lab.py`'s up
to `requirements.lock`, so Modal reuses them) plus `coverage`. It answers two questions for
docs/TODO/comfyui-exit.md:

  coverage    which lines of vendor/ComfyUI a render actually executes (line level), split into boot vs render
  boot        where the ≈ 11 s in-process ComfyUI boot goes, with and without the API nodes
  components  each heavy component run through ComfyUI vs a native (diffusers / transformers / plain torch)
              equivalent on identical inputs and weights: seconds, peak VRAM, max-abs / PSNR (native/components.py)

    uv run modal run --env wzrd native/probe.py::coverage            # → results/native/coverage/
    uv run modal run --env wzrd native/probe.py::boot                # → results/native/boot.json
    uv run modal run --env wzrd native/probe.py::components          # → results/native/components.json

Weights: the textureflow-models volume, mounted read-only.
"""

import json
import os
import random
import shutil
import sys
import time
import uuid
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
if modal.is_local():
    sys.path.insert(0, str(ROOT))
try:
    from tflab import cases, contract
except ModuleNotFoundError:
    cases = contract = None

COMFY = "/root/ComfyUI"
VENDOR_MOUNT = "/root/vendor/ComfyUI"
WEIGHTS = "/weights"
GPU = "RTX-PRO-6000"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
RESULTS = ROOT / "results" / "native"

app = modal.App("textureflow-lab-native")
models_vol = modal.Volume.from_name("textureflow-models", environment_name="wzrd").read_only()

# Heavy layers: identical to lab.py / deploy.py up to requirements.lock (cached), then the probe's extras.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "git-lfs", "ffmpeg", "libgl1", "libglib2.0-0", "libmagic1", "libegl1",
                 "build-essential", "pkg-config", "libcairo2-dev")
    .pip_install("uv==0.12.19")
    .add_local_file(ROOT / "constraints.txt", "/root/constraints.txt", copy=True)
    .run_commands(
        "uv pip install --system --index-url " + TORCH_INDEX
        + " torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 xformers==0.0.35",
        "uv pip install --system sageattention==1.0.6 -c /root/constraints.txt",
    )
    .add_local_file(ROOT / "requirements.lock", "/root/requirements.lock", copy=True)
    .run_commands(
        "uv pip install --system -r /root/requirements.lock --extra-index-url " + TORCH_INDEX
        + " --index-strategy unsafe-best-match"
    )
    .run_commands("uv pip install --system coverage==7.10.7")
    .env({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("tflab", "native")
    .add_local_dir(ROOT / "reference", "/root/reference")
    .add_local_dir(ROOT / "test_inputs", "/root/test_inputs")
    .add_local_dir(ROOT / "vendor" / "ComfyUI", VENDOR_MOUNT, ignore=["**/__pycache__", "**/*.pyc"])
)


def link_weights(comfy_root: str) -> None:
    """Symlink every file in the weights volume to the same ComfyUI-relative path (as lab.py)."""
    root = Path(WEIGHTS)
    for src in root.rglob("*"):
        if not src.is_file() or src.name.endswith(".part"):
            continue
        dst = Path(comfy_root) / src.relative_to(root)
        if dst.exists() or dst.is_symlink():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)


def timed_boot(*cli_args: str) -> dict:
    """pipeline.boot_comfy with a timer around each phase (same calls, same order)."""
    import asyncio

    from tflab import pipeline

    t = {}
    t0 = time.perf_counter()
    import torch  # what any native pipeline pays too: torch + CUDA context + the libraries ComfyUI pulls in
    import torchvision  # noqa: F401

    torch.zeros(1, device="cuda")
    t["torch_cuda_init_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    import diffusers  # noqa: F401
    import transformers  # noqa: F401
    t["diffusers_transformers_import_s"] = time.perf_counter() - t1
    t0 = time.perf_counter()
    os.chdir(COMFY)
    sys.path.insert(0, COMFY)
    argv, sys.argv = sys.argv, ["main.py", "--disable-auto-launch", *cli_args]
    try:
        import main  # noqa: F401
    finally:
        sys.argv = argv
    import execution
    import hook_breaker_ac10a0
    import nodes
    import server
    from comfy.cli_args import args
    t["import_main_s"] = time.perf_counter() - t0

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    pipeline._LOOP = loop
    t1 = time.perf_counter()
    srv = server.PromptServer(loop)
    execution.PromptQueue(srv)
    t["prompt_server_s"] = time.perf_counter() - t1
    hook_breaker_ac10a0.save_functions()
    for name, coro in (("public_apis_s", nodes.init_public_apis()),
                       ("builtin_extra_nodes_s", nodes.init_builtin_extra_nodes()),
                       ("api_nodes_s", nodes.init_builtin_api_nodes() if not args.disable_api_nodes else None),
                       ("custom_nodes_s", nodes.init_external_custom_nodes())):
        t1 = time.perf_counter()
        if coro is not None:
            loop.run_until_complete(coro)
        t[name] = time.perf_counter() - t1
    hook_breaker_ac10a0.restore_functions()
    t["comfy_total_s"] = time.perf_counter() - t0  # on top of torch / diffusers already imported
    mods = [m for m in list(sys.modules.values()) if str(getattr(m, "__file__", "") or "").startswith(COMFY + "/")]
    t["comfy_modules_imported"] = len(mods)
    t["node_classes"] = len(nodes.NODE_CLASS_MAPPINGS)
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in t.items()}


@app.cls(image=image, gpu=GPU, volumes={WEIGHTS: models_vol}, timeout=3600, startup_timeout=600,
         scaledown_window=60, max_containers=3)
class Probe:
    cov: bool = modal.parameter(default=False)
    flags: str = modal.parameter(default="")

    @modal.enter()
    def start(self):
        import yaml

        random.seed()
        shutil.copytree(VENDOR_MOUNT, COMFY, symlinks=True)
        link_weights(COMFY)
        self.spec = yaml.safe_load(Path("/root/reference/api.yaml").read_text())
        self.cover = None
        if self.cov:
            import coverage

            self.cover = coverage.Coverage(data_file="/tmp/tf.coverage", include=[COMFY + "/*"])
            self.cover.start()
            self.cover.switch_context("boot")
        self.boot = timed_boot("--highvram", *self.flags.split())

    @modal.method()
    def boot_report(self) -> dict:
        return self.boot

    @modal.method()
    def render(self, name: str, args: dict, files: dict | None = None) -> dict:
        import torch

        from tflab import pipeline

        files = files or {}
        if self.cover:
            self.cover.switch_context(f"render:{name}")
        torch.cuda.reset_peak_memory_stats()
        values = contract.resolve_args(dict(args), self.spec, files)
        rid = f"probe-{uuid.uuid4().hex[:6]}"
        in_dir, out_dir = Path(COMFY) / "input" / rid, Path(COMFY) / "output" / rid
        t0 = time.time()
        try:
            media = contract.stage_media(values, files, in_dir)
            res = pipeline.texture_flow(**{**values, **media}, out_prefix=rid)
            return {"case": name, "render_s": round(time.time() - t0, 2), "stage_s": res["info"]["stage_s"]}
        finally:
            if self.cover:
                self.cover.switch_context("idle")
            shutil.rmtree(in_dir, ignore_errors=True)
            shutil.rmtree(out_dir, ignore_errors=True)

    @modal.method()
    def coverage_report(self) -> dict:
        """Per vendored .py file: statement count, lines executed at boot, lines executed by any render,
        and per-case render line counts. Plus the raw coverage DB (sqlite bytes)."""
        import coverage

        self.cover.stop()
        self.cover.save()
        data = coverage.CoverageData("/tmp/tf.coverage")
        data.read()
        measured = set(data.measured_files())
        contexts = sorted(c for c in data.measured_contexts() if c.startswith("render:"))
        files = {}
        for p in sorted(Path(COMFY).rglob("*.py")):
            if p.is_symlink() or "__pycache__" in p.parts:
                continue
            f = str(p)
            try:
                _, stmts, _, _ = self.cover.analysis2(f)
            except Exception:  # noqa: BLE001 — unparsable (py2 leftovers etc.)
                stmts = []
            row = {"stmts": len(stmts), "imported": f in measured}
            if f in measured:
                data.set_query_contexts(["^boot$"])
                row["boot"] = len(data.lines(f) or [])
                data.set_query_contexts(["^render:"])
                render = set(data.lines(f) or [])
                row["render"] = len(render)
                per = {}
                for c in contexts:
                    data.set_query_context(c)
                    n = len(data.lines(f) or [])
                    if n:
                        per[c[len("render:"):]] = n
                row["per_case"] = per
                data.set_query_contexts(None)
                row["any"] = len(data.lines(f) or [])
            files[f[len(COMFY) + 1:]] = row
        return {"files": files, "contexts": contexts, "db": Path("/tmp/tf.coverage").read_bytes()}

    @modal.method()
    def components(self, which: str = "") -> dict:
        from native import components

        return components.run_all(only=which)


COVERAGE_CASES = ["q1_regions_img2img", "q2_scribble_5styles", "pre_DepthAnythingV2Preprocessor",
                  "pre_AnyLineArtPreprocessor_aux", "mask_mp4_bytes", "upscale_latent_only", "pose_person",
                  "pre_CannyEdgePreprocessor", "pre_none", "style_6", "model_darkSushiMixMix",
                  "model_protogenV22Anime", "upscale_esrgan", "esrgan_only", "fit_pad", "control_gif_bytes",
                  "mask_image_bytes", "map_rotating_segments_clockwise", "denoise_0.7"]


@app.local_entrypoint()
def coverage(only: str = ""):
    """Render COVERAGE_CASES in one coverage-traced container → results/native/coverage/."""
    probe = Probe(cov=True)
    rows = []
    for name, args, files in cases.select(COVERAGE_CASES, only):
        t0 = time.time()
        try:
            r = probe.render.remote(name, args, files)
            rows.append(r)
            print(f"ok    {name:<34} {r['render_s']}s (wall {time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            rows.append({"case": name, "error": f"{type(e).__name__}: {e}"[:600]})
            print(f"FAIL  {name}: {rows[-1]['error']}")
    rep = probe.coverage_report.remote()
    d = RESULTS / "coverage"
    d.mkdir(parents=True, exist_ok=True)
    (d / "tf.coverage").write_bytes(rep.pop("db"))
    (d / "files.json").write_text(json.dumps(rep, indent=1))
    (d / "renders.json").write_text(json.dumps(rows, indent=1))
    print("->", d)


@app.local_entrypoint()
def boot():
    """Boot-time breakdown, default flags vs --disable-api-nodes (two fresh containers) → results/native/boot.json."""
    out = {}
    for flags in ("", "--disable-api-nodes"):
        out[flags or "default"] = Probe(flags=flags).boot_report.remote()
        print(flags or "default", out[flags or "default"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "boot.json").write_text(json.dumps(out, indent=1))


@app.local_entrypoint()
def components(only: str = ""):
    """Component benchmarks (native/components.py) on one container → results/native/components.json."""
    res = Probe().components.remote(only)
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (RESULTS / f"components-{stamp}.json").write_text(json.dumps(res, indent=1, default=str))
    for r in res.get("rows", []):
        print(json.dumps(r, default=str))
    print("->", RESULTS / f"components-{stamp}.json")

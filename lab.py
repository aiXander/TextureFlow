"""TextureFlow lab on Modal: run the vendored pipeline, check it against the frozen reference.

One GPU class, `Lab`, on an image that holds two ComfyUI trees:

  /root/ComfyUI      the lab tree = `vendor/ComfyUI/` from this repo, copied in at container
                     start (a code edit needs no image rebuild). `tflab/pipeline.py` runs on it.
  /root/ComfyUI-ref  the frozen reference = upstream ComfyUI + the 13 packs at the hashes in
                     `reference/snapshot.json`, git-cloned at image build, never edited. The
                     fallback endpoint (`comfyui_app/app.py`, app wzrd-textureflow) runs exactly this.

Every CLI call passes `--env wzrd` (that environment owns the weights volume):

    uv run modal run --env wzrd lab.py::run --case smoke                 # one render -> results/run/smoke/
    uv run modal run --env wzrd lab.py::parity --only smoke,pre_         # reference vs lab, same GPU -> results/parity/
    uv run modal run --env wzrd lab.py::trace                            # which vendored files a render touches
"""

import json
import math
import os
import random
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
if modal.is_local():
    sys.path.insert(0, str(ROOT))
try:  # absent only during the image build: run_function imports this file before tflab is mounted
    from tflab import cases, contract, stack
    from tflab.env import load_env

    load_env()  # repo .env: CIVITAI_TOKEN for fetch_weights' Secret below (no-op in the container)
except ModuleNotFoundError:
    cases = contract = stack = None
# The image's install layers (one home: tflab/stack.py, which the local desktop setup runs too). The strings only
# matter locally, where Modal hashes them; inside the build container any placeholder does.
APT, UV, STEPS = (stack.APT, stack.UV, stack.install_steps()) if stack else (("git",), "uv", ["true"] * 3)

COMFY = "/root/ComfyUI"
COMFY_REF = "/root/ComfyUI-ref"
VENDOR_MOUNT = "/root/vendor/ComfyUI"
WEIGHTS = "/weights"
LAB_WEIGHTS = "/lab-weights"  # textureflow-lab-weights: experiment-only weights (experiments/weights.json)
PORT = 8188
# Default render GPU: RTX PRO 6000 (Blackwell) — fastest and cheapest per render in the 2026-10-21 sweep
# (docs/reference/benchmarks.md). `parity` runs on PARITY_GPU instead: the frozen reference is unpatched
# upstream and crashes on Blackwell (vendor/VENDOR.md, local patches).
GPU = "RTX-PRO-6000"
PARITY_GPU = "L40S"
# Node-pack requirements resolve as of the March 2026 Eden deploy, not today.
EXCLUDE_NEWER = "2026-03-17T23:59:59Z"
RESULTS = ROOT / "results"

app = modal.App("textureflow-lab")
models_vol = modal.Volume.from_name("textureflow-models")  # owned by comfyui_app/app.py; read-only here
# Lab-owned weights for experiments (never production's volume): written only by `fetch_weights` below.
lab_weights_vol = modal.Volume.from_name("textureflow-lab-weights", create_if_missing=True)

SNAPSHOT = json.loads((ROOT / "reference" / "snapshot.json").read_text()) if modal.is_local() else {
    "comfyui": "", "comfyui_repo": "", "custom_nodes": {}}


# ---------------------------------------------------------------------------
# Image. The torch + requirements.lock layers are step-for-step the production
# image's, so Modal reuses them; only the reference clone and the mounts differ.
# ---------------------------------------------------------------------------

def install_ref_nodes(nodes: dict[str, str]) -> None:
    """git clone + checkout each pinned pack into the reference tree (deps come from requirements.lock)."""
    for url, sha in nodes.items():
        dest = Path(COMFY_REF) / "custom_nodes" / url.rstrip("/").split("/")[-1]
        subprocess.run(["git", "clone", "-q", url, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", sha], check=True)
        subprocess.run(["git", "-C", str(dest), "submodule", "update", "--init", "--recursive"], check=True)
    helper = Path(COMFY_REF) / "custom_nodes/ControlFlowUtils/helper.py"  # print-spam flag (production patches it too)
    if helper.exists():
        helper.write_text(helper.read_text().replace("DEBUG_MODE = True", "DEBUG_MODE = False"))


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(*APT)
    .pip_install(UV)
    .add_local_file(ROOT / "constraints.txt", "/root/constraints.txt", copy=True)
    .run_commands(*STEPS[:2])  # tflab/stack.py: torch + xformers, sageattention
    .add_local_file(ROOT / "requirements.lock", "/root/requirements.lock", copy=True)
    .run_commands(STEPS[2])  # requirements.lock
    .run_commands(
        f"git clone -q {SNAPSHOT['comfyui_repo']} {COMFY_REF}",
        f"git -C {COMFY_REF} checkout -q {SNAPSHOT['comfyui']}",
    )
    .run_function(install_ref_nodes, kwargs={"nodes": SNAPSHOT["custom_nodes"]})
    .env({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})  # every weight is on the volume; never lazy-download
    # Mounted at container start, not baked: editing these never rebuilds the image.
    .add_local_python_source("tflab", ignore=["**/__pycache__", "**/*.pyc"])  # + spec.yaml
    .add_local_dir(ROOT / "reference", "/root/reference")
    .add_local_dir(ROOT / "vendor" / "ComfyUI", VENDOR_MOUNT, ignore=["**/__pycache__", "**/*.pyc"])
)


# ---------------------------------------------------------------------------
# File-access trace (for pruning vendor/): every vendored file a render opens or imports
# ---------------------------------------------------------------------------

_OPENED: set[str] = set()
_LISTED: set[str] = set()


def _audit(event: str, args: tuple) -> None:
    if event in ("open", "os.listdir", "os.scandir", "glob.glob"):
        if not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = os.path.abspath(os.fsdecode(args[0]))
        if p.startswith(COMFY + "/"):
            (_OPENED if event == "open" else _LISTED).add(p[len(COMFY) + 1:])


def _imported() -> set[str]:
    out = set()
    for m in list(sys.modules.values()):
        files = [getattr(m, "__file__", None)]
        try:  # some packs plant objects in sys.modules whose __path__ is not a list
            files += list(getattr(m, "__path__", None) or [])
        except TypeError:
            pass
        out.update(f[len(COMFY) + 1:] for f in files if isinstance(f, str) and f.startswith(COMFY + "/"))
    return out


# ---------------------------------------------------------------------------
# The GPU class
# ---------------------------------------------------------------------------

@app.cls(image=image, gpu=GPU, volumes={WEIGHTS: models_vol, LAB_WEIGHTS: lab_weights_vol}, timeout=3600,
         startup_timeout=600, scaledown_window=120, max_containers=3)
@modal.concurrent(max_inputs=1)
class Lab:
    trace: bool = modal.parameter(default=False)
    rife: str = modal.parameter(default="")  # JSON overrides of pipeline.RIFE_OPTS, e.g. '{"dtype": "float16"}'
    comfy_flags: str = modal.parameter(default="")  # extra ComfyUI CLI flags, e.g. "--use-sage-attention"

    @modal.enter()
    def start(self):
        import yaml

        from tflab import pipeline
        from tflab.service import COMFY_FLAGS, Renderer, link_weights

        t0 = time.time()
        random.seed()
        shutil.copytree(VENDOR_MOUNT, COMFY, symlinks=True)
        t_copy = time.time() - t0
        link_weights(LAB_WEIGHTS, COMFY)  # experiment weights, lab tree only (Renderer.boot links /weights)
        link_weights(WEIGHTS, COMFY_REF)
        if self.trace:
            sys.addaudithook(_audit)
        # Production's render core, plus ComfyUI in-process (COMFY_FLAGS + the lab's extra flags) for the
        # experiments that take the ComfyUI nodes' path and for parity's reference-style encode (VHS)
        self.renderer = Renderer(COMFY, WEIGHTS, flags=(*COMFY_FLAGS, *shlex.split(self.comfy_flags)),
                                 app="textureflow-lab", rid_prefix="lab", comfy=True,
                                 draft_dir="/tmp/tflab-drafts")  # container-local: finish on the same container
        self.renderer.boot()
        self.spec = self.renderer.spec  # tflab/spec.yaml: what both sides resolve args against
        self.api = yaml.safe_load(Path("/root/reference/api.yaml").read_text())  # the frozen graph's mapping
        pipeline.RIFE_OPTS.update(json.loads(self.rife or "{}"))
        self.proc = None
        self.boot_s = round(time.time() - t0, 2)
        print(f"[lab] vendor copied in {t_copy:.1f}s, ComfyUI loaded in-process in {self.boot_s}s", flush=True)

    @modal.method()
    def render(self, args: dict, files: dict | None = None, exp: dict | None = None) -> dict:
        """Production's contract (`tflab.service.Renderer.render`) + info.comfy_flags + timings.boot_s.
        `exp`: lab-only experiment knobs (`tflab/exp.py`), echoed as info.exp; None = production behaviour."""
        return self._render_lab(args, files or {}, exp)

    def _render_lab(self, args: dict, files: dict, exp: dict | None = None) -> dict:
        res = self.renderer.render(args, files, exp=exp)
        res["info"]["exp"] = exp or {}
        res["info"]["comfy_flags"] = self.comfy_flags
        res["timings"]["boot_s"] = self.boot_s
        return res

    def _render_lab_ref_encoded(self, args: dict, files: dict) -> tuple[dict, dict]:
        """`_render_lab`, plus every output also encoded the way the frozen reference's VHS (snapshot pin)
        encodes it: float→uint8 truncated, not rounded, and the main_pass args of the reference tree's own
        format files. The lab's VHS is bumped (vendor/pins.json) and encodes differently (+0.5 rounding,
        RGB-tagged input, scale=out_color_matrix=bt709), so only these copies can be pixel-identical to the
        reference. Renders with `pipeline.REFERENCE_EXP` (the graph's values for the defaults batch 1 changed), so
        the gate compares code paths, not those choices.
        Returns (result, {output filename: reference-style mp4 bytes})."""
        import numpy as np
        import torch

        from tflab import pipeline

        vhs_utils = next(m for n, m in sys.modules.items() if n.endswith("videohelpersuite.utils"))
        formats = Path(COMFY_REF) / "custom_nodes" / "ComfyUI-VideoHelperSuite" / "video_formats"
        encoded: dict[str, bytes] = {}
        save_video = pipeline.save_video

        def save_video_twice(images, fps, prefix, settings):
            path = save_video(images, fps, prefix, settings)
            fmt = json.loads((formats / f"{settings['format'].split('/', 1)[1]}.json").read_text())
            main = [str(settings[a[0]]) if isinstance(a, list) else a for a in fmt["main_pass"]]
            # uint8 (RIFE's quantize, the final video only): already rounded the lab's way (+0.5), ≤ 1 LSB off
            # the reference's truncation, under the final video's RIFE noise; the first pass stays float
            frames = images.cpu().numpy() if images.dtype == torch.uint8 else \
                np.clip(images.cpu().numpy() * 255, 0, 255).astype(np.uint8)
            out = path.with_name(f"{path.stem}_refenc.mp4")
            subprocess.run([vhs_utils.ffmpeg_path, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{frames.shape[2]}x{frames.shape[1]}", "-r", str(fps), "-i", "-", *main, str(out)],
                           input=frames.tobytes(), check=True)
            encoded[path.name] = out.read_bytes()
            return path

        pipeline.save_video = save_video_twice
        try:
            res = self._render_lab(args, files, pipeline.REFERENCE_EXP)
        finally:
            pipeline.save_video = save_video
        return res, {o["filename"]: encoded[o["filename"]] for o in res["outputs"].values()}

    @modal.method()
    def render_exp(self, args: dict, files: dict | None = None, exp: dict | None = None,
                   control: dict | None = None) -> dict:
        """`render` + metrics for the experiment batch: `shape_f1` (how well the first pass follows its control
        signal, tflab/compare.py) always; with `control` ({output name: mp4 bytes} of the reference render) also
        `vs_control` per output (identical pixels, max-abs, PSNR, SSIM)."""
        from tflab.compare import compare_videos, shape_f1

        res = self._render_lab(args, files or {}, exp)
        out = {k: o["bytes"] for k, o in res["outputs"].items()}
        metrics = {"shape_f1": shape_f1(out["control_signal_preview"], out["first_pass_video"])}
        if control:
            metrics["vs_control"] = {k: compare_videos(control[k], out[k]) for k in control if k in out}
        res["metrics"] = metrics
        return res

    @modal.method()
    def draft_finish(self, args: dict, files: dict | None = None) -> dict:
        """The draft → finish gate on one container: a full render of `args`, then a draft of the same args and a
        finish of that draft (`finish_from`, no files). Returns the three responses."""
        full = self._render_lab(args, files or {})
        draft = self._render_lab({**args, "draft": True}, files or {})
        finish = self._render_lab({"finish_from": draft["request_id"]}, {})
        return {"full": full, "draft": draft, "finish": finish}

    @modal.method()
    def warm(self, renders: list[tuple]) -> list[float]:
        """Render each (args, files[, exp]) and drop the outputs: loads the models / detectors those paths use, so
        the timed renders that follow on this container measure work, not first loads. Returns render seconds."""
        return [self._render_lab(r[0], r[1], r[2] if len(r) > 2 else None)["timings"]["render_s"] for r in renders]

    @modal.method()
    def compare(self, a: dict, b: dict) -> dict:
        """Compare two renders' outputs ({name: mp4 bytes}, a = baseline, b = candidate): per-output
        report + a sheet of the final video (first / middle / last frame: a | b | |diff|×4)."""
        from tflab.compare import compare_videos, comparison_sheet

        report = {k: compare_videos(a[k], b[k]) for k in a if k in b}
        return {"report": report, "sheet": comparison_sheet(a["output_video"], b["output_video"])}

    @modal.method()
    def touched(self) -> dict:
        """Trace mode: vendored files (relative to vendor/ComfyUI) opened, listed or imported so far."""
        return {"opened": sorted(_OPENED), "listed": sorted(_LISTED), "imported": sorted(_imported())}

    @modal.method()
    def rife_bench(self, video: bytes, configs: list[dict], multiplier: int = 3) -> list[dict]:
        """Time step 14 (loop + RIFE VFI) alone on the frames of `video`, once per entry of `configs`
        (RIFE_OPTS overrides; repeats allowed, they show warm-cache and compile warm-up), and compare each
        result to the first config's (PSNR / SSIM over all frames, uint8 like the encoder sees them)."""
        import numpy as np
        import torch

        from tflab import pipeline
        from tflab.compare import _ssim, decode_video

        frames = torch.from_numpy(decode_video(video).copy()).float() / 255
        looped = torch.cat((frames, frames[0:1].clone()), dim=0)
        rows, ref = [], None
        for cfg in configs:
            opts = {**pipeline.RIFE_OPTS, **cfg}
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            out = pipeline.node("RIFE VFI", ckpt_name="rife47.pth", frames=looped, clear_cache_after_n_frames=36,
                                multiplier=multiplier, fast_mode=True, ensemble=True, scale_factor=1, **opts)[0]
            torch.cuda.synchronize()
            row = {**opts, "s": round(time.time() - t0, 2),
                   "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            u8 = (out[:-1].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
            if ref is None:
                ref = u8
            else:
                mse = float(((ref.astype(np.float32) - u8.astype(np.float32)) ** 2).mean())
                row.update(psnr=round(10 * math.log10(255 ** 2 / mse), 2) if mse else float("inf"),
                           ssim=round(_ssim(ref, u8), 4), max_abs=int(np.abs(ref.astype(np.int16) - u8).max()))
            print(f"[rife_bench] {row}", flush=True)
            rows.append(row)
        return rows

    @modal.method()
    def render_ref(self, args: dict, files: dict | None = None) -> dict:
        """The frozen reference alone (`versus`): `_render_ref`, plus how long its ComfyUI server took to
        come up on this call (0 once it's running) in timings.server_boot_s."""
        t0 = time.time()
        self._comfy_up()
        boot = round(time.time() - t0, 2)
        res = self._render_ref(args, files or {})
        res["timings"]["server_boot_s"] = boot
        return res

    # -- the reference: the production ComfyUI path, in this same container ---

    def _comfy_up(self) -> None:
        import requests

        if self.proc is None:
            self.proc = subprocess.Popen(["python", "main.py", "--listen", "127.0.0.1", "--port", str(PORT),
                                          "--disable-auto-launch", "--highvram"], cwd=COMFY_REF)
        deadline = time.time() + 300
        while True:
            try:
                if requests.get(f"http://127.0.0.1:{PORT}/system_stats", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            if self.proc.poll() is not None or time.time() > deadline:
                raise RuntimeError("reference ComfyUI server did not come up")
            time.sleep(0.5)

    def _render_ref(self, args: dict, files: dict) -> dict:
        """Production's render path: inputs staged the same way, graph injected, POST /prompt."""
        import requests

        self._comfy_up()
        t0 = time.time()
        values = contract.resolve_args(dict(args), self.spec, files)
        rid = f"ref-{uuid.uuid4().hex[:8]}"
        in_dir = Path(COMFY_REF) / "input" / rid
        graph_values = dict(values)
        graph_values["width"], graph_values["height"] = contract.first_pass_size(**values)  # the graph's size args
        folder = in_dir / "images"
        folder.mkdir(parents=True, exist_ok=True)
        for i, ref in enumerate(values["images"]):
            p = contract.normalize(contract.fetch(ref, files, in_dir / "raw"), allow_video=False)
            shutil.move(p, folder / f"{i:06d}_{p.name}")
        graph_values["images"] = str(folder)
        for name in ("control_input", "diffusion_mask"):
            if values.get(name):
                graph_values[name] = str(contract.normalize(contract.fetch(values[name], files, in_dir / name),
                                                            allow_video=True))
        workflow = contract.inject(json.loads(Path("/root/reference/workflow_api.json").read_text()),
                                   self.api, graph_values)
        r = requests.post(f"http://127.0.0.1:{PORT}/prompt", json={"prompt": workflow, "client_id": rid}, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"ComfyUI rejected the prompt: {r.text}")
        pid = r.json()["prompt_id"]
        while True:
            entry = requests.get(f"http://127.0.0.1:{PORT}/history/{pid}", timeout=10).json().get(pid)
            if entry and entry.get("status", {}).get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error: {entry['status']}")
            if entry and entry.get("status", {}).get("completed"):
                break
            time.sleep(0.5)
        outputs = {}
        for node_id, name in contract.OUTPUT_NODES.items():
            for g in (entry.get("outputs", {}).get(node_id) or {}).get("gifs", []):
                src = Path(g.get("fullpath") or Path(COMFY_REF) / "output" / g.get("subfolder", "") / g["filename"])
                if src.suffix.lower() in (".mp4", ".mov", ".webm"):
                    outputs[name] = src
        shutil.rmtree(in_dir, ignore_errors=True)
        res = {"request_id": rid, "params": values,
               "outputs": {name: {"filename": p.name, "bytes": p.read_bytes()} for name, p in outputs.items()},
               "timings": {"render_s": round(time.time() - t0, 2)}}
        for p in outputs.values():
            p.unlink(missing_ok=True)
        return res

    def _free_lab(self) -> dict:
        """Unload the lab process's models (incl. pipeline.cached_node's loader outputs and the vendored
        controlnet_aux `_DETECTORS` cache) and hand its cached VRAM back to the driver. Returns what the
        process still holds, in GB."""
        import gc

        import comfy.model_management as mm
        import torch

        from tflab import pipeline

        pipeline.model_manager().clear()  # native + leaf models (tflab/manager.py), incl. the leaf caches' entries
        pipeline._CACHE.clear()
        for m in list(sys.modules.values()):  # the detector cache's module name depends on how ComfyUI loaded it
            detectors = getattr(m, "_DETECTORS", None)
            if isinstance(detectors, dict):
                detectors.clear()
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
        torch.cuda.empty_cache()
        return {"lab_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
                "lab_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2)}

    @modal.method()
    def models_check(self, a: tuple, b: tuple) -> dict:
        """The model manager (tflab/manager.py) on ONE container, native path: `a` / `b` = (args, files, exp), `b`
        needing other models than `a`. (1) `torch.device(...)` and inference mode are per thread. (2) `a`'s models
        loaded cold in parallel, then serial and parallel again after dropping the page cache (posix_fadvise; may
        be a no-op on the volume). (3) A warm-up render, then from empty: a_ref, b_ref with the manager off
        (prefetch off, unlimited budget: loads at first use, nothing evicted, as before), then from empty: a, b with
        prefetch and a budget forced just short of b's projection, so b must evict. (4) Every output of a vs a_ref,
        b vs b_ref compared (first pass must be pixel-identical)."""
        from tflab import pipeline
        from tflab.compare import compare_videos

        mgr = pipeline.model_manager()
        rep = {"thread_local": _thread_local_modes()}
        needs = self._job_needs
        needs_a = needs(a)
        rep["load_a"] = {"parallel_cold": self._timed_load(needs_a, True, drop=False),
                         "serial": self._timed_load(needs_a, False, drop=True),
                         "parallel": self._timed_load(needs_a, True, drop=True)}
        rep["warmup_render_s"] = self.renderer.warmup()["timings"]["render_s"]

        def render(job, extra: dict) -> tuple[dict, dict]:
            res = self._render_lab(job[0], job[1], {**(job[2] or {}), **extra})
            i = res["info"]
            return res, {"render_s": res["timings"]["render_s"], "peak_vram_gb": i["peak_vram_gb"],
                         "models": i["models"], "stage_s": i["stage_s"], "size": i["size"],
                         "final_size": i["final_size"]}

        off = {"prefetch": False, "model_budget_gb": 1e6}
        mgr.clear()
        a_ref, rep["a_ref"] = render(a, off)
        b_ref, rep["b_ref"] = render(b, off)
        mgr.clear()
        a_res, rep["a"] = render(a, {})
        # b's budget: resident + b's new models (as projected), minus half the smallest model b doesn't need
        nb = needs(b)
        resident = mgr.resident()
        spare = [v for k, v in resident.items() if k not in {n.key for n in nb}]
        new = sum(mgr.estimate(n) for n in nb if n.key not in resident)
        budget = (sum(resident.values()) + new - 0.5 * min(spare)) / 1e9
        rep["b_forced"] = {"budget_gb": round(budget, 3), "resident_before_gb": round(sum(resident.values()) / 1e9, 2),
                           "new_projected_gb": round(new / 1e9, 2)}
        b_res, rep["b"] = render(b, {"model_budget_gb": budget, "model_headroom_gb": 0})
        rep["vs_ref"] = {name: {out: compare_videos(ref["outputs"][out]["bytes"], res["outputs"][out]["bytes"])
                                for out in ref["outputs"]}
                         for name, ref, res in (("a", a_ref, a_res), ("b", b_ref, b_res))}
        return rep

    @modal.method()
    def cold_load(self, job: tuple, prefetch: bool) -> dict:
        """`job`'s models loaded once on this container, before anything else read them: the cold-volume load time,
        serial (prefetch False) or parallel. `models_check` runs one of each on fresh containers side by side."""
        import torch

        cpu_max = Path("/sys/fs/cgroup/cpu.max")
        return {**self._timed_load(self._job_needs(job), prefetch, drop=False), "cpus": len(os.sched_getaffinity(0)),
                "torch_threads": torch.get_num_threads(),
                "cgroup_cpu_max": cpu_max.read_text().strip() if cpu_max.exists() else None}

    def _job_needs(self, job: tuple) -> list:
        from tflab import contract, exp as exp_mod, pipeline

        v = contract.resolve_args(dict(job[0]), self.spec, job[1])
        return pipeline.job_needs(base_model=v["base_model"], use_controlnet1=v["use_controlnet1"],
                                  preprocessor1=v["preprocessor1"], upscale_esrgan=v["upscale_esrgan"],
                                  X=exp_mod.check(job[2]))

    def _timed_load(self, needs: list, prefetch: bool, drop: bool) -> dict:
        """Unload everything, then load `needs` (in parallel, or one by one as before the manager) → seconds."""
        import torch

        from tflab import pipeline

        mgr = pipeline.model_manager()
        mgr.clear()
        dropped = _drop_page_cache([f for n in needs for f in n.files]) if drop else None
        t = time.perf_counter()
        with torch.inference_mode():
            mgr.begin(needs, prefetch=prefetch)
            for n in needs:
                mgr.get(n)
            torch.cuda.synchronize()
            r = mgr.finish()
        return {"s": round(time.perf_counter() - t, 2), "page_cache_dropped": dropped,
                "loaded": {x["key"]: x["s"] for x in r["loaded"]}, "resident_gb": r["resident_gb"]}

    def _ref_stats(self) -> dict:
        import requests

        if self.proc is None:
            return {}
        dev = requests.get(f"http://127.0.0.1:{PORT}/system_stats", timeout=5).json()["devices"][0]
        return {"ref_torch_reserved_gb": round(dev["torch_vram_total"] / 1e9, 2)}

    def _free_ref(self) -> None:
        """Ask the reference server to unload its models and empty its CUDA cache (POST /free; its prompt
        worker acts on the flags within ~10 s), then wait until it holds < 1 GB of torch-reserved VRAM."""
        import requests

        if self.proc is None:
            return
        requests.post(f"http://127.0.0.1:{PORT}/free", json={"unload_models": True, "free_memory": True}, timeout=10)
        deadline = time.time() + 60
        while time.time() < deadline:
            dev = requests.get(f"http://127.0.0.1:{PORT}/system_stats", timeout=5).json()["devices"][0]
            if dev["torch_vram_total"] < 1e9:
                return
            time.sleep(0.5)
        print("[parity] reference server still holds VRAM after /free", flush=True)

    @staticmethod
    def _vram_free_gb() -> float:
        import torch

        return round(torch.cuda.mem_get_info()[0] / 1e9, 2)

    def _probe(self) -> dict:
        """Lab-side record of what ComfyUI's memory-dependent choices saw: the free VRAM each
        cond/uncond batching decision read (comfy/samplers.py, `get_free_memory`) and the batch
        sizes the UNet actually ran ({batch: count})."""
        import collections

        import comfy.model_base
        import comfy.model_patcher

        rec = {"free_gb": [], "unet_batches": collections.Counter()}
        if getattr(self, "_probe_rec", None) is None:
            gfm = comfy.model_patcher.ModelPatcher.get_free_memory
            apply = comfy.model_base.BaseModel.apply_model

            def get_free_memory(patcher, *a, **k):
                v = gfm(patcher, *a, **k)
                if self._probe_rec is not None:
                    self._probe_rec["free_gb"].append(round(v / 1e9, 2))
                return v

            def apply_model(model, x, *a, **k):
                if self._probe_rec is not None:
                    self._probe_rec["unet_batches"][int(x.shape[0])] += 1
                return apply(model, x, *a, **k)

            comfy.model_patcher.ModelPatcher.get_free_memory = get_free_memory
            comfy.model_base.BaseModel.apply_model = apply_model
        self._probe_rec = rec
        return rec

    @modal.method()
    def parity(self, name: str, args: dict, files: dict | None = None, repeat: bool = False,
               isolate: bool = True) -> dict:
        """Render `args` through the frozen reference and through the lab pipeline, on this
        one GPU, and compare every output video frame by frame. `repeat` renders the lab
        side twice to measure its own run-to-run noise (RIFE is nondeterministic).
        `isolate`: before each side renders, the other side unloads its models and empties its CUDA
        cache, so each renders on an otherwise empty GPU (as production does). Without it, ComfyUI's
        free-VRAM-dependent cond/uncond batching (comfy/samplers.py) differs between the sides on large
        renders and the first passes diverge (docs/reference/pipeline.md, parity traps)."""
        from tflab import pipeline
        from tflab.compare import compare_videos, comparison_sheet

        files = files or {}
        args = {**args, "seed": args.get("seed", 1234)}  # both sides must draw the same seed
        vram = self._free_lab() if isolate else {}
        vram.update(self._ref_stats(), ref_start_gb=self._vram_free_gb())
        ref = self._render_ref(args, files)
        if isolate:
            self._free_ref()
        vram.update(lab_start_gb=self._vram_free_gb(), ref_after_free=self._ref_stats())
        probe = self._probe()
        lab, ref_encoded = self._render_lab_ref_encoded(args, files)
        self._probe_rec = None
        fg = probe["free_gb"]
        vram.update(lab_free_seen_gb=[min(fg), max(fg)] if fg else None, lab_unet_batches=dict(probe["unet_batches"]))
        report = {"case": name, "ref_s": ref["timings"]["render_s"], "lab_s": lab["timings"]["render_s"],
                  "info": lab["info"], "isolate": isolate, "vram": vram, "outputs": {}}
        # the gate compares the lab's frames encoded the reference's way (see _render_lab_ref_encoded);
        # `lab_encode` = vs the lab's own (bumped-VHS) encode: re-compression noise, never identical
        for out in contract.OUTPUT_NODES.values():
            a, b = ref["outputs"].get(out), lab["outputs"].get(out)
            report["outputs"][out] = {**compare_videos(a["bytes"], ref_encoded[b["filename"]]),
                                      "lab_encode": compare_videos(a["bytes"], b["bytes"])} if a and b else {
                "missing": [k for k, v in (("ref", a), ("lab", b)) if not v]}
        if repeat:  # no free in between: nothing else ran, and lab2 must hit the warm caches
            lab2 = self._render_lab(args, files, pipeline.REFERENCE_EXP)
            report["lab_vs_lab"] = compare_videos(lab["outputs"]["output_video"]["bytes"],
                                                  lab2["outputs"]["output_video"]["bytes"])
            # the deterministic outputs must repeat exactly (the 2nd render reuses cached loaders/detectors)
            report["lab_vs_lab"]["identical_pixels_by_output"] = {
                out: compare_videos(lab["outputs"][out]["bytes"], lab2["outputs"][out]["bytes"])["identical_pixels"]
                for out in contract.OUTPUT_NODES.values() if out != "output_video" and out in lab["outputs"]}
        return {"report": report, "ref": ref["outputs"], "lab": lab["outputs"],
                "sheet": comparison_sheet(ref["outputs"]["output_video"]["bytes"],
                                          lab["outputs"]["output_video"]["bytes"])}


def _thread_local_modes() -> dict:
    """What another thread sees while one thread is inside `with torch.device("cuda")` / `torch.inference_mode()`
    (the model manager's loaders rely on both being per thread)."""
    import threading

    import torch

    inside, release, seen = threading.Event(), threading.Event(), {}

    def holder():
        with torch.device("cuda"), torch.inference_mode():
            seen["holder_tensor"] = str(torch.empty(1).device)
            inside.set()
            release.wait(30)

    t = threading.Thread(target=holder)
    t.start()
    inside.wait(30)
    seen["other_thread_tensor"] = str(torch.empty(1).device)
    seen["other_thread_inference_mode"] = torch.is_inference_mode_enabled()
    release.set()
    t.join()
    seen["thread_local"] = (seen["holder_tensor"].startswith("cuda") and seen["other_thread_tensor"] == "cpu"
                            and not seen["other_thread_inference_mode"])
    return seen


def _drop_page_cache(paths: list[str]) -> int:
    """posix_fadvise(DONTNEED) on each file (symlinks resolved) → how many calls succeeded."""
    ok = 0
    for p in paths:
        try:
            fd = os.open(os.path.realpath(p), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                ok += 1
            finally:
                os.close(fd)
        except (OSError, AttributeError):
            pass
    return ok


# ---------------------------------------------------------------------------
# Local entrypoints
# ---------------------------------------------------------------------------

def _lab(gpu: str = "", **params):
    """A Lab handle on `gpu` (default GPU when empty) with the given modal.parameters (empty ones dropped)."""
    params = {k: v for k, v in params.items() if v}
    return (Lab.with_options(gpu=gpu) if gpu else Lab)(**params)


def _save_videos(d: Path, outputs: dict, prefix: str = "") -> None:
    d.mkdir(parents=True, exist_ok=True)
    for out, o in outputs.items():
        (d / f"{prefix}{out}.mp4").write_bytes(o["bytes"])


@app.local_entrypoint()
def run(case: str = "smoke", out: str = "run", gpu: str = "", rife: str = "", comfy_flags: str = ""):
    """Render one named case (see tflab/cases.py) through the lab pipeline → results/<out>/<case>/.
    `--gpu H100` (any Modal GPU string) renders on another GPU type → results/<out>/<case>-<gpu>/.
    `--rife '{"dtype": "float16", "batch_size": 8}'` overrides the RIFE node's options (pipeline.RIFE_OPTS).
    `--comfy-flags="--use-sage-attention"` boots ComfyUI with extra CLI flags (`=`: the value starts with --)."""
    args, files = cases.all_cases()[case]
    t0 = time.time()
    lab = _lab(gpu, rife=rife, comfy_flags=comfy_flags)
    res = lab.render.remote(args, files)
    d = RESULTS / out / (f"{case}-{gpu}" if gpu else case)
    _save_videos(d, res["outputs"])
    meta = {"case": case, "params": res["params"], "info": res["info"], "timings": res["timings"],
            "wall_s": round(time.time() - t0, 1)}
    (d / "result.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({**meta, "params": None, "dir": str(d)}, indent=2))


@app.local_entrypoint()
def draft_finish(case: str = "q1_regions_img2img", gpu: str = ""):
    """Draft → pick → finish gate (docs/reference/pipeline.md "Draft and finish"): `case` with the latent pass and
    ESRGAN on (1280×960 output), rendered in full, as a draft and as that draft's finish on one container (3 renders,
    ≈ 2 renders of GPU time). Compares the finish against the full render (first pass: identical or VAE-chunking
    only; output: RIFE noise) and the draft's first pass against the full one → results/draft_finish/<stamp>/."""
    args, files = cases.all_cases()[case]
    args = {**args, "use_upscale": True, "upscale_esrgan": True, "output_width": 1280, "output_height": 960}
    lab = _lab(gpu)
    res = lab.draft_finish.remote(args, files)
    out_dir = RESULTS / "draft_finish" / f"{time.strftime('%Y%m%d-%H%M%S')}-{case}"
    for k, r in res.items():
        _save_videos(out_dir / k, r["outputs"])
    full = {k: o["bytes"] for k, o in res["full"]["outputs"].items()}
    fin = {k: o["bytes"] for k, o in res["finish"]["outputs"].items()}
    drf = {k: o["bytes"] for k, o in res["draft"]["outputs"].items()}
    cmp = lab.compare.remote(full, fin)
    (out_dir / "sheet_full_vs_finish.png").write_bytes(cmp["sheet"])
    draft_fp = lab.compare.remote({"output_video": full["first_pass_video"], "first_pass_video":
                                   full["first_pass_video"]}, {"output_video": drf["first_pass_video"],
                                                               "first_pass_video": drf["first_pass_video"]})
    summary = {"case": case, "args": {k: v for k, v in args.items() if k != "images"},
               "seconds": {k: {"render_s": r["timings"]["render_s"], "total_s": r["timings"]["total_s"],
                               "stage_s": r["info"]["stage_s"]} for k, r in res.items()},
               "draft": res["draft"]["info"]["draft"], "finish_info": {k: res["finish"]["info"].get(k) for k in
                                                                       ("draft", "finished_from", "finish_warnings",
                                                                        "stage", "final_size", "size")},
               "draft_size": res["draft"]["info"]["final_size"], "full_vs_finish": cmp["report"],
               "draft_first_pass_vs_full": draft_fp["report"]["first_pass_video"]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"-> {out_dir}")


@app.local_entrypoint()
def models_check(gpu: str = "", cpu: float = 0, cold_only: bool = False):
    """The model manager on one container (`Lab.models_check`): render A = Scribble ControlNet, no upscale; render
    B = Depth (a detector with weights) + its ControlNet + latent upscale to 640 + ESRGAN, both 320², 2 s, 4 steps,
    B under a forced budget that makes it evict; plus A's models loaded cold, serial and parallel, on two fresh
    containers side by side. → results/models_check/<stamp>/report.json (≈ 3 min, 3 containers, ≈ $0.15).
    `--cpu 8` reserves that many cores per container; `--cold-only` runs only the cold-load pair (≈ $0.05)."""
    files = {**cases._matrix_styles(), "shape.png": (cases.TEST_INPUTS / "shape.png").read_bytes()}
    base = {"images": ["style0.jpg", "style1.jpg", "style2.jpg"], "n_seconds": 2, "output_width": 320,
            "output_height": 320, "n_steps": 4, "seed": 7, "use_controlnet1": True, "control_input": "shape.png",
            "controlnet_strength1": 0.6}
    a = ({**base, "preprocessor1": "Scribble_XDoG_Preprocessor", "use_upscale": False, "upscale_esrgan": False},
         files, {})
    b = ({**base, "preprocessor1": "DepthAnythingV2Preprocessor", "use_upscale": True, "upscale_esrgan": True,
          **cases.UP_320}, files, {"upscale_resolution": 640})
    lab = Lab.with_options(gpu=gpu or GPU, cpu=cpu)() if cpu else _lab(gpu)
    # cold-volume load seconds, serial vs parallel: two more fresh containers at the same time (≈ $0.03 each)
    cold = {name: lab.cold_load.spawn(a, p) for name, p in (("serial", False), ("parallel", True))}
    rep = {} if cold_only else lab.models_check.remote(a, b)
    rep["cold_containers"] = {name: f.get() for name, f in cold.items()}
    rep["cpu_reserved"] = cpu or None
    out = RESULTS / "models_check" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print(f"→ {out / 'report.json'}")


@app.local_entrypoint()
def parity(suite: str = "quick", only: str = "", repeat: bool = False, isolate: bool = True):
    """Frozen reference vs lab pipeline, case by case on one container. `--suite quick` (default:
    cases.QUICK, 2 show-like renders, ≈ $0.10) or `full` (cases.PARITY_FULL, 14 cases,
    ≈ $1); `--only q1` (substring match); `--repeat` also measures the lab's own noise.
    `--no-isolate` skips freeing the other side's VRAM before each render (see Lab.parity).
    Always on PARITY_GPU (the frozen reference can't run on Blackwell)."""
    lab = Lab.with_options(gpu=PARITY_GPU)()
    rows = []
    for name, args, files in cases.select(cases.QUICK if suite == "quick" else cases.PARITY_FULL, only):
        t0 = time.time()
        try:
            res = lab.parity.remote(name, args, files, repeat=repeat, isolate=isolate)
        except Exception as e:  # noqa: BLE001
            rows.append({"case": name, "error": f"{type(e).__name__}: {e}"[:600]})
            print(f"FAIL  {name}: {rows[-1]['error']}")
            continue
        d = RESULTS / "parity" / name
        _save_videos(d, res["ref"], "ref_")
        _save_videos(d, res["lab"], "lab_")
        (d / "sheet.png").write_bytes(res["sheet"])
        rep = {**res["report"], "wall_s": round(time.time() - t0, 1)}
        (d / "report.json").write_text(json.dumps(rep, indent=2))
        rows.append(rep)
        o, fp = rep["outputs"]["output_video"], rep["outputs"]["first_pass_video"]
        print(f"{name:<34} first_pass identical={fp.get('identical_pixels')}  final ssim={o.get('ssim')}  "
              f"ref={rep['ref_s']}s lab={rep['lab_s']}s"
              f"{'  lab_vs_lab=' + str(rep['lab_vs_lab'].get('ssim')) if 'lab_vs_lab' in rep else ''}"
              f"{'  repeat=' + str(rep['lab_vs_lab']['identical_pixels_by_output']) if 'lab_vs_lab' in rep else ''}")
    (RESULTS / "parity").mkdir(parents=True, exist_ok=True)
    (RESULTS / "parity" / f"parity-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(rows, indent=2))


@app.local_entrypoint()
def versus(ref_gpu: str = "H100", gpu: str = "", suite: str = "quick", only: str = ""):
    """Before/after showcase: the frozen reference (the original ComfyUI graph) on `ref_gpu` vs the lab
    pipeline on `gpu` (default GPU), both at once, each one container rendering the cases back to back
    (cold container first). The reference can't run on Blackwell, so its default is H100, the fastest
    card it runs on. → results/versus/<stamp>/: per case ref_* / lab_* mp4s + sbs.mp4 (reference left,
    lab right, labelled), summary.json and summary.md (per-render and batch seconds)."""
    from concurrent.futures import ThreadPoolExecutor

    picked = cases.select(cases.QUICK if suite == "quick" else cases.PARITY_FULL, only)
    out_dir = RESULTS / "versus" / time.strftime("%Y%m%d-%H%M%S")
    sides = {"ref": (ref_gpu, "ComfyUI reference"), "lab": (gpu or GPU, "TextureFlow lab")}

    def batch(side: str) -> dict:
        g = sides[side][0]
        h = Lab.with_options(gpu=g)()
        fn = h.render_ref if side == "ref" else h.render
        t0, rows = time.time(), []
        for name, args, files in picked:
            t1 = time.time()
            res = fn.remote(args, files)
            _save_videos(out_dir / name, res["outputs"], f"{side}_")
            rows.append({"case": name, "render_s": res["timings"]["render_s"], "wall_s": round(time.time() - t1, 1),
                         **{k: v for k, v in res["timings"].items() if k in ("boot_s", "server_boot_s")}})
        return {"gpu": g, "renders": rows, "render_s_total": round(sum(r["render_s"] for r in rows), 1),
                "wall_s_total": round(time.time() - t0, 1)}

    with ThreadPoolExecutor(max_workers=2) as pool:
        result = dict(zip(sides, pool.map(batch, sides), strict=True))
    font = "/System/Library/Fonts/Supplemental/Arial.ttf"
    for i, (name, _, _) in enumerate(picked):
        d = out_dir / name
        labels = [f"{sides[s][1]} - {result[s]['gpu']} - {result[s]['renders'][i]['render_s']} s" for s in sides]
        draw = [f"drawtext=fontfile={font}:text='{t}':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6"
                f":boxborderw=8" for t in labels]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(d / "ref_output_video.mp4"),
                        "-i", str(d / "lab_output_video.mp4"), "-filter_complex",
                        f"[0]{draw[0]}[a];[1]{draw[1]}[b];[a][b]hstack=shortest=1",
                        "-c:v", "h264_videotoolbox", "-b:v", "40M", "-pix_fmt", "yuv420p", str(d / "sbs.mp4")],
                       check=False)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    lines = ["| case | " + " | ".join(f"{sides[s][1]} ({result[s]['gpu']}) s" for s in sides) + " | speedup |",
             "|---|---|---|---|"]
    for i, (name, _, _) in enumerate(picked):
        r, la = result["ref"]["renders"][i]["render_s"], result["lab"]["renders"][i]["render_s"]
        lines.append(f"| {name} | {r} | {la} | {r / la:.2f}× |")
    r, la = result["ref"]["render_s_total"], result["lab"]["render_s_total"]
    lines.append(f"| **render total** | **{r}** | **{la}** | **{r / la:.2f}×** |")
    walls = [result[s]["wall_s_total"] for s in sides]
    lines.append(f"| wall total (incl. cold start) | {walls[0]} | {walls[1]} | |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\n-> {out_dir}")


BASELINES = Path.home() / ".cache" / "textureflow-lab" / "baselines"  # shared by every worktree


def _case_fingerprint(args: dict, files: dict) -> str:
    """Hash of a case's args + input bytes: a baseline is only valid for the exact case it rendered."""
    import hashlib

    h = hashlib.sha256(json.dumps(args, sort_keys=True).encode())
    for k in sorted(files):
        h.update(k.encode() + hashlib.sha256(files[k]).digest())
    return h.hexdigest()[:16]


def _git_head() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True)
    return r.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")


@app.local_entrypoint()
def ab(only: str = "", baseline: str = "main", save: bool = False, label: str = "", gpu: str = "", rife: str = "",
       comfy_flags: str = "", exp: str = ""):
    """Fast A/B loop: render the QUICK suite on the lab pipeline only (cases in parallel, one container
    each) and compare each case against
    its stored baseline render (~/.cache/textureflow-lab/baselines/<baseline>/<case>/; no reference
    re-render). A case with no baseline, or whose args/inputs changed since its baseline (fingerprint
    mismatch), becomes the new baseline automatically; `--save` re-baselines every case (e.g. after
    merging a change you want to measure from). Writes results/ab/<stamp>[-label]/: per case the
    new mp4s, sheet.png (baseline | new | diff) and report.json, plus overview.png and summary.json.
    Baselines are per GPU type (renders differ across GPUs): `--gpu L40S` compares within L40S.
    `--rife '{...}'` / `--comfy-flags="..."` override the RIFE options / add ComfyUI flags, as in `run`;
    `--exp '{"native": true}'` renders every case with those experiment knobs (tflab/exp.py)."""
    lab = _lab(gpu, rife=rife, comfy_flags=comfy_flags)
    knobs = json.loads(exp) if exp else None
    base_dir = BASELINES / baseline / (gpu or GPU)
    head = _git_head()
    stamp = time.strftime("%Y%m%d-%H%M%S") + (f"-{label}" if label else "")
    out_dir = RESULTS / "ab" / stamp
    rows, sheets = [], []
    picked = cases.select(cases.QUICK, only)
    # All cases at once: one container each (max_containers=3), so the wall time is one boot + the slowest case.
    calls = [(name, args, files, lab.render.spawn(args, files, knobs)) for name, args, files in picked]
    for name, args, files, call in calls:
        res = call.get()
        new = {k: o["bytes"] for k, o in res["outputs"].items()}
        d = out_dir / name
        _save_videos(d, res["outputs"])
        row = {"case": name, "render_s": res["timings"]["render_s"], "stage_s": res["info"]["stage_s"],
               "attention": res["info"]["attention"],
               "fingerprint": _case_fingerprint(args, files), "commit": head}
        bd = base_dir / name
        meta = json.loads((bd / "result.json").read_text()) if (bd / "result.json").exists() else None
        rebase = save or meta is None or meta.get("fingerprint") != row["fingerprint"]
        if meta and rebase and not save:
            print(f"NOTE  {name}: args/inputs changed since its baseline → this render becomes the new baseline")
        if not rebase:
            old = {p.stem: p.read_bytes() for p in bd.glob("*.mp4")}
            old_meta = meta
            row["baseline_commit"] = meta.get("commit")
            cmp = lab.compare.remote(old, new)
            (d / "sheet.png").write_bytes(cmp["sheet"])
            sheets.append(d / "sheet.png")
            row.update(baseline_render_s=old_meta["render_s"],
                       first_pass_identical=cmp["report"]["first_pass_video"].get("identical_pixels"),
                       first_pass_ssim=cmp["report"]["first_pass_video"].get("ssim"),
                       final_ssim=cmp["report"]["output_video"].get("ssim"),
                       stage_delta_s={k: round(v - old_meta["stage_s"].get(k, 0), 2)
                                      for k, v in res["info"]["stage_s"].items()})
        (d / "report.json").write_text(json.dumps(row, indent=2))
        rows.append(row)
        if rebase:
            if bd.exists():
                shutil.rmtree(bd)
            _save_videos(bd, res["outputs"])
            (bd / "result.json").write_text(json.dumps(row, indent=2))
            row["new_baseline"] = True
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    if sheets:  # one image to eyeball: every case's sheet, stacked
        inputs = sum((["-i", str(p)] for p in sheets), [])
        n = len(sheets)
        if n == 1:
            chain = "[0]scale=1536:-2"
        else:
            chain = "".join(f"[{i}]scale=1536:-2[s{i}];" for i in range(n))
            chain += "".join(f"[s{i}]" for i in range(n)) + f"vstack={n}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", chain,
                        str(out_dir / "overview.png")], check=False)
    print(f"{'case':<26}{'render_s':>9}{'base_s':>8}{'fp_identical':>14}{'fp_ssim':>9}{'final_ssim':>11}"
          "  biggest stage moves")
    for r in rows:
        moves = sorted((r.get("stage_delta_s") or {}).items(), key=lambda kv: -abs(kv[1]))[:3]
        print(f"{r['case']:<26}{r['render_s']:>9}{str(r.get('baseline_render_s', '-')):>8}"
              f"{str(r.get('first_pass_identical', '-')):>14}{str(r.get('first_pass_ssim', '-')):>9}"
              f"{str(r.get('final_ssim', '-')):>11}  " + ", ".join(f"{k} {v:+.1f}s" for k, v in moves))
    if rows:
        print(f"   attention: {rows[0].get('attention')}  comfy_flags: {comfy_flags or '-'}")
    fresh = [r["case"] for r in rows if r.get("new_baseline")]
    print(f"-> {out_dir}" + (f"  (new baseline for: {', '.join(fresh)})" if fresh else "")
          + f"\n   baseline: {base_dir} (rendered at {rows[0].get('baseline_commit', head) if rows else '-'})")


@app.local_entrypoint()
def trace(only: str = ""):
    """Render every traceable case in a trace-mode container and record which vendored files
    were opened / listed / imported → results/trace/touched.json (input to tools/prune.py)."""
    names = [n for n in cases.all_cases() if n not in cases.TRACE_SKIP]
    lab = Lab(trace=True)
    failed = []
    for name, args, files in cases.select(names, only):
        t0 = time.time()
        try:
            # the ComfyUI path: what it reads is a superset of the native path's (tokenizer, rife_arch, aux),
            # and tools/prune.py must keep its node code
            res = lab.render.remote(args, files, {"native": False, "style_blend": "attention"})  # tokens: native
            print(f"ok    {name:<34} {res['timings']['render_s']}s (wall {time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}"[:600])
    touched = lab.touched.remote()
    d = RESULTS / "trace"
    d.mkdir(parents=True, exist_ok=True)
    (d / "touched.json").write_text(json.dumps({**touched, "failed": failed}, indent=2))
    print({k: len(v) for k, v in touched.items()}, f"failed={failed}", "->", d / "touched.json")


RIFE_SWEEP = [{}, {}, {"dtype": "float16"}, {"dtype": "float16", "batch_size": 4},
              {"dtype": "float16", "batch_size": 8}, {"dtype": "bfloat16", "batch_size": 8},
              {"dtype": "float16", "batch_size": 8, "torch_compile": True},
              {"dtype": "float16", "batch_size": 8, "torch_compile": True}]


@app.local_entrypoint()
def rife_bench(video: str = "results/bench/bench_hd_15s-RTX-PRO-6000/output_video.mp4", every: int = 3,
               configs: str = "", gpu: str = ""):
    """Time RIFE alone on one container: frames = every `every`-th frame of `video` (default: the 1920-px
    HD bench output at 24 fps → its 8 fps source frames), one run per config (`--configs` JSON list of
    RIFE_OPTS overrides; default RIFE_SWEEP: fp32 twice = noise floor, then fp16 / batching / bf16 / compile).
    Quality = PSNR / SSIM of each run vs the first → results/rife_bench/."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(ROOT / video), "-vf", f"select=not(mod(n\\,{every}))",
                        "-fps_mode", "vfr", "-c:v", "h264_videotoolbox", "-b:v", "60M", f.name], check=True)
        src = Path(f.name).read_bytes()
    rows = _lab(gpu).rife_bench.remote(src, json.loads(configs) if configs else RIFE_SWEEP)
    d = RESULTS / "rife_bench"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"rife-{gpu or GPU}-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['dtype']:<9} batch={r['batch_size']:<3} compile={str(r['torch_compile']):<6} {r['s']:>7}s "
              f"VRAM {r['peak_vram_gb']:>6} GB  psnr={r.get('psnr', '-')} ssim={r.get('ssim', '-')}")


# Modal list prices, $/h (modal.com/pricing, 2026-10-21) — for the cost column only.
GPU_USD_PER_H = {"L4": 0.80, "A10": 1.10, "L40S": 1.95, "A100-40GB": 2.10, "A100-80GB": 2.50,
                 "RTX-PRO-6000": 3.03, "H100": 3.95, "H200": 4.54, "B200": 6.25}


@app.local_entrypoint()
def bench(case: str = "bench_hd_15s", gpus: str = "L4,A10,L40S,A100-40GB,H100", runs: int = 1, comfy_flags: str = ""):
    """Render `case` `runs` times on each GPU type (in parallel, one container per GPU) and
    tabulate boot, render seconds, per-stage seconds, peak VRAM and $ per render → results/bench/.
    `--runs 2` shows warm-container numbers; `--comfy-flags="..."` as in `run`."""
    from concurrent.futures import ThreadPoolExecutor

    args, files = cases.all_cases()[case]

    def one(gpu: str) -> dict:
        lab = _lab(gpu, comfy_flags=comfy_flags)
        rows = []
        for i in range(runs):
            t0 = time.time()
            try:
                res = lab.render.remote(args, files)
            except Exception as e:  # noqa: BLE001
                rows.append({"gpu": gpu, "run": i, "error": f"{type(e).__name__}: {e}"[:400]})
                break
            t = res["timings"]
            usd = GPU_USD_PER_H.get(gpu, 0) / 3600
            rows.append({"gpu": gpu, "run": i, "device": res["info"]["gpu"], "boot_s": t["boot_s"],
                         "render_s": t["render_s"], "wall_s": round(time.time() - t0, 1),
                         "usd_render": round(t["render_s"] * usd, 3),
                         "peak_vram_gb": res["info"]["peak_vram_gb"], "stage_s": res["info"]["stage_s"]})
            if i == 0:
                _save_videos(RESULTS / "bench" / f"{case}-{gpu}", {"output_video": res["outputs"]["output_video"]})
        return rows

    gpu_list = gpus.split(",")
    with ThreadPoolExecutor(max_workers=len(gpu_list)) as pool:
        rows = [r for rs in pool.map(one, gpu_list) for r in rs]
    d = RESULTS / "bench"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"bench-{case}-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(rows, indent=2))
    print(f"{'gpu':<14}{'run':>4}{'boot_s':>8}{'render_s':>10}{'$/render':>10}{'VRAM GB':>9}  top stages")
    for r in rows:
        if "error" in r:
            print(f"{r['gpu']:<14}{r['run']:>4}  ERROR {r['error']}")
            continue
        top = sorted(r["stage_s"].items(), key=lambda kv: -kv[1])[:4]
        print(f"{r['gpu']:<14}{r['run']:>4}{r['boot_s']:>8}{r['render_s']:>10}{r['usd_render']:>10}"
              f"{r['peak_vram_gb']:>9}  " + ", ".join(f"{k} {v:.0f}s" for k, v in top))


# ---------------------------------------------------------------------------
# Experiment batch 1 (docs/reference/lab.md, "Experiment batches"): lab weights + the resumable batch
# ---------------------------------------------------------------------------

fetch_image = modal.Image.debian_slim(python_version="3.11").pip_install("requests==2.32.5")


@app.function(image=fetch_image, volumes={LAB_WEIGHTS: lab_weights_vol}, timeout=3600,
              secrets=[modal.Secret.from_dict({"CIVITAI_TOKEN": os.environ.get("CIVITAI_TOKEN", "")})])
def fetch_weights(files: list[dict]) -> list[dict]:
    """Download `experiments/weights.json` entries into the lab weights volume (skips files already there with
    the right sha256; verifies sha256 when the manifest has one). Returns per file: path, bytes, sha256, status."""
    import hashlib

    import requests

    def sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while chunk := fh.read(1 << 24):
                h.update(chunk)
        return h.hexdigest()

    rows = []
    for f in files:
        dst = Path(LAB_WEIGHTS) / f["path"]
        if dst.exists():
            h = sha256(dst)
            if not f.get("sha256") or h == f["sha256"]:
                rows.append({"path": f["path"], "bytes": dst.stat().st_size, "sha256": h, "status": "present"})
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        headers = {}
        if "civitai.com" in f["url"] and os.environ.get("CIVITAI_TOKEN"):
            headers["Authorization"] = f"Bearer {os.environ['CIVITAI_TOKEN']}"
        h = hashlib.sha256()
        try:
            with requests.get(f["url"], stream=True, timeout=60, headers=headers, allow_redirects=True) as r:
                r.raise_for_status()
                with open(tmp, "wb") as out:
                    for chunk in r.iter_content(1 << 22):
                        out.write(chunk)
                        h.update(chunk)
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            rows.append({"path": f["path"], "status": f"error: {type(e).__name__}: {e}"[:300]})
            continue
        digest = h.hexdigest()
        if f.get("sha256") and digest != f["sha256"]:
            tmp.unlink(missing_ok=True)
            rows.append({"path": f["path"], "sha256": digest, "status": "error: sha256 mismatch"})
            continue
        tmp.rename(dst)
        rows.append({"path": f["path"], "bytes": dst.stat().st_size, "sha256": digest, "status": "downloaded"})
        print(rows[-1], flush=True)
    lab_weights_vol.commit()
    return rows


@app.local_entrypoint()
def weights(only: str = ""):
    """Fill the lab weights volume from experiments/weights.json (`--only` substring filter); prints each file's
    sha256 and writes any newly learned sha256 / bytes back into the manifest."""
    path = ROOT / "experiments" / "weights.json"
    manifest = json.loads(path.read_text())
    picked = [f for f in manifest["files"] if not only or any(k in f["path"] for k in only.split(","))]
    rows = {r["path"]: r for r in fetch_weights.remote(picked)}
    for f in manifest["files"]:
        r = rows.get(f["path"])
        if r and r.get("sha256") and not r["status"].startswith("error"):
            f["sha256"], f["bytes"] = r["sha256"], r.get("bytes", f.get("bytes"))
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    for r in rows.values():
        print(f"{r['status'][:60]:<62} {r['path']}")


def _transient(e: BaseException) -> bool:
    """A client-side connection failure (the call never ran, or its result never arrived), not a render error.
    Batch 2b lost 24 jobs in one second to "'Connection' object has no attribute '_transport'" (a dropped gRPC
    channel in the local Modal client)."""
    import modal.exception

    if isinstance(e, (ConnectionError, TimeoutError, modal.exception.ConnectionError)):
        return True
    return "_transport" in str(e) or "Connection" in type(e).__name__


def _fingerprint(job: dict) -> str:
    """A batch job's identity: case args + input bytes + exp. A finished job is skipped while this matches."""
    import hashlib

    h = hashlib.sha256(_case_fingerprint(job["args"], job["files"]).encode())
    h.update(json.dumps(job["exp"], sort_keys=True).encode())
    return h.hexdigest()[:16]


@app.local_entrypoint()
def batch(stamp: str = "", only: str = "", workers: int = 3, dry_run: bool = False, validate: bool = False,
          plan: str = "plan"):
    """Experiment batch: render every job of experiments/<plan>.py (`plan` = batch 1, `plan2` = batch 2)
    → results/batch/<stamp>/<group>/<case>/<variant>/
    (4 mp4s + result.json: args, exp, render/stage seconds, metrics vs the job's control, commit). Resumable: a job
    whose result.json fingerprint matches is skipped, so re-running with the same `--stamp` renders only what is
    missing or failed (error.json). References (controls) render first; each other job waits for its control and
    gets metrics against it. `--only` = comma-separated substrings of `group/case/variant`. `--workers` = parallel
    renders = containers (> 3 raises max_containers for this run only; needs Xander's OK). `--validate`: the tiny
    one-render-per-code-path set (plan.validation_jobs) instead of the batch. Build the page afterwards:
    `uv run tools/batch_review.py results/batch/<stamp>`."""
    import importlib
    import threading
    from concurrent.futures import ThreadPoolExecutor

    plan_name, plan = plan, importlib.import_module(f"experiments.{plan}")

    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS / "batch" / stamp
    jobs = plan.validation_jobs() if validate else plan.jobs()
    manifest = [{"key": plan.job_key(j), "group": j["group"], "case": j["case"], "variant": j["variant"],
                 "label": j["label"], "exp": j["exp"], "control": plan.control_key(j),
                 "args": {k: v for k, v in j["args"].items() if k != "images"}} for j in jobs]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps({"stamp": stamp, "plan": plan_name, "jobs": manifest,
                                                       "about": plan.ABOUT, "focus": plan.FOCUS}, indent=2))
    if only:
        keep = only.split(",")
        jobs = [j for j in jobs if any(k in plan.job_key(j) for k in keep)]

    def done(j: dict) -> bool:
        p = out_dir / plan.job_key(j) / "result.json"
        return p.exists() and json.loads(p.read_text()).get("fingerprint") == _fingerprint(j)

    todo = [j for j in jobs if not done(j)]
    todo.sort(key=lambda j: bool(plan.control_key(j)))  # references first (FIFO pool: no waiting-on-queued deadlock)
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to render -> {out_dir}")
    if dry_run:
        for j in todo:
            print(f"  {plan.job_key(j):<40} control={plan.control_key(j) or '-':<24} exp={j['exp']}")
        return

    head = _git_head()
    lab = Lab.with_options(max_containers=workers)() if workers > 3 else Lab()  # > 3: Xander's OK per run
    # One warm-up call per worker, all at once: one input per container, so each lands on its own container
    # and loads the shared models before the timed jobs (first loads would otherwise land in their stage_s).
    t_warm = time.time()
    warm = [lab.warm.spawn(plan.warmup_renders()) for _ in range(min(workers, len(todo)))]
    print(f"warm-up: {[w.get() for w in warm]} s render, {time.time() - t_warm:.0f} s wall")
    events = {plan.job_key(j): threading.Event() for j in todo}
    t_start = time.time()
    lock = threading.Lock()
    stats = {"ok": 0, "failed": 0, "render_s": 0.0}

    def one(j: dict) -> None:
        key, ctl = plan.job_key(j), plan.control_key(j)
        d = out_dir / key
        try:
            if ctl in events:
                events[ctl].wait()
            control = None
            if ctl:
                cd = out_dir / ctl
                if not (cd / "result.json").exists():
                    raise RuntimeError(f"control {ctl} missing (failed?)")
                control = {k: (cd / f"{k}.mp4").read_bytes() for k in ("first_pass_video", "output_video")}
            t0 = time.time()
            for attempt in range(3):  # a dropped client connection fails the call before it reaches a GPU: re-send
                try:
                    res = lab.render_exp.remote(j["args"], j["files"], j["exp"], control)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 2 or not _transient(e):
                        raise
                    print(f"retry {key} after {type(e).__name__}: {e}"[:200], flush=True)
                    time.sleep(10 * (attempt + 1))
            _save_videos(d, res["outputs"])
            (d / "error.json").unlink(missing_ok=True)
            meta = {"key": key, "group": j["group"], "case": j["case"], "variant": j["variant"], "label": j["label"],
                    "control": ctl, "exp": j["exp"], "fingerprint": _fingerprint(j), "commit": head,
                    "render_s": res["timings"]["render_s"], "stage_s": res["info"]["stage_s"],
                    "metrics": res["metrics"], "info": res["info"], "timings": res["timings"],
                    "params": {k: v for k, v in res["params"].items() if k != "images"},
                    "wall_s": round(time.time() - t0, 1)}
            (d / "result.json").write_text(json.dumps(meta, indent=2))
            fp = (res["metrics"].get("vs_control") or {}).get("first_pass_video", {})
            with lock:
                stats["ok"] += 1
                stats["render_s"] += meta["render_s"]
                print(f"ok   {key:<40} {meta['render_s']:>7}s  shape_f1={res['metrics']['shape_f1']}  "
                      f"fp_ssim={fp.get('ssim', '-')} identical={fp.get('identical_pixels', '-')}", flush=True)
        except Exception as e:  # noqa: BLE001
            d.mkdir(parents=True, exist_ok=True)
            (d / "error.json").write_text(json.dumps({"key": key, "error": f"{type(e).__name__}: {e}"[:2000],
                                                      "commit": head, "exp": j["exp"]}, indent=2))
            with lock:
                stats["failed"] += 1
                print(f"FAIL {key:<40} {type(e).__name__}: {e}"[:400], flush=True)
        finally:
            if key in events:
                events[key].set()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    wall = round(time.time() - t_start, 1)
    summary = {**stats, "wall_s": wall, "workers": workers, "commit": head, "stamp": stamp,
               "render_usd": round(stats["render_s"] * GPU_USD_PER_H[GPU] / 3600, 2)}
    runs = out_dir / "runs.jsonl"
    with runs.open("a") as f:
        f.write(json.dumps({**summary, "only": only, "n_todo": len(todo), "t": time.strftime("%F %T")}) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"-> {out_dir}\n   review page: uv run tools/batch_review.py {out_dir}")

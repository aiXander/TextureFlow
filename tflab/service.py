"""The render core every TextureFlow backend wraps, so the render contract can't drift between them.

`Renderer` owns everything between "args + files in" and "response dict out": weights linked into the
ComfyUI-layout tree, the arg spec (spec.yaml) loaded, args resolved + validated, media staged,
`pipeline.texture_flow`, the four mp4s read back as bytes, timings, cleanup. The diffusion runs `tflab/native`,
so ComfyUI itself is never loaded unless a backend asks for its nodes (`comfy=True`: the lab's experiments).
Backends add only their own plumbing around it:

  deploy.py  TextureFlow  production (Modal app `textureflow`): GPU snapshot, `cold_start` / `boot_s` /
                          `restore_s`, the outputs volume, warmth, stopping a container whose CUDA broke
  lab.py     Lab          the lab: vendor copy, frozen reference tree, trace / RIFE / flag overrides
  (planned)  local worker the desktop job server (docs/TODO/local-gpu.md)

The response (the contract WZRD reads, docs/reference/deploy.md):

    {"request_id": str,
     "outputs": {"output_video" | "first_pass_video" | "control_signal_preview" | "mapping_motion_preview":
                 {"filename", "bytes", "mime"}},
     "params": the resolved args (incl. the drawn seed),
     "info": pipeline info (stage_s, sizes, ...) + app, gpu, peak_vram_gb, attention,
             + draft: {"id", "expires_at", "bytes"} (the bundle a later finish_from=<id> finishes; None without one),
             + finished_from / finish_warnings on a finish,
     "timings": {"prep_s", "queue_s", "render_s", "total_s"}}   # wrappers add cold_start / boot_s / restore_s

Draft → pick → finish (`tflab/drafts.py`): with a `draft_dir`, every native render saves a bundle under
`<draft_dir>/<request_id>/` (its first-pass latent, staged inputs, previews, resolved args) that lives
`drafts.TTL_H`; a render with `finish_from=<request_id>` runs only the finish stage from it.
"""

from __future__ import annotations

import os
import shutil
import time
import uuid
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent.parent / "reference"  # /root/reference on Modal; the repo's locally

# Warm-up render (production's GPU snapshot takes it at boot): generated inputs, no network.
WARMUP_ARGS = {
    "images": ["w0.png", "w1.png", "w2.png"], "n_seconds": 2, "output_width": 320, "output_height": 320,
    "n_steps": 4,
    "use_upscale": False, "upscale_esrgan": False, "use_controlnet1": True, "control_input": "shape.png",
    "preprocessor1": "Scribble_XDoG_Preprocessor", "seed": 0,
}


def warmup_files() -> dict[str, bytes]:
    import io

    from PIL import Image, ImageDraw

    def png(im) -> bytes:
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue()

    files = {f"w{i}.png": png(Image.new("RGB", (512, 512), c))
             for i, c in enumerate([(200, 60, 40), (40, 160, 90), (50, 70, 210)])}
    shape = Image.new("RGB", (320, 320), "black")
    ImageDraw.Draw(shape).ellipse((60, 60, 260, 260), outline="white", width=24)
    files["shape.png"] = png(shape)
    return files


def link_weights(weights_root: str, comfy_root: str) -> None:
    """Symlink every file under `weights_root` to the same ComfyUI-relative path under `comfy_root`
    (`models.json` lists them). Existing files and links are kept; half-downloaded `.part` files skipped."""
    root = Path(weights_root)
    for src in root.rglob("*"):
        if not src.is_file() or src.name.endswith(".part"):
            continue
        dst = Path(comfy_root) / src.relative_to(root)
        if dst.exists() or dst.is_symlink():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)


class GpuPoisoned(RuntimeError):
    """The CUDA context is broken: every later render in this process would fail too. The caller must drop
    the process (Modal: `stop_fetching_inputs`; a local worker: restart). The original error is `__cause__`."""


# ComfyUI CLI flags when a backend loads ComfyUI (`comfy=True`): --highvram keeps every loaded model on the GPU;
# --disable-api-nodes skips importing ComfyUI's cloud API nodes, which no render runs (≈ 1 s of boot).
COMFY_FLAGS = ("--highvram", "--disable-api-nodes")


class Renderer:
    """The render contract over one ComfyUI-layout tree (`comfy_root`: the vendored tree, weights linked in; the
    leaf steps read the preprocessor / RIFE code and the native text encoder its tokenizer from it). Defaults
    are the Modal containers' paths.

    `comfy`: also load ComfyUI in-process with `flags` (default `COMFY_FLAGS`), so renders can take the ComfyUI
    nodes' path for steps 6–12 (`exp={"native": False}` or a knob only they implement). Production leaves it off.
    `app`: the backend's name, reported as `info.app`. `rid_prefix`: request ids are `<prefix>-<stamp>-<hex>`.
    `draft_dir`: where draft bundles live (`tflab/drafts.py`): any directory, plain disk or a mounted volume
    (production: the outputs volume; a local GPU box: e.g. `~/textureflow/drafts`); None = no bundles, and
    `finish_from` is refused. The wrapper makes another container's writes visible (Modal: volume reload).
    `sweep_drafts`: delete expired bundles at boot and before each render (a local disk has no cron; production
    leaves it off: `deploy.py::sweep_outputs` runs hourly). The Renderer keeps no outputs itself; a backend that
    stores them (the job server's job dirs) expires them after `drafts.TTL_H` too."""

    def __init__(self, comfy_root: str = "/root/ComfyUI", weights_root: str = "/weights",
                 flags: tuple[str, ...] = COMFY_FLAGS, app: str = "textureflow", rid_prefix: str = "tf",
                 comfy: bool = False, draft_dir: str | None = None, sweep_drafts: bool = False):
        self.comfy_root, self.weights_root = comfy_root, weights_root
        self.flags, self.app, self.rid_prefix, self.comfy = tuple(flags), app, rid_prefix, comfy
        self.draft_dir, self.sweep_drafts = draft_dir, sweep_drafts and bool(draft_dir)
        self.git_sha = os.environ.get("TEXTUREFLOW_GIT_SHA", "")  # the image's commit (deploy.py sets it)
        self.spec: dict | None = None

    def boot(self) -> None:
        import yaml

        from tflab import contract, drafts, pipeline

        link_weights(self.weights_root, self.comfy_root)
        self.spec = contract.load_spec()  # tflab/spec.yaml: what render() accepts (deploy.py::spec serves it)
        api = yaml.safe_load((REFERENCE / "api.yaml").read_text())  # the frozen graph's mapping
        remap = api["parameters"]["preprocessor1"]["comfyui"]["remap"][0]["map"]
        assert remap == pipeline.CONTROLNETS, f"CONTROLNETS drifted from api.yaml: {remap}"
        choices = self.spec["parameters"]["preprocessor1"]["choices"]
        assert set(choices) == set(pipeline.CONTROLNETS), f"spec.yaml preprocessor1 != CONTROLNETS: {choices}"
        if self.sweep_drafts:
            drafts.sweep(self.draft_dir)
        if self.comfy:
            pipeline.boot_comfy(*self.flags, root=self.comfy_root)
        else:
            pipeline.COMFY = self.comfy_root

    def warmup(self) -> dict:
        """One small render (WARMUP_ARGS): loads the models it uses and JIT-warms the kernels."""
        import sys

        res = self.render(WARMUP_ARGS, warmup_files(), keep_draft=False)
        if not self.comfy and (loaded := sorted(m for m in sys.modules if m.split(".")[0] in ("comfy", "nodes"))):
            print(f"[service] WARNING: ComfyUI modules imported without comfy=True: {loaded[:8]}", flush=True)
        return res

    def interrupt(self) -> None:
        """Ask the running render to stop (safe from another thread): `render` raises `pipeline.Interrupted` at
        the next sampler step, RIFE / ESRGAN batch or step boundary (the ComfyUI path: ComfyUI's
        `InterruptProcessingException`, within a step). The next render clears the flag."""
        from tflab import pipeline

        pipeline.interrupt()

    def render(self, args: dict, files: dict | None = None, *, progress=None, exp: dict | None = None,
               keep_draft: bool = True) -> dict:
        """Render one TextureFlow video; returns the response dict (module docstring). Bad args raise
        `ValueError` before any GPU work; a broken CUDA context raises `GpuPoisoned`; CUDA OOM is re-raised
        as is (the process stays usable). `progress(stage, step, total)`: see `pipeline.texture_flow`.
        `exp`: lab-only experiment knobs (`tflab/exp.py`), passed through to the pipeline; production never sets it.
        `keep_draft` False: save no draft bundle even with a `draft_dir` (the warm-up render)."""
        import torch

        from tflab import contract, drafts, pipeline

        files = files or {}
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        bundle = None
        if self.sweep_drafts:  # a directory listing: milliseconds
            drafts.sweep(self.draft_dir)
        if args.get("finish_from"):  # finish stage only, from a saved draft (tflab/drafts.py)
            bundle = drafts.load(self.draft_dir, args["finish_from"])
            args, files = drafts.finish_args(bundle, args)
        values = contract.resolve_args(dict(args), self.spec, files)  # ValueError before any work
        if bundle is not None:
            drafts.check_first_pass(bundle, values)
        rid = f"{self.rid_prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        in_dir, out_dir = Path(self.comfy_root) / "input" / rid, Path(self.comfy_root) / "output" / rid
        try:
            media = bundle.media if bundle else contract.stage_media(values, files, in_dir)
            t_prep = time.time()
            kw = {k: v for k, v in values.items() if k != "finish_from"}
            try:
                res = pipeline.texture_flow(**{**kw, **media}, out_prefix=rid, progress=progress, exp=exp,
                                            resume=bundle.resume() if bundle else None,
                                            keep_latent=bool(self.draft_dir) and keep_draft and bundle is None)
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError as e:
                if "CUDA" in str(e):
                    raise GpuPoisoned(str(e)) from e
                raise
            t_render = time.time()
            outputs = {name: {"filename": p.name, "bytes": p.read_bytes(),
                              "mime": "video/quicktime" if p.suffix == ".mov" else "video/mp4"}
                       for name, p in res["outputs"].items()}
            info = {**res["info"], "app": self.app, "gpu": torch.cuda.get_device_name(),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "draft": None}
            if bundle is not None:  # finishing again works from the same draft, so point at it
                info.update(draft=bundle.info(), finished_from=bundle.meta["request_id"],
                            finish_warnings=drafts.warnings(bundle, self.spec["version"], self.git_sha))
            elif res.get("latent") is not None:
                info["draft"] = drafts.save(
                    self.draft_dir, rid, latent=res["latent"], params=values, media=media,
                    previews={k: res["outputs"][k] for k in drafts.PREVIEWS},
                    first_pass_size=contract.first_pass_size(**values), spec_version=self.spec["version"],
                    git_sha=self.git_sha, app=self.app, stage=res["info"]["stage"])
                info["draft"]["save_s"] = round(time.time() - t_render, 2)
            return {"request_id": rid, "outputs": outputs, "params": values, "info": info,
                    "timings": {"prep_s": round(t_prep - t0, 2), "queue_s": 0.0,
                                "render_s": round(t_render - t_prep, 2), "total_s": round(time.time() - t0, 2)}}
        finally:
            shutil.rmtree(in_dir, ignore_errors=True)
            shutil.rmtree(out_dir, ignore_errors=True)

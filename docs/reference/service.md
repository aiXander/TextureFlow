# The render core (`tflab/service.py`)

One class, `Renderer`, holds the whole render contract. Every backend wraps it: production
(`deploy.py::TextureFlow`), the lab (`lab.py::Lab`), and the desktop job server's worker
([local-gpu.md](local-gpu.md), `tflab/worker.py`). Its job is to keep the response WZRD reads from drifting
between backends. The response shape itself is documented once, in [deploy.md](deploy.md) ("What the app is").

## Who owns what

| `Renderer` (backend-neutral) | Wrappers (backend-specific) |
|---|---|
| `boot()`: `link_weights(weights_root, comfy_root)`, load the arg contract `tflab/spec.yaml` (`contract.load_spec()`, into `self.spec`), read `reference/api.yaml` (found next to the `tflab` package, so `/root/reference` on Modal and the repo's `reference/` locally) only to assert `pipeline.CONTROLNETS` matches its remap, assert spec.yaml's `preprocessor1` choices are exactly `CONTROLNETS`' keys; with `comfy=True` (the lab) also `pipeline.boot_comfy(*flags, root=comfy_root)`, else just `pipeline.COMFY = comfy_root` (production: ComfyUI never loaded, the diffusion is `tflab/native`) | getting a writable ComfyUI tree in place (the lab copies `vendor/ComfyUI` at start; production bakes it into the image) |
| draft bundles (`draft_dir`, `tflab/drafts.py`): after a native render, save `<draft_dir>/<request_id>/`; with `args.finish_from`, load it, merge + check the finish's args (`drafts.finish_args`, `check_first_pass`), resolve, and run `texture_flow(resume=...)` on the bundle's media; `info.draft` / `finished_from` / `finish_warnings` | where `draft_dir` lives and making other containers' writes visible (production: `/outputs/drafts` on the outputs volume, `reload()` before a finish, the hourly `sweep_outputs`; lab: container-local `/tmp/tflab-drafts`; a local GPU box: any plain directory + `Renderer(sweep_drafts=True)`, which sweeps expired bundles at boot and before each render since there is no cron) |
| `warmup()`: the 320² `WARMUP_ARGS` render on generated inputs | when to warm up (production does it inside the snapshot) |
| `render(args, files, *, progress=None)`: resolve + validate (`ValueError` before GPU work), request id `<rid_prefix>-<stamp>-<hex>`, stage media, `pipeline.texture_flow`, read the four mp4s as bytes, `info` + `{prep_s, queue_s, render_s, total_s}`, delete the per-request input/output dirs | `cold_start` / `boot_s` / `restore_s`, persisting outputs (production: the `textureflow-outputs` volume, its write time is added to `total_s` as before), `random.seed()` after a snapshot restore |
| `info.app` (the backend's name), `info.gpu` (device name), `info.peak_vram_gb` (max allocated), plus the pipeline's `stage_s`, sizes, `denoiser` (`native` / `comfy`), `attention` (the UNet attention function, `attention_xformers`) and `models` (what the model manager loaded / evicted, resident GB; [native.md](native.md#the-model-manager-tflabmanagerpy)) | extras such as the lab's `info.comfy_flags` |
| raises `GpuPoisoned` (cause = the original error) for a non-OOM `RuntimeError` mentioning CUDA | the reaction: production calls `modal.experimental.stop_fetching_inputs()` and re-raises the original `RuntimeError`, so WZRD sees the same exception type as before |
| `interrupt()` (thread-safe) → `pipeline.interrupt()`: `render` raises `pipeline.Interrupted` at the next sampler step, RIFE / ESRGAN batch or step boundary (ComfyUI path: ComfyUI's `InterruptProcessingException`); the next render clears it. `warmup()` prints a warning if any ComfyUI module got imported with `comfy=False` | the job server's cancel path |

Constructor defaults are the Modal containers' values (`/root/ComfyUI`, `/weights`, `comfy=False`, `COMFY_FLAGS` = `--highvram --disable-api-nodes` when `comfy=True`,
app `textureflow`, rid prefix `tf`), so production passes only what it already had.

## `progress`

`pipeline.texture_flow(progress=...)` (and `Renderer.render`) accept an optional callable
`progress(stage, step, total)`. It is called in two ways:

- `(step_name, None, None)` as each step of `info.stage_s` finishes (`styles`, `control_input`, …, `encode`);
- `(class_type, i, n)` on ComfyUI progress-bar ticks of the running diffusion node, e.g. `("KSampler", 3, 6)`;
  and `(stage, i, n)` from the leaf steps that tick themselves: `("rife", i, n)` per interpolated frame batch,
  `("esrgan", i, n)` per frame batch on the fp16 path. Since ComfyUI-exit phase 1 (`tflab/leaf.py`) the
  preprocessor and the encode no longer tick (they used to as `AIO_Preprocessor` / `VHS_VideoCombine`).

Native path (the default): sampler ticks come from `native.sampling.sample`'s per-step callback as `("KSampler", i, n)`, every step. ComfyUI path: unset (`None`) changes nothing: no hook is installed (`pipeline.progress_ticks`). When set, the global
`comfy.utils` progress hook is swapped in for the render and the previous one (always `None`
in-process: only ComfyUI's server installs one) is restored afterwards. Ticks are throttled by
ComfyUI (≥ 100 ms or 0.5 % apart, first and last always sent). Checked with a probe render (smoke case,
2026-10-21): all 13 `stage_s` steps reported in order, ticks for KSampler 1–4/4, AIO_Preprocessor /25 and
VHS_VideoCombine /75, hook back to `None` afterwards; `interrupt()` from the callback at KSampler step 2
raised `InterruptProcessingException`, and the next render on the same `Renderer` completed normally.

## Adding a backend

Build a writable ComfyUI tree from `vendor/ComfyUI`, then `Renderer(comfy_root, weights_root, app=...)`,
`boot()`, optionally `warmup()`, then `render()` per request. Never re-implement any step of
`render` in the wrapper. Put the backend's own timings and persistence around the call. Handle
`GpuPoisoned` by dropping the process. With `comfy=True`, `boot_comfy` runs once per process (it imports ComfyUI's `main`).

## Verifying a change here

It is production's code path, so: `lab.py::parity --suite full` (pixel parity vs the frozen reference),
`lab.py::ab`, and `deploy.py::vs_deployed`. That entrypoint renders a case through this checkout's
`TextureFlow` as an ephemeral app (no snapshot) and through the deployed app on the same GPU type. It
asserts the response shape `::check` asserts plus identical top-level / outputs / timings / params keys,
and requires a pixel-identical first pass. Built and verified 2026-10-21 on `exp/render-core`.

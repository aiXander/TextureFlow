# The ComfyUI-graph app (`comfyui_app/`, Modal app `wzrd-textureflow`)

The original TextureFlow ComfyUI graph (SD1.5 + AnimateDiff-LCM + IP-Adapter + ControlNet, optional
latent/ESRGAN upscale, RIFE ×3) as a ComfyUI **server** on our own Modal account — no Eden code, keys or
S3. It was WZRD's production endpoint from 2026-10-09 to 2026-10-21; since then WZRD renders with this
repo's `deploy.py` (app `textureflow`, [deploy.md](deploy.md)) and this app stays **deployed and idle as the
fallback** (WZRD: `TEXTUREFLOW_APP=wzrd-textureflow`). Moved here from WZRD's `deploy/textureflow/` on
2026-10-21 (history before that: the WZRD repo's git log for that path), so it can be redeployed from this
repo. CI never deploys it (`comfyui_app/` is not in the workflow's paths). **Deploying, modifying or calling
it is Xander's call** (`CLAUDE.md` blast radius).

It is the same stack as the lab's frozen reference tree (`reference/` + `/root/ComfyUI-ref`), served the
old way: graph JSON in, ComfyUI executes, mp4s back.

## Where things live

| Path | Role |
|---|---|
| `comfyui_app/app.py` | The whole Modal app: image build, `download_models`, class `TextureFlow` (GPU memory snapshot + warm-up), `set_warm` / `cool_down` (show-day warmth), `ui` web server, `freeze`, and the `smoke` / `matrix` / `lock` / `warm` local entrypoints. Validation + injection are plain functions (`resolve_args`, `inject`) — `tflab/contract.py` is their port. |
| `comfyui_app/workflow/` | `api.yaml` (param surface, defaults, node map — the single source of truth for defaults), `workflow_api.json` (what ComfyUI executes), `workflow.json` (UI twin for editing), vendored from `edenartlab/workflows@fcbd170` plus the two [local graph edits](#local-graph-edits-vs-eden-fcbd170) — every edit lands in **both** JSONs. `snapshot.json` = ComfyUI core hash + the 13 node packs at pinned hashes. Byte-identical to `reference/` on 2026-10-21, kept as a **separate frozen copy** so lab or `deploy.py` changes never reach this app. |
| `comfyui_app/constraints.txt`, `requirements.lock` | Frozen copies of this app's exact Python stack (identical to the repo-root files on 2026-10-21). `requirements.lock` is **the install source** for every dep after torch (`LOCKED = True`), the `uv pip freeze` of the first working image; re-verified after the move (freeze of the image built from here == the lock, 242 pins). |
| `models.json` (repo root) | Every weight on the `textureflow-models` volume: ComfyUI-relative path, public URL (`generate` = made by the fetcher, `null` = no public source: on the volume since the one-time seed from Eden on 2026-10-09), sha256, bytes. Shared with the lab; `download_models` reads it. |
| `test_inputs/` (repo root) | Smoke/matrix inputs, `person.jpg` (public-domain Wikimedia "Pyei Sandy.jpg", the pose case), `reference/` = Eden's 2026-03-17 renders (`*_00001` = the smoke args, seed 42). |
| `comfyui_app/test_results/` | Gitignored. Every smoke/matrix output + `result.json` + `matrix-<stamp>.json` (the 2026-10-09 → 10-21 runs came along from WZRD). **Never run the full `::matrix` without Xander's explicit permission (57 GPU renders, real money)**; use `::smoke` or a narrow `--only` subset. |

```bash
uv run modal run    --env wzrd comfyui_app/app.py::download_models   # fill missing weights (public URLs, sha256-checked) — the only writer of textureflow-models
uv run modal deploy --env wzrd comfyui_app/app.py                    # build + deploy wzrd-textureflow (ask Xander)
uv run modal run    --env wzrd comfyui_app/app.py::smoke             # one render -> comfyui_app/test_results/smoke/ (--deployed, --gpu, --out)
uv run modal run    --env wzrd comfyui_app/app.py::matrix --only pre_,map_   # arg matrix subset (full = ask)
uv run modal run    --env wzrd comfyui_app/app.py::warm --minutes 120 # keep one GPU up (0 = cool down now)
uv run modal run    --env wzrd comfyui_app/app.py::lock              # refresh requirements.lock (set LOCKED = False first)
```

## Modal objects (workspace `aixander`, environment `wzrd`)

App `wzrd-textureflow`; class `TextureFlow` (RTX PRO 6000, one render per container, `max_containers=3`,
scale-to-zero after 300 s, 1 h timeout, GPU memory snapshot); `set_warm` + `cool_down` (CPU) and Dict
`textureflow-warm` (the warm deadline; `deploy.py` uses `textureflow-app-warm`); volumes
`textureflow-models` (weights, mounted `/weights`; this app owns it, everything else mounts it read-only)
and `textureflow-outputs` (every render's files under `<request_id>/`, shared with `deploy.py`); `ui` =
ComfyUI's browser UI on the same image, behind Modal proxy auth — a browser must send
`Modal-Key`/`Modal-Secret` headers (a proxy-auth token from the dashboard), so small graph edits are
simpler by hand in both JSONs. No secrets.

**Leftovers outside `aixander/wzrd` — hands off without Xander's OK.** Nothing calls them. In
`edenartlab/main`: `comfyui-wzrd-STAGE` (Eden's old TextureFlow endpoint) and a stale `wzrd-mcp` app, kept
on purpose (2026-10-09); never touch Eden's `comfy-downloads` volume. In `aixander/main`: the dead
`comfy-textureflow` app's `comfy-models-cache` volume; `stitchly-comfyui` is unrelated.

## The `render` contract

`TextureFlow.render(args: dict, files: dict[str, bytes] | None) -> dict` — the contract `deploy.py` kept.

- `args`: any subset of `api.yaml`'s parameters, plus `output_codec` (`"h264"` default | `"hevc10"`; not
  in api.yaml, which stays Eden-verbatim — `EXTRA_PARAMS`/`OUTPUT_CODECS`). It sets VHS
  `format`/`pix_fmt`/`crf` on the two diffusion outputs, 249 and 226. Media params (`images`,
  `control_input`, `diffusion_mask`) are an `http(s)` URL **or** a key into `files`. Omitted args get the
  **api.yaml default**, never the graph literal. `seed` omitted / `-1` / `"random"` → random, reported
  back in `params.seed`.
- `preprocessor1` choices: `Scribble_XDoG_Preprocessor`, `CannyEdgePreprocessor`,
  `DepthAnythingV2Preprocessor`, `AnyLineArtPreprocessor_aux`, **`OpenposePreprocessor`**, `none`.
  `DensePosePreprocessor` (Eden's "human pose") was replaced on 2026-10-09 and is rejected.
- Validation runs first and rejects with one `ValueError` listing every problem: unknown keys, missing
  `images`, type, range, integer step (`width`/`height` 320–1280 step 32, `upscale_resolution` 1024–1536
  step 64), enum membership, 1–6 images, media ref neither URL nor `files` key. Undecodable media is
  rejected during input prep — still before ComfyUI runs. Float `step`s are not enforced.
- Returns `{request_id, outputs: {output_video, first_pass_video, control_signal_preview,
  mapping_motion_preview} → {filename, bytes, mime}, params, timings: {prep_s, queue_s, render_s, total_s,
  cold_start, boot_s, restore_s}}`. `boot_s` is the snapshot-time boot + warm-up; `restore_s` is this
  container's post-restore hook. A missing intermediate is omitted, not an error. ComfyUI errors surface
  verbatim (`execution_error in node N (Type): …`, or the `/prompt` 400 body).

## Load-bearing decisions and traps

- **Keep all three base checkpoints** in the volume (Xander, 2026-10-09).
- **Reproduce, don't modernize.** ComfyUI `a7a6335b` + node packs at `workflow/snapshot.json`'s hashes,
  `git clone` + `checkout` (comfy-cli can't pin core hashes). Torch stack pinned in `constraints.txt`
  (torch 2.10.0+cu130 / xformers 0.0.35 / sageattention 1.0.6). Everything else installs from
  `requirements.lock` *before* the clones, which install no requirements of their own. **Refreshing the
  lock** (after bumping a node pack): `LOCKED = False` restores the original resolution — node requirements
  with `uv pip --exclude-newer 2026-03-17T23:59:59Z`, then Eden's late pins (`transformers==4.49.0`,
  `diffusers==0.31.0`, …) last, a failing requirements file logged not fatal (expected: controlnet_aux's
  nested dinov2 dev file) — then deploy, `::lock`, set it back.
- **The image's heavy layers are step-for-step `lab.py`'s and `deploy.py`'s** (Modal reuses the cached
  layers). The image strings are frozen — the file carries `# ruff: noqa: E501` rather than reformatting them.
- **Fast boot = GPU memory snapshot** (`GPU_SNAPSHOT`; `enable_memory_snapshot` +
  `experimental_options={"enable_gpu_snapshot": True}`). `@modal.enter(snap=True)` starts ComfyUI with
  `--highvram` and runs one tiny render (`WARMUP_ARGS`: 2 s, 320², 4 steps, Scribble ControlNet on
  generated inputs), so the models are in VRAM when the snapshot is taken; the ComfyUI child process and
  its socket survive restore. Traps: **(a)** the `snap=False` hook must `random.seed()` — otherwise every
  restored container draws the same "random" seeds; **(b)** any redeploy discards the snapshot and the
  first 1–2 cold starts after it *create* one (≈ 100–185 s instead of ≈ 40 s) — prime it before a show;
  **(c)** snapshots are per GPU type and deployed apps only (`modal run` / `with_options(gpu=…)` boot the
  slow way); **(d)** don't delete volume files a snapshot used.
- **Show-day warmth** (`set_warm(minutes)` → `min_containers=1`; 0 = back to zero now): the deadline lives
  in Dict `textureflow-warm` and a spawned `cool_down` sleeps on Modal until it passes, so a closed laptop
  can't leave a GPU on (≈ $3/h idle on the RTX PRO 6000). Capped at 12 h; a redeploy also resets it.
- **Blackwell needs `BLACKWELL_PATCHES`** (applied in `install_nodes` right after the clones; the build
  fails loudly if a pack bump stops it applying): DepthAnythingV2's DINOv2 calls xformers attention in
  fp32, which xformers 0.0.35 lacks for sm_100/sm_120, so that call falls back to plain attention there.
  Another card for a gig: `TextureFlow.with_options(gpu="H100")` from a client, or change `GPU` + redeploy.
- **`libcairo2-dev pkg-config build-essential` are required**: `pycairo` (via controlnet_aux → svglib)
  has no Linux wheel; without them controlnet_aux's whole requirements file fails and mediapipe & co.
  silently go missing.
- **Weights are symlinked at container start** (`link_weights()` mirrors `/weights` into
  `/root/ComfyUI`). Adding a weight = put it in the volume + `models.json`; no rebuild.
- **`HF_HUB_OFFLINE=1`**: the controlnet_aux annotators (DepthAnythingV2-Large, OpenPose body/hand/face
  from `lllyasviel/Annotators`, MTEED) come from the volume
  (`custom_nodes/comfyui_controlnet_aux/ckpts/<hf-repo>/<file>`); a missing one fails loudly. RIFE looks in
  `custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife/`.
- **Input normalisation** (`_normalize`): `LoadRandomImage` only accepts lowercase
  `.png/.jpg/.jpeg/.bmp/.webp` and silently skips the rest ("No valid images"), so extensions are
  lowercased and anything else that decodes (extensionless, `.gif`, `.avif`) becomes png.
  `Eden_AllMediaLoader` decodes `.mp4/.mov` as video, `.gif` as animation, else one image; other
  containers (`.webm`, …) are transcoded to mp4.
- **Per-request isolation**: inputs go to `ComfyUI/input/<request_id>/`; style images become
  `000000_<name>, 000001_<name>…` (order = list order); everything the request wrote is deleted afterwards.
  Consequence: ComfyUI's output cache only reuses the loaders — every node downstream of an input re-runs.
- **ComfyUI validates every combo input**, including models behind untaken switch branches: all six
  ControlNets must exist even if only Scribble is used. The chosen preprocessor always runs (node 129 feeds
  output 131) even with `use_controlnet1=false`.
- **Boot ceiling 120 s** (`BOOT_TIMEOUT_S`); a failed boot or a crashed server calls
  `modal.experimental.stop_fetching_inputs()`. Cancellation POSTs `/interrupt`.
- **Determinism**: `first_pass_video` is deterministic per seed and GPU type; the final video differs run
  to run by RIFE noise (SSIM ≈ 0.97). Across GPU types / Eden's March image frames drift in fine detail
  (SSIM ~0.7) while palette, composition and motion match (Eden's reference renders were made on an A10G);
  Xander judged ours visually indistinguishable (2026-10-09).
- **Outputs**: 249 final (24 fps after RIFE ×3) and 226 first pass (8 fps) are h264 yuv420p crf 19 by
  default; `output_codec="hevc10"` restores the graph's HEVC 10-bit (`hvc1` — QuickTime/Safari only).
  131 and 69 are always h264.
- **ESRGAN runs whenever `upscale_esrgan` is true, even with `use_upscale=false`** (api.yaml's
  `visible_if` is a UI hint only): 384² → 1920². Fast tests need both off. `Eden_PROD_DEBUG` debug files
  are deleted and never returned.

## Local graph edits (vs Eden `fcbd170`)

Both fixed 2026-10-09; the evidence is the `matrix` cases named below.

**1. `denoise < 1` img2imgs from the shape input.** Node 409 `LatentCompositeMasked` takes the VAE-encoded
shape input (123) as *destination* and pastes a *source* latent wherever the diffusion mask (410 → 407 →
grow 398 → blur 399) is white; 206 `SetLatentNoiseMask` lets the KSampler (205, `denoise` = node 26) touch
only those regions. Eden wired 409's source to the empty latent (120), so `denoise < 1` came out grey.
**409's source is now switch 126** (`denoise` full → empty latent 120, else → encoded shape input 123).
**Trap:** 126 is driven by 163 `Eden_Compare` against the literal in node 122; Eden had `"a == b"` vs
`1.0000000000000002`, False for an injected `1.0`, which would have switched every default render to
img2img. Now 163 = **`"a >= b"`** and 122 = **`0.999`** — keep the test tolerant. Evidence: `smoke`
unchanged (SSIM 0.973 vs pre-fix); `denoise_0.7` returns the ring nearly untouched (mean brightness 47 vs
117 pre-fix). **Behaviour:** a deliberate cliff between 0.99 (img2img) and 1.0 (fresh render). Below 1,
ComfyUI runs `int(n_steps / denoise)` steps and keeps the last `n_steps`, so at `n_steps = 4` every value
in 0.81–0.99 renders identically. The shape input is `control_input` fit to size **whether or not
`use_controlnet1` is on**, else a black video: `denoise < 1` without a `control_input` renders near-black.
On a flat graphic 0.7 is close to identity; on a photo 0.7–0.95 restyles progressively.

**2. "Human pose" = `OpenposePreprocessor`.** `api.yaml` remaps the pose choice to
`control_v11p_sd15_openpose.pth`. Eden fed it `DensePosePreprocessor` (a body-part map the OpenPose
ControlNet never saw, and a flat purple frame without a person). Node 129 now runs controlnet_aux's
`OpenposePreprocessor` via `AIO_Preprocessor` (body + hands + face) → a skeleton on black. The old DensePose
torchscript is out of `models.json` but still sits in the volume, unused. DWPose was skipped (its detector is
`.onnx`, no GPU onnxruntime in the image). Evidence: `pose_person`, `pre_OpenposePreprocessor`.

## Performance

Smoke args (3 style images, 2.5 s, 384², 4 steps, upscale off), client wall, L40S, 2026-10-09: cold
start 58–64 s without the snapshot → **37–49 s restored** with it; warm 25–26 s. First cold start after a
deploy (snapshot creation) ≈ 100–185 s. Warm ComfyUI time on L40S: 2 s / 320² / 4 steps 12–26 s; 24 s at
320² 102 s; upscale + ESRGAN from 320² 90 s; all api.yaml defaults (640², 6 s, 8 steps, latent 1280 +
ESRGAN → 1920²) 290–351 s. On RTX PRO 6000 (since 2026-10-21): snapshot restore 0.66 s, cold smoke call 39 s
end to end, render 21.8 s; output matched the lab's RTX PRO 6000 render exactly (first pass SSIM 1.000).
GPU comparison: [benchmarks.md](benchmarks.md).

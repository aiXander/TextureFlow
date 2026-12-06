# TextureFlow

<p align="center"><img src="docs/media/hero.webp" width="800" alt="Four seamlessly looping TextureFlow renders: agate contours, liquid light, glowing mycena, painterly flowlines"></p>

**Seamlessly looping video textures from a handful of style images.** TextureFlow is a Stable Diffusion 1.5 video
generator built for VJ loops and projection mapping: give it 1–6 style images and, optionally, a shape or motion
clip to follow, and it renders an abstract, morphing loop that ends exactly where it begins, ready to play on repeat
or wrap around a physical surface.

<p align="center"><a href="https://www.youtube.com/watch?v=NSQLVNAe5Hc"><img src="https://i.ytimg.com/vi/NSQLVNAe5Hc/hqdefault.jpg" width="480" alt="Video: TextureFlow, create insane VJ loops with full control over shape and texture"></a><br>
<sub>▶ <b><a href="https://www.youtube.com/watch?v=NSQLVNAe5Hc">Watch the video walkthrough</a></b>: what TextureFlow does, with full control over shape and texture (Arxiv Insights).</sub></p>

It started as a large ComfyUI graph. This repo is that graph rewritten as **one plain-Python function** over
vendored, editable copies of every line of node code it runs, with a harness that renders any change next to the
frozen original on the same GPU. The diffusion core now runs in plain PyTorch with no ComfyUI at all, and
production renders **2.5× faster** than the original graph while keeping its look: the old, weird SD1.5 aesthetic is
the point, not a bug to fix.

It powers the texture generator of **WZRD**, a live projection-mapping VJ tool.

## What it does

```
style images ──► IP-Adapter, one region per style ─┐
                 (animated masks move the borders)  │
shape / motion ─► ControlNet (Canny, Depth, LineArt,├─► AnimateDiff-LCM ──► VAE ──► latent upscale ──► RIFE ×4 ──► loop.mp4
clip (optional)   Scribble, OpenPose) or img2img   │    looped context        + ESRGAN         32 fps    up to 1920 px
                                                    │    windows
prompt (optional) ─────────────────────────────────┘
```

- **Styles, not pictures.** Style images steer texture and colour through IP-Adapter; they never appear verbatim.
  With several styles, each one owns a region of the frame, and the region borders drift over time.
- **Shape when you want it.** A control image, GIF or video adds structure through ControlNet (or img2img via
  `denoise`). Without one, it free-runs and almost always looks good.

<p align="center"><img src="docs/media/shape_control.webp" width="800" alt="The words 'Shape Control' grown out of driftwood, sea foam and pine branches, looping"><br>
<sub><b>Shape control:</b> a text image as the control input, two style images filling it with driftwood, surf and pine.</sub></p>

<p align="center"><img src="docs/media/mapping_modes.webp" width="800" alt="Eight animated style masks (top) and the renders they produce (bottom): a portrait and sunflowers trading places in circles, segments, rectangles and stripes"><br>
<sub><b>Style mapping:</b> the same two styles under eight of the <code>mapping_mode</code> patterns. Top: the animated mask; bottom: the render it steers.</sub></p>

- **Perfect loops.** AnimateDiff's context windows wrap around the end of the clip, so the last frame flows into the
  first.
- **Show-ready output.** First pass at low resolution, a latent upscale pass, ESRGAN, RIFE interpolation to 32 fps,
  auto levels for deep projector blacks.
- **Draft → finish.** Render a cheap draft, pick the one you like, then finish only that one at full resolution.

Every argument, with its default, range and a plain-language note on what it does visually, lives in
[`tflab/spec.yaml`](tflab/spec.yaml). Clients build their UI and tool schemas from it.

## How it's built

| Piece | What it is |
|---|---|
| [`tflab/pipeline.py`](tflab/pipeline.py) | The pipeline: `texture_flow(**args)`, 15 numbered steps, per-step timings |
| [`tflab/native/`](tflab/native/) | The diffusion steps in plain PyTorch, bit-identical to the ComfyUI nodes they replace. The default path |
| [`tflab/service.py`](tflab/service.py) | The render core every backend wraps (Modal, the local job server) |
| [`vendor/ComfyUI/`](vendor/ComfyUI/) | ComfyUI core + 8 node packs at pinned commits, pruned to the files a render touches (480k → 215k lines); patches listed in [`vendor/VENDOR.md`](vendor/VENDOR.md) |
| [`reference/`](reference/) | The original ComfyUI graph, frozen: the fixed point every change is measured against |
| [`lab.py`](lab.py) | Modal app for experiments: render, A/B against baselines, pixel-parity against the frozen graph, GPU benchmarks |
| [`deploy.py`](deploy.py) | The production endpoint (Modal, RTX PRO 6000, GPU memory snapshots for fast cold starts) |
| [`tflab/local.py`](tflab/local.py), [`tflab/server.py`](tflab/server.py) | Rendering on your own GPU: a CLI, and a small HTTP job server for other machines |
| [`tools/`](tools/) | Contact sheets of renders, procedural looping drive clips, a review UI for rating batches, release script |

**The rule that keeps it honest:** a refactor or speed-up must keep the first-pass video *pixel-identical* to the
frozen original graph (`lab.py::parity`). A change meant to alter the look is an experiment: it gets rendered side by
side, rated, and kept or dropped on the evidence. The write-ups are in [`docs/research/`](docs/research/) and the
measurements in [`docs/reference/benchmarks.md`](docs/reference/benchmarks.md).

## Running it

TextureFlow runs on **your own NVIDIA GPU, no cloud account needed**. [Modal](https://modal.com) is optional: it's how
the hosted endpoint and the lab's A/B and parity tooling render remotely.

### Locally (Linux + NVIDIA GPU)

Tested on Ubuntu 24.04 with an RTX 3090 (24 GB). Weights need ~23 GB of disk.

```bash
sudo apt install git git-lfs ffmpeg libgl1 libglib2.0-0 libmagic1 libegl1 build-essential pkg-config libcairo2-dev
git clone https://github.com/aiXander/TextureFlow && cd TextureFlow
uv sync
uv run tools/local_setup.py              # builds the CUDA venv → ~/.local/share/textureflow/venv
uv run python -m tflab.weights fetch     # downloads every weight from its public source, sha256-checked

PY=~/.local/share/textureflow/venv/bin/python
$PY -m tflab.local run --case smoke                   # one test render → results/local/smoke/
$PY tools/local_batch.py examples results/mine        # your own loops: one JSON config per render
```

A config is the render's args plus the local files they name; start from
[`examples/first_loop.json`](examples/first_loop.json) and swap in your own style images. Every arg, with its range and
what it does visually, is in [`tflab/spec.yaml`](tflab/spec.yaml). `--dry-run` validates configs without a GPU.
To render from other machines, the same code runs as a small HTTP job server (`deploy/local/install.sh`, details in
[`docs/reference/local-gpu.md`](docs/reference/local-gpu.md)).

### On Modal (optional, remote GPUs)

```bash
uv run modal run lab.py::run --case smoke            # one render on a cloud GPU → results/run/smoke/
uv run modal run lab.py::parity --only q1            # lab vs the frozen original graph, frame by frame
```

The commands in this repo's docs pass `--env wzrd`, the Modal environment it runs in; use your own. The weights volume
is filled once by `comfyui_app/app.py::download_models`. `deploy.py` is the hosted endpoint.

Optional download keys (`CIVITAI_TOKEN`, `HF_TOKEN`) go in a gitignored `.env`: copy [`.env.example`](.env.example).
`uv run tools/look.py <video>` turns any render into one contact sheet + stats.

This is a personal lab, shared as-is: expect sharp edges, opinionated defaults, and docs written mostly for the
coding agents that work on it (start at [`CLAUDE.md`](CLAUDE.md) if you're one).

## Credits

Built on [ComfyUI](https://github.com/Comfy-Org/ComfyUI),
[AnimateDiff-Evolved](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) and
[Advanced-ControlNet](https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet) (Kosinkadink),
[IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus) and [essentials](https://github.com/cubiq/ComfyUI_essentials) (cubiq),
[controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) and
[Frame-Interpolation](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) (Fannovel16),
[VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite), and
[eden_comfy_pipelines](https://github.com/edenartlab/eden_comfy_pipelines), where the original TextureFlow graph
comes from ([Eden](https://eden.art)).

## License

[GPL-3.0](LICENSE), as required by the GPL-3.0 code it vendors and ports (ComfyUI and several node packs). Each pack
under `vendor/` keeps its own licence file. Model weights come with their own licences; see their sources in
[`models.json`](models.json).

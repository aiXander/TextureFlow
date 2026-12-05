"""B8 of experiment batch 1: FlashVSR+ one-step video super-resolution on the controls' first passes, isolated.

Own Modal app `textureflow-lab-flashvsr` and own image (Python 3.10, torch 2.7.1 cu128 — FlashVSR+ pins torch < 2.8,
which would bust the lab image's cached layers), weights from the lab volume `textureflow-lab-weights` (flashvsr/,
filled by `lab.py::weights`). No optimized attention backend is installed (Block-Sparse-Attention needs an nvcc
build and targets A100/H100; the Triton one needs flash-attn), so it runs PyTorch SDPA (`--hardware-profile
generic`) — the "does it run on Blackwell" answer here is about SDPA, not the sparse kernels.

Per case: the control's `first_pass_video` (8 fps), wrap-padded with its last/first PAD frames so the clip edges
see their loop neighbours, 4× by FlashVSR+ turbo (both sides divisible by 128: 640×480 → 2560×1920), padding cropped
off, downscaled to 1920 on the long side → results/batch/<stamp>/B8/<case>/flashvsr/ (same layout as lab.py::batch,
so tools/batch_review.py shows it next to the control):

    uv run modal run --env wzrd experiments/flashvsr.py --stamp <batch stamp> [--gpu H100]
"""

import json
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/OpenImagingLab/FlashVSR_Plus"
COMMIT = "b548a2c"  # 2026-10-16
LAB_WEIGHTS = "/lab-weights"
PAD = 8  # wrap-pad frames on each side (the loop seam check)

app = modal.App("textureflow-lab-flashvsr")
lab_weights_vol = modal.Volume.from_name("textureflow-lab-weights")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(f"git clone -q {REPO} /root/flashvsr && git -C /root/flashvsr checkout -q {COMMIT}",
                  "cd /root/flashvsr && pip install -q -r requirements.txt && pip install -q -e . --no-deps")
)


def _ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@app.function(image=image, gpu="RTX-PRO-6000", volumes={LAB_WEIGHTS: lab_weights_vol}, timeout=1800)
def upscale(video: bytes, temporal_compression: int = 2, long_side: int = 0) -> dict:
    """Upscale one first pass (mp4 bytes) → {"video": 1920-px mp4 bytes, "seconds", "gpu", "log"}. long_side 0 = 4×;
    otherwise FlashVSR+ renders straight to that long side (both sides rounded to /128; the CLI centre-crops)."""
    import torch

    repo = Path("/root/flashvsr")
    for rel in ("turbo/dit.safetensors", "turbo/lq_proj_in.safetensors", "TCDecoder.ckpt"):
        dst = repo / "ckpts" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(Path(LAB_WEIGHTS) / "flashvsr" / rel)
    work = Path("/tmp/vsr")
    (work / "f").mkdir(parents=True, exist_ok=True)
    (work / "in.mp4").write_bytes(video)
    _ff("-i", str(work / "in.mp4"), str(work / "f" / "%04d.png"))
    frames = sorted((work / "f").glob("*.png"))
    n = len(frames)
    seq = frames[-PAD:] + frames + frames[:PAD]  # wrap-pad: the loop's neighbours on both sides
    (work / "list.txt").write_text("".join(f"file '{p}'\nduration 0.125\n" for p in seq))
    _ff("-f", "concat", "-safe", "0", "-i", str(work / "list.txt"), "-r", "8", "-c:v", "libx264", "-crf", "8",
        "-pix_fmt", "yuv420p", str(work / "wrapped.mp4"))
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(work / "in.mp4")], capture_output=True, text=True, check=True)
    w, h = (int(v) for v in probe.stdout.strip().split(","))
    k = long_side / max(w, h) if long_side else 4
    oh, ow = max(128, round(h * k / 128) * 128), max(128, round(w * k / 128) * 128)
    t0 = time.time()
    cmd = ["python", "-m", "inference.run_stream", "--input", str(work / "wrapped.mp4"), "--mode", "turbo",
           "--output", str(work / "up.mp4"), "--height", str(oh), "--width", str(ow),
           "--temporal-compression", str(temporal_compression), "--hardware-profile", "generic"]
    run = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    seconds = round(time.time() - t0, 1)
    log = (run.stdout + run.stderr)[-4000:]
    if run.returncode != 0:
        raise RuntimeError(f"FlashVSR+ failed ({seconds}s):\n{log}")
    scale = "1920:-2" if w >= h else "-2:1920"
    _ff("-i", str(work / "up.mp4"), "-vf", f"trim=start_frame={PAD}:end_frame={PAD + n},setpts=PTS-STARTPTS,"
        f"scale={scale}:flags=lanczos", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(work / "out.mp4"))
    return {"video": (work / "out.mp4").read_bytes(), "seconds": seconds, "gpu": torch.cuda.get_device_name(),
            "attention": "SDPA (--hardware-profile generic)", "out_size": [ow, oh], "log": log[-1500:], "n_frames": n}


@app.local_entrypoint()
def main(stamp: str, gpu: str = "", cases: str = "q1,q2", long_side: int = 0):
    batch = ROOT / "results" / "batch" / stamp
    fn = upscale.with_options(gpu=gpu) if gpu else upscale
    for case in cases.split(","):
        src = batch / "control" / case / "control"
        d = batch / "B8" / case / "flashvsr"
        d.mkdir(parents=True, exist_ok=True)
        try:
            t0 = time.time()
            res = fn.remote((src / "first_pass_video.mp4").read_bytes(), long_side=long_side)
        except Exception as e:  # noqa: BLE001
            (d / "error.json").write_text(json.dumps({"key": f"B8/{case}/flashvsr", "gpu": gpu or "RTX-PRO-6000",
                                                      "error": f"{type(e).__name__}: {e}"[-3000:]}, indent=2))
            print(f"FAIL B8/{case}: {e}"[:600])
            continue
        (d / "output_video.mp4").write_bytes(res.pop("video"))
        (d / "error.json").unlink(missing_ok=True)
        meta = {"key": f"B8/{case}/flashvsr", "group": "B8", "case": case, "variant": "flashvsr",
                "label": "FlashVSR+ turbo 4× → 1920 (8 fps, no RIFE)", "control": f"control/{case}/control",
                "exp": {}, "render_s": res["seconds"], "stage_s": {"flashvsr": res["seconds"]}, "metrics": {},
                "info": {k: v for k, v in res.items() if k != "log"}, "log_tail": res["log"],
                "wall_s": round(time.time() - t0, 1)}
        (d / "result.json").write_text(json.dumps(meta, indent=2))
        print(f"ok   B8/{case}  {res['seconds']}s on {res['gpu']}")

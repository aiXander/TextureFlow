"""Local GPU VRAM fit (docs/TODO/local-gpu.md, phase 0): peak VRAM per render on THIS card, all in one process
(models accumulate like they would in the job server's worker).

    $TFLAB_STATE/venv/bin/python tools/vram_fit.py                 # bench_hd_15s, stress_max, model switch
    $TFLAB_STATE/venv/bin/python tools/vram_fit.py --only switch   # one group

Per render: torch max allocated / max reserved, the NVML (nvidia-smi) device peak, stage seconds and what the
model manager loaded / evicted. → results/vram_fit/<stamp>/report.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tflab import cases, local  # noqa: E402

# The worker's lifetime in miniature: two base models × two ControlNets back to back, small and fast, so only
# what stays resident between renders differs.
SWITCH = [
    ("switch_juggernaut_scribble", {"base_model": "SD15/juggernaut_reborn.safetensors",
                                    "preprocessor1": "Scribble_XDoG_Preprocessor"}),
    ("switch_darksushi_depth", {"base_model": "SD15/darkSushiMixMix_225D.safetensors",
                                "preprocessor1": "DepthAnythingV2Preprocessor"}),
    ("switch_protogen_canny", {"base_model": "SD15/protogenV22Anime_protogenV22.safetensors",
                               "preprocessor1": "CannyEdgePreprocessor"}),
    ("switch_juggernaut_depth", {"base_model": "SD15/juggernaut_reborn.safetensors",
                                 "preprocessor1": "DepthAnythingV2Preprocessor"}),
]


def plan(only: str) -> list[tuple[str, dict, dict]]:
    table = cases.all_cases()
    sw_args, sw_files = table["bench_hd_15s"]
    sw_base = {**sw_args, "n_seconds": 4, "output_width": 1280, "output_height": 720, "density": 0.33,
               "upscale_resolution": 1024}
    groups = {
        "bench": [("bench_hd_15s", *table["bench_hd_15s"])],
        "stress": [("stress_max", *table["stress_max"])],
        "switch": [(n, {**sw_base, **o}, sw_files) for n, o in SWITCH],
    }
    keep = [g.strip() for g in only.split(",")] if only else list(groups)
    return [row for g in keep for row in groups[g]]


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated groups: bench, stress, switch")
    a = ap.parse_args()
    lock = local.gpu_lock()  # noqa: F841
    nv = local.VramPeak()
    t0 = time.time()
    r = local.renderer()
    r.warmup()
    rows = [{"case": "boot+warmup", "s": round(time.time() - t0, 1), "nvml_gb": round(nv.peak / 1e9, 2),
             "reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)}]
    out = ROOT / "results" / "vram_fit" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    for name, args, files in plan(a.only):
        torch.cuda.reset_peak_memory_stats()
        nv.reset()
        t = time.time()
        row = {"case": name}
        try:
            res = r.render(args, files)
            row.update(ok=True, info=res["info"])
            (out / f"{name}.mp4").write_bytes(res["outputs"]["output_video"]["bytes"])
        except Exception as e:  # noqa: BLE001 (OOM is the finding, keep going)
            row.update(ok=False, error=f"{type(e).__name__}: {e}"[:400])
            torch.cuda.empty_cache()
        row.update(s=round(time.time() - t, 1), allocated_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2), nvml_gb=round(nv.peak / 1e9, 2),
                   resident_after_gb=round(torch.cuda.memory_allocated() / 1e9, 2))
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "info"}), flush=True)
        (out / "report.json").write_text(json.dumps(rows, indent=2, default=str))
    nv.close()
    print(f"→ {out / 'report.json'}")


if __name__ == "__main__":
    main()

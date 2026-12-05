"""(Re)build vendor/ComfyUI from upstream at the hashes in reference/snapshot.json,
overridden per pack by vendor/pins.json (lab-only bumps; the frozen reference keeps the snapshot's).

    uv run tools/vendor.py                 # full, unpruned tree (then tools/prune.py to cut it down)
    uv run tools/vendor.py --only ComfyUI_essentials   # re-vendor one pack (e.g. to read code prune removed)

Clones are cached in ~/.cache/textureflow-lab/src. Only the packs in LAB_PACKS are
vendored: the other five in the snapshot (Crystools, rgthree, WAS, ControlFlowUtils,
KJNodes) only carry graph plumbing that tflab/pipeline.py does in plain Python. They
stay in the frozen reference tree (lab.py), which renders the original graph.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "ComfyUI"
PINS = ROOT / "vendor" / "pins.json"  # {pack dir name: sha}, lab-only overrides of the snapshot
CACHE = Path.home() / ".cache" / "textureflow-lab" / "src"
LAB_PACKS = [
    "ComfyUI-AnimateDiff-Evolved", "ComfyUI-Advanced-ControlNet", "comfyui_controlnet_aux", "ComfyUI_IPAdapter_plus",
    "ComfyUI_essentials", "eden_comfy_pipelines", "ComfyUI-Frame-Interpolation", "ComfyUI-VideoHelperSuite",
]


def checkout(url: str, sha: str) -> Path:
    src = CACHE / url.rstrip("/").split("/")[-1]
    if not src.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", url, str(src)], check=True)
    if subprocess.run(["git", "-C", str(src), "cat-file", "-e", sha], capture_output=True).returncode:
        subprocess.run(["git", "-C", str(src), "fetch", "-q", "origin"], check=True)
    return src


def export(src: Path, sha: str, dest: Path) -> None:
    """`git archive` = tracked files only, no .git."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(src), "archive", sha], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated names: ComfyUI and/or pack dir names")
    only = set(filter(None, ap.parse_args().only.split(",")))
    snap = json.loads((ROOT / "reference" / "snapshot.json").read_text())
    packs = {url.rstrip("/").split("/")[-1]: (url, sha) for url, sha in snap["custom_nodes"].items()}
    pins = {k: v for k, v in json.loads(PINS.read_text()).items() if not k.startswith("_")} if PINS.exists() else {}
    packs.update({name: (packs[name][0], sha) for name, sha in pins.items()})
    if not only or "ComfyUI" in only:
        keep = {p: VENDOR / "custom_nodes" / p for p in LAB_PACKS if (VENDOR / "custom_nodes" / p).exists()}
        tmp = ROOT / "vendor" / ".packs-tmp"
        if keep and only:  # re-vendoring core alone: keep the packs
            tmp.mkdir(parents=True, exist_ok=True)
            for p, d in keep.items():
                d.rename(tmp / p)
        export(checkout(snap["comfyui_repo"], snap["comfyui"]), snap["comfyui"], VENDOR)
        if keep and only:
            for p in keep:
                (tmp / p).rename(VENDOR / "custom_nodes" / p)
            tmp.rmdir()
        print(f"ComfyUI @ {snap['comfyui'][:10]}")
    for name in LAB_PACKS:
        if only and name not in only:
            continue
        url, sha = packs[name]
        export(checkout(url, sha), sha, VENDOR / "custom_nodes" / name)
        print(f"{name} @ {sha[:10]}" + ("  (vendor/pins.json override)" if name in pins else ""))


if __name__ == "__main__":
    main()

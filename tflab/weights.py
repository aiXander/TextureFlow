"""Local weights for the desktop backend: fetch the `textureflow-models` volume's files into $TFLAB_WEIGHTS and
verify every one against `models.json`'s sha256. Runs in the dev env (stdlib only; `modal` for the volume pull).

    uv run python -m tflab.weights fetch            # missing files only, then verify those
    uv run python -m tflab.weights fetch --verify   # also re-hash files already present
    uv run python -m tflab.weights verify           # hash everything, fetch nothing

Source order per missing file: a READ-ONLY `modal volume get --env wzrd textureflow-models` (needs Modal auth in
the aixander workspace), then the public `url`
(civitai with `~/.civitai_key`). Never writes to the volume (`comfyui_app/app.py::download_models` owns it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

from tflab.local import ROOT, WEIGHTS

VOLUME = "textureflow-models"


def rows() -> list[dict]:
    return json.loads((ROOT / "models.json").read_text())["files"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _from_volume(row: dict, dest: Path) -> bool:
    tmp = dest.with_name(dest.name + ".part")
    tmp.unlink(missing_ok=True)
    r = subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--env", "wzrd", VOLUME, row["path"],
                        str(tmp)], capture_output=True, text=True)
    if r.returncode or not tmp.exists():
        print(f"  volume: {(r.stderr or r.stdout).strip().splitlines()[-1:]}")
        tmp.unlink(missing_ok=True)
        return False
    tmp.rename(dest)
    return True


def _from_url(row: dict, dest: Path) -> bool:
    url = row["url"]
    if not url or url == "generate":
        return False
    if "civitai.com" in url and (key := Path.home() / ".civitai_key").exists():
        url += ("&" if "?" in url else "?") + "token=" + key.read_text().strip()
    req = urllib.request.Request(url, headers={"User-Agent": "textureflow-lab"})
    if "huggingface.co" in url and os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            for chunk in iter(lambda: r.read(16 << 20), b""):
                f.write(chunk)
    except OSError as e:
        print(f"  url: {type(e).__name__}: {e}")
        tmp.unlink(missing_ok=True)
        return False
    tmp.rename(dest)
    return True


def run(fetch: bool, rehash: bool) -> int:
    bad = 0
    for row in rows():
        dest = WEIGHTS / row["path"]
        status = "present"
        if not dest.exists() and fetch:
            dest.parent.mkdir(parents=True, exist_ok=True)
            status = ("volume" if _from_volume(row, dest) else "url" if _from_url(row, dest) else "MISSING")
        if not dest.exists():
            print(f"MISSING   {row['path']}")
            bad += 1
            continue
        if status == "present" and not rehash:
            ok_size = row.get("bytes") in (None, dest.stat().st_size)
            print(f"{'present' if ok_size else 'SIZE?':9} {row['path']}")
            bad += not ok_size
            continue
        digest = sha256(dest)
        ok = not row.get("sha256") or digest == row["sha256"]
        status = "verified" if status == "present" else status
        print(f"{status if ok else 'MISMATCH':9} {row['path']}  {dest.stat().st_size / 1e9:.2f} GB"
              + ("" if ok else f"  got {digest}, want {row['sha256']}"))
        bad += not ok
    print(f"{len(rows()) - bad}/{len(rows())} ok in {WEIGHTS}")
    return bad


def main() -> None:
    from tflab.env import load_env

    load_env()  # repo .env: HF_TOKEN
    ap = argparse.ArgumentParser(prog="python -m tflab.weights")
    ap.add_argument("cmd", choices=["fetch", "verify"])
    ap.add_argument("--verify", action="store_true", help="fetch: also re-hash files already present")
    a = ap.parse_args()
    sys.exit(1 if run(fetch=a.cmd == "fetch", rehash=a.cmd == "verify" or a.verify) else 0)


if __name__ == "__main__":
    main()

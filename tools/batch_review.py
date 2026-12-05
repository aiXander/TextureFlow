"""Build the review page of an experiment batch: results/batch/<stamp>/review.html.

    uv run tools/batch_review.py results/batch/<stamp>

Reads manifest.json + every <group>/<case>/<variant>/result.json (or error.json) that `lab.py::batch` and
`experiments/flashvsr.py` wrote, transcodes a browser-safe h264 proxy per video into proxy/ (q1 renders hevc10,
which browsers may not play; originals are kept; `h264_videotoolbox`, this machine's encoder), and writes one
self-contained page (relative paths, open it directly). Re-run after a partial re-run: proxies that already exist
are reused. The explainers come from the plan module the manifest names (`experiments/plan.py` = batch 1). Per
render it also measures "jerk" on the first pass (8 fps, before RIFE smooths it: mean |change of the frame-to-frame
change| / mean change, from ffmpeg's frame difference; window-seam jitter shows as a high value, benchmarks.md,
batch 1's S2) and extracts STILLS lossless PNG frames of the final video into stills/ (frames a multiple of 3 =
rendered, not RIFE-invented).
The page: one view per experiment group (← / → or the sidebar), per case the control + variants side by side with
synced loop playback, first-pass / final / control-signal toggle, and one full-screen viewer (click any video, or
A/B two of them): ← / → flips videos at the same moment, space freezes a frame and every flip then lands on that
exact frame, ↑ / ↓ steps frames, S shows the lossless stills, 1–5 or the clickable stars rate and the row re-sorts
by rating live (O: grid order), F auto-flips, Z zooms;
per-variant favourite + 1–5 rating + note, per-group winner + verdict + note, autosaved in localStorage, and an
Export feedback button (markdown).
"""

from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
plan = None  # the batch's plan module (manifest "plan"): explainers GUIDE, CASES, describe, TITLE

VIDEOS = {"first_pass_video": "first pass", "output_video": "final", "control_signal_preview": "control signal"}
GROUP_ORDER = ["SPEED", "S1", "S2", "S3", "S4", "S5", "S6", "L2", "Q3a", "Q3b", "Q5", "Q6", "Q7", "Q8", "Q9",
               "B2", "B4", "B8", "control"]
TITLES = {"control": "Controls", "S1": "CFG schedule", "S2": "Views-only context", "S3": "ESRGAN fp16 batched",
          "S4": "Latent upscale sweep", "S5": "Skip empty IP-Adapter slots", "S6": "ControlNet stop × strength",
          "L2": "Negative embedding", "Q3a": "ControlNet++ canny", "Q3b": "Segmentation ControlNet",
          "Q5": "IP-Adapter settings", "Q6": "TCD sampler", "Q7": "RIFE 4.26", "Q8": "VAE ft-mse",
          "Q9": "Reference ControlNet", "B2": "AnimateDiff-Lightning", "B4": "Nomos compact upscaler",
          "B8": "FlashVSR+", "SPEED": "Combined speed check (HD)", "AREA": "Pixel count (≈16:9)",
          "ASPECT": "Aspect ratio (≈0.33 MP)", "SQUARE": "Square sizes", "GRID": "64-px grid alignment"}


STILLS = (0.2, 0.5, 0.8)  # where in the final video the stills viewer's frames sit (fraction of its length)

# proxy/ = light grid copies (many play at once), proxy_hd/ = full size for the enlarge / A-B view
PROXIES = {"proxy": (640, "3M"), "proxy_hd": (1920, "16M")}


def proxy(src: Path, dst: Path, width: int, bitrate: str) -> None:
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf",
                    f"scale='min({width},iw)':-2:flags=lanczos,format=yuv420p", "-c:v", "h264_videotoolbox",
                    "-b:v", bitrate, "-tag:v", "avc1", "-movflags", "+faststart", "-an", str(dst)], check=True)


def fps(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    n, d = out.split("/")
    return round(int(n) / int(d), 3)


def jerk(path: Path) -> float | None:
    """Mean |Δ of the frame-to-frame change| / mean change (gray, 256 px wide); cached next to the video."""
    cache = path.with_suffix(".jerk.json")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return json.loads(cache.read_text())["jerk"]
    log = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                          "scale=256:-2,format=gray,tblend=all_mode=difference,signalstats,"
                          "metadata=print:key=lavfi.signalstats.YAVG:file=-", "-f", "null", "-"],
                         capture_output=True, text=True, check=True).stdout
    d = [float(x) for x in re.findall(r"YAVG=([\d.]+)", log)][1:]  # tblend's first frame is the frame itself
    j = round(sum(abs(b - a) for a, b in zip(d, d[1:], strict=False)) / (len(d) - 1) / (sum(d) / len(d)), 3) \
        if len(d) > 2 and sum(d) else None
    cache.write_text(json.dumps({"jerk": j}))
    return j


def frames(path: Path) -> int:
    return int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                               "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                              capture_output=True, text=True, check=True).stdout.strip())


def still(src: Path, n: int, dst: Path) -> None:
    """Frame n of src as a lossless PNG (the exact decoded pixels)."""
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"select=eq(n\\,{n})", "-frames:v", "1",
                    "-pix_fmt", "rgb24", str(dst)], check=True)


def load(batch: Path) -> tuple[dict, dict[str, dict]]:
    global plan
    manifest = json.loads((batch / "manifest.json").read_text())
    plan = importlib.import_module(f"experiments.{manifest.get('plan', 'plan')}")
    jobs = {j["key"]: dict(j) for j in manifest["jobs"]}
    if (batch / "B8").exists():
        for case in ("q1", "q2"):
            jobs.setdefault(f"B8/{case}/flashvsr", {"key": f"B8/{case}/flashvsr", "group": "B8", "case": case,
                                                   "variant": "flashvsr", "label": "FlashVSR+",
                                                   "control": f"control/{case}/control", "exp": {}})
    for key, j in jobs.items():
        d = batch / key
        if (d / "result.json").exists():
            j["result"] = json.loads((d / "result.json").read_text())
        if (d / "error.json").exists():
            j["error"] = json.loads((d / "error.json").read_text()).get("error")
    return manifest, jobs


def card(j: dict, ctl: dict | None) -> dict:
    r = j.get("result") or {}
    change = plan.describe(j.get("exp"), j.get("args"), (ctl or {}).get("args")) if ctl is not j else \
        "no change (reference render)"
    m = r.get("metrics") or {}
    vs = m.get("vs_control") or {}
    c = {"key": j["key"], "variant": j["variant"], "label": j["label"], "exp": j.get("exp") or {}, "change": change,
         "error": j.get("error") if not r else None, "render_s": r.get("render_s"),
         "steps": (r.get("info") or {}).get("steps"), "vram": (r.get("info") or {}).get("peak_vram_gb"),
         "shape_f1": m.get("shape_f1"), "videos": {}}
    c["videos_hd"], c["fps"] = {}, {}
    for k in VIDEOS:
        if (j.get("_dir") or Path()).joinpath(f"{k}.mp4").exists():
            c["videos"][k] = f"proxy/{j['key']}/{k}.mp4"
            c["videos_hd"][k] = f"proxy_hd/{j['key']}/{k}.mp4"
            c["fps"][k] = fps(j["_dir"] / f"{k}.mp4")
    if "output_video" in c["videos"]:
        c["jerk"] = jerk(j["_dir"] / "first_pass_video.mp4") if "first_pass_video" in c["videos"] else None
        n = frames(j["_dir"] / "output_video.mp4")
        c["stills"] = {str(f): f"stills/{j['key']}/f{f:04d}.png" for f in (round(n * x / 3) * 3 for x in STILLS)}
    fp, out = vs.get("first_pass_video") or {}, vs.get("output_video") or {}
    c.update(fp_ssim=fp.get("ssim"), fp_identical=fp.get("identical_pixels"), fp_psnr=fp.get("psnr"),
             out_ssim=out.get("ssim"))
    cr = (ctl or {}).get("result") or {}
    if r and cr and ctl is not j:
        c["delta_s"] = round(r["render_s"] - cr["render_s"], 2)
        moves = {k: round(v - cr.get("stage_s", {}).get(k, 0), 2) for k, v in r.get("stage_s", {}).items()}
        c["moves"] = sorted(([k, v] for k, v in moves.items() if abs(v) >= 0.3), key=lambda kv: -abs(kv[1]))[:3]
    return c


def build(batch: Path) -> Path:
    manifest, jobs = load(batch)
    for j in jobs.values():
        j["_dir"] = batch / j["key"]
    todo = [(batch / j["key"] / f"{k}.mp4", batch / d / j["key"] / f"{k}.mp4", w, br)
            for j in jobs.values() for k in VIDEOS if (batch / j["key"] / f"{k}.mp4").exists()
            for d, (w, br) in PROXIES.items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda a: proxy(*a), todo))
    groups, shots = [], []
    first = getattr(plan, "GROUP_ORDER", GROUP_ORDER)  # a plan may order its own groups
    order = first + sorted({j["group"] for j in jobs.values()} - set(first))
    for g in order:
        members = [j for j in jobs.values() if j["group"] == g]
        if not members:
            continue
        rows = []
        for case in dict.fromkeys(j["case"] for j in members):
            in_case = [j for j in members if j["case"] == case]
            ref_key = next((j["control"] for j in in_case if j["control"]), "")
            ref = jobs.get(ref_key) if ref_key else None
            cards = [] if ref is None or ref in in_case else [{**card(ref, ref), "is_control": True}]
            cards += [{**card(j, ref or j), "is_control": j is ref or not j["control"]} for j in in_case]
            rows.append({"case": case, "case_about": plan.CASES.get(case, case), "control": ref_key, "cards": cards})
        what, look = plan.GUIDE.get(g, (manifest.get("about", {}).get(g, ""), ""))
        title = {**TITLES, **getattr(plan, "GROUP_TITLES", {})}.get(g, g)
        groups.append({"id": g, "title": title, "about": what, "look": look,
                       "focus": manifest.get("focus", {}).get(g, "first_pass_video"), "rows": rows})
    for g in groups:
        for r in g["rows"]:
            for c in r["cards"]:
                shots += [(batch / c["key"] / "output_video.mp4", int(f), batch / p)
                          for f, p in (c.get("stills") or {}).items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda a: still(*a), dict.fromkeys(shots)))
    runs = [json.loads(line) for line in (batch / "runs.jsonl").read_text().splitlines()] \
        if (batch / "runs.jsonl").exists() else []
    data = {"stamp": manifest["stamp"], "title": getattr(plan, "TITLE", "experiment batch 1"), "groups": groups,
            "videos": VIDEOS, "runs": runs}
    page = batch / "review.html"
    page.write_text(HTML.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    return page


HTML = (Path(__file__).with_name("batch_review.html")).read_text()  # the page; __DATA__ = the batch as JSON


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(build(Path(sys.argv[1]).resolve()))

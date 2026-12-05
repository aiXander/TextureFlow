"""Bisect a quick-suite parity mismatch: render variants of a case through `Lab.parity` (frozen reference
vs lab, L40S) and save everything for side-by-side viewing in results/q1-parity/<variant>/.

    uv run python tools/q1_parity.py q1 q1_384sq q1_dn1 ...      # variants by name (VARIANTS below)
    uv run python tools/q1_parity.py --repeat q1                  # + a second parity run: ref-vs-ref, lab-vs-lab
    uv run python tools/q1_parity.py --isolate q1                 # free the other side's VRAM first → <variant>-iso/

Per variant folder: ref_*.mp4 / lab_*.mp4, side_by_side_first_pass.mp4 (ref | lab | |diff|×4), sheet.png
(first pass, frames at 25/50/75 %), report.json, notes.md. results/q1-parity/README.md gets one row per
variant (rewritten from every report.json on disk).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lab import PARITY_GPU, Lab, app  # noqa: E402
from tflab import cases  # noqa: E402

OUT = ROOT / "results" / "q1-parity"
Q = cases.quick_cases()

# name → (base case, arg overrides, what it isolates). Each q1_* changes one ingredient of q1.
VARIANTS = {
    "q1": ("q1_regions_img2img", {}, "q1 as in the quick suite"),
    "q2": ("q2_scribble_5styles", {}, "q2 as in the quick suite"),
    "q1_384sq": ("q1_regions_img2img", {"output_width": 384, "output_height": 384}, "resolution 640×480 → 384×384"),
    "q1_512x320": ("q1_regions_img2img", {"output_width": 512, "output_height": 320}, "resolution → 512×320"),
    "q1_dn1": ("q1_regions_img2img", {"denoise": 1.0}, "denoise 0.8 → 1.0 (no img2img)"),
    "q1_dn07": ("q1_regions_img2img", {"denoise": 0.7}, "denoise 0.8 → 0.7"),
    "q1_steps4": ("q1_regions_img2img", {"n_steps": 4}, "n_steps 8 → 4 (effective 7 → 4)"),
    "q1_2s": ("q1_regions_img2img", {"n_seconds": 2}, "6 s (51 frames) → 2 s (17 frames, one GIF loop)"),
    "q1_nocn": ("q1_regions_img2img", {"use_controlnet1": False}, "ControlNet off (Canny preview still runs)"),
    "q1_1style": ("q1_regions_img2img", {"images": ["crowd.jpg"]}, "3 styles → 1"),
    "q1_noregions": ("q1_regions_img2img", {"map_shape_input_to_ip_masks": False},
                     "GIF colour regions → the default animated style mapping"),
    "q1_scribble": ("q1_regions_img2img", {"preprocessor1": "Scribble_XDoG_Preprocessor"},
                    "Canny → Scribble XDoG preprocessor/ControlNet"),
}


def _sh(*cmd: str) -> None:
    subprocess.run(cmd, check=True, capture_output=True)


def side_by_side(d: Path) -> None:
    """ref | lab | |diff|×4 of the first pass, labelled, h264_videotoolbox (M2)."""
    ref, lab = d / "ref_first_pass_video.mp4", d / "lab_first_pass_video.mp4"
    font = "/System/Library/Fonts/Supplemental/Arial.ttf"
    lbl = lambda t: (f"drawtext=fontfile={font}:text='{t}':x=10:y=10:fontsize=24:fontcolor=white"  # noqa: E731
                     ":box=1:boxcolor=black@0.6")
    fc = (f"[0:v]format=rgb24,split[a][a2];[1:v]format=rgb24,split[b][b2];"
          f"[a2][b2]blend=all_mode=difference,lutrgb=r='min(val*4,255)':g='min(val*4,255)':b='min(val*4,255)'[df];"
          f"[a]{lbl('reference')}[al];[b]{lbl('lab')}[bl];[df]{lbl('|diff| x4')}[dl];"
          f"[al][bl][dl]hstack=3,format=yuv420p")
    _sh("ffmpeg", "-v", "error", "-y", "-i", str(ref), "-i", str(lab), "-filter_complex", fc,
        "-c:v", "h264_videotoolbox", "-b:v", "20M", str(d / "side_by_side_first_pass.mp4"))


def run_variant(lab, name: str, repeat: bool, isolate: bool) -> dict:
    base, over, why = VARIANTS[name]
    why += " — isolated (other side's VRAM freed before each render)" if isolate else ""
    tag = f"{name}-iso" if isolate else name
    args, files = Q[base]
    args = {**args, **over}
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = lab.parity.remote(name, args, files, isolate=isolate)
    for side in ("ref", "lab"):
        for out, o in res[side].items():
            (d / f"{side}_{out}.mp4").write_bytes(o["bytes"])
    ref = {k: o["bytes"] for k, o in res["ref"].items()}
    labo = {k: o["bytes"] for k, o in res["lab"].items()}
    fp = lab.compare.remote({"output_video": ref["first_pass_video"]}, {"output_video": labo["first_pass_video"]})
    (d / "sheet.png").write_bytes(fp["sheet"])
    rep = {"variant": tag, "base": base, "overrides": over, "isolates": why, "args": args,
           "ref_s": res["report"]["ref_s"], "lab_s": res["report"]["lab_s"], "info": res["report"]["info"],
           "ref_vs_lab": res["report"]["outputs"], "vram": res["report"]["vram"]}
    if repeat:  # a second parity call: is each side deterministic run to run?
        res2 = lab.parity.remote(name, args, files, isolate=isolate)
        for side in ("ref", "lab"):
            for out, o in res2[side].items():
                (d / f"{side}2_{out}.mp4").write_bytes(o["bytes"])
        ref2 = {k: o["bytes"] for k, o in res2["ref"].items()}
        lab2 = {k: o["bytes"] for k, o in res2["lab"].items()}
        rep["ref_vs_ref2"] = lab.compare.remote(ref, ref2)["report"]
        rep["lab_vs_lab2"] = lab.compare.remote(labo, lab2)["report"]
        rep["ref2_vs_lab2"] = res2["report"]["outputs"]
        rep["vram2"] = res2["report"]["vram"]
    rep["wall_s"] = round(time.time() - t0, 1)
    (d / "report.json").write_text(json.dumps(rep, indent=2))
    side_by_side(d)
    write_notes(d, rep)
    f = rep["ref_vs_lab"]["first_pass_video"]
    print(f"{tag:<16} first_pass identical={f.get('identical_pixels')} max_abs={f.get('max_abs')} "
          f"ssim={f.get('ssim')}  ({rep['wall_s']}s)", flush=True)
    return rep


def _fp(r: dict | None) -> str:
    if not r:
        return "-"
    f = r["first_pass_video"]
    return "identical" if f.get("identical_pixels") else f"max_abs {f.get('max_abs')} / SSIM {f.get('ssim')}"


def write_notes(d: Path, rep: dict) -> None:
    lines = [f"# {rep['variant']}: {rep['isolates']}", "", f"Base case `{rep['base']}`, overrides "
             f"`{json.dumps(rep['overrides'])}`. Effective steps {rep['info'].get('steps')}, "
             f"{rep['info'].get('n_frames')} frames, size {rep['info'].get('size')}.", "",
             "| comparison | first pass | control preview | mapping preview | final video SSIM |",
             "|---|---|---|---|---|"]
    for k in ("ref_vs_lab", "ref_vs_ref2", "lab_vs_lab2", "ref2_vs_lab2"):
        if k in rep:
            o = rep[k]
            ident = {n: "identical" if o[n].get("identical_pixels") else f"max_abs {o[n].get('max_abs')}"
                     for n in ("control_signal_preview", "mapping_motion_preview")}
            lines.append(f"| {k} | {_fp(o)} | {ident['control_signal_preview']} | {ident['mapping_motion_preview']} "
                         f"| {o['output_video'].get('ssim')} |")
    for k in ("vram", "vram2"):
        if k in rep:
            lines.append(f"\n{k}: `{json.dumps(rep[k])}`")
    lines += ["", f"Args: `{json.dumps(rep['args'])}`", ""]
    (d / "notes.md").write_text("\n".join(lines))


def write_readme() -> None:
    rows = ["# q1 parity bisect", "", "Frozen reference vs lab, L40S. *first pass* = raw diffusion output "
            "(before RIFE), the parity signal.", "",
            "| variant | what it changes vs q1 | first pass ref vs lab | ref vs ref (re-run) | lab vs lab (re-run) "
            "| folder |",
            "|---|---|---|---|---|---|"]
    order = list(VARIANTS)

    def key(p: Path) -> tuple:
        base = p.parent.name.removesuffix("-iso")
        return (order.index(base) if base in order else 99, p.parent.name)

    for p in sorted(OUT.glob("*/report.json"), key=key):
        r = json.loads(p.read_text())
        rows.append(f"| {r['variant']} | {r['isolates']} | {_fp(r['ref_vs_lab'])} | {_fp(r.get('ref_vs_ref2'))} "
                    f"| {_fp(r.get('lab_vs_lab2'))} | `{p.parent}` |")
    (OUT / "README.md").write_text("\n".join(rows) + "\n")


def main() -> None:
    argv = sys.argv[1:]
    repeat = "--repeat" in argv
    isolate = "--isolate" in argv
    names = [a for a in argv if not a.startswith("--")]
    with app.run():
        lab = Lab.with_options(gpu=PARITY_GPU)()
        with ThreadPoolExecutor(max_workers=3) as pool:  # Lab max_containers=3
            futs = [pool.submit(run_variant, lab, n, repeat, isolate) for n in names]
            for f in futs:
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    print(f"FAIL {e!r}"[:600], flush=True)
    write_readme()
    print(f"-> {OUT}/README.md")


if __name__ == "__main__":
    main()

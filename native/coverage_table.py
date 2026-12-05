"""Tabulate the line coverage of `native/probe.py::coverage` per subsystem.

    uv run --with coverage==7.10.7 native/coverage_table.py [results/native/coverage/tf.coverage]

Reads the coverage DB the run downloaded (contexts: `boot`, `render:<case>`) and counts statements locally
with coverage's own parser against vendor/ComfyUI (the same files the container copied to /root/ComfyUI).
Columns: statements in the vendored tree, statements in files the boot imported, statements executed at
boot (module bodies, decorators, registration), statements executed by at least one render.
Writes results/native/coverage/table.md and per_file.json next to the DB.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

from coverage import CoverageData
from coverage.parser import PythonParser

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "ComfyUI"
REMOTE = "/root/ComfyUI/"

GROUPS = [  # first prefix match wins
    ("core · SD1.5 model code (ldm/modules, cldm, CLIP, VAE)",
     ("comfy/ldm/modules/", "comfy/ldm/models/", "comfy/ldm/util.py", "comfy/cldm/", "comfy/clip_model.py",
      "comfy/clip_vision.py", "comfy/sd1_clip.py")),
    ("core · other model architectures (comfy/ldm/*)", ("comfy/ldm/",)),
    ("core · text encoders (non-SD1.5)", ("comfy/text_encoders/",)),
    ("core · samplers + k-diffusion", ("comfy/samplers.py", "comfy/sample.py", "comfy/k_diffusion/",
                                       "comfy/model_sampling.py", "comfy/sampler_helpers.py")),
    ("core · model mgmt / patcher / loaders / ops", ("comfy/",)),
    ("core · built-in extra nodes (comfy_extras)", ("comfy_extras/",)),
    ("core · API nodes (comfy_api_nodes)", ("comfy_api_nodes/",)),
    ("core · server, app, execution, node API", ("app/", "api_server/", "server.py", "execution.py",
                                                 "comfy_execution/", "comfy_api/", "middleware/", "main.py",
                                                 "nodes.py", "folder_paths.py", "utils/", "protocol.py",
                                                 "comfy_config/", "latent_preview.py", "node_helpers.py",
                                                 "hook_breaker_ac10a0.py", "comfyui_version.py", "cuda_malloc.py")),
]


def group_of(path: str) -> str:
    if path.startswith("custom_nodes/"):
        return "pack · " + path.split("/")[1].removesuffix(".py")
    for name, prefixes in GROUPS:
        if path.startswith(prefixes):
            return name
    return "core · other"


def statements(path: Path) -> set[int]:
    try:
        p = PythonParser(filename=str(path))
        p.parse_source()
        return set(p.statements)
    except Exception:  # noqa: BLE001 — unparsable leftovers
        return set()


def main(db: str = "results/native/coverage/tf.coverage") -> None:
    data = CoverageData(db)
    data.read()
    contexts = sorted(c for c in data.measured_contexts() if c.startswith("render:"))
    measured = {f[len(REMOTE):]: f for f in data.measured_files() if f.startswith(REMOTE)}
    per_file = {}
    for p in sorted(VENDOR.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(VENDOR))
        st = statements(p)
        row = {"stmts": len(st), "imported": rel in measured}
        if rel in measured:
            f = measured[rel]
            data.set_query_contexts(["^boot$"])
            row["boot"] = len(set(data.lines(f) or []) & st)
            data.set_query_contexts(["^render:"])
            row["render"] = len(set(data.lines(f) or []) & st)
            row["per_case"] = {}
            for c in contexts:
                data.set_query_context(c)
                n = len(set(data.lines(f) or []) & st)
                if n:
                    row["per_case"][c[len("render:"):]] = n
        per_file[rel] = row
    data.set_query_contexts(None)

    agg = defaultdict(lambda: defaultdict(int))
    for rel, r in per_file.items():
        g = agg[group_of(rel)]
        g["files"] += 1
        g["stmts"] += r["stmts"]
        if r["imported"]:
            g["files_imported"] += 1
            g["stmts_imported"] += r["stmts"]
            g["boot"] += r["boot"]
            g["render"] += r["render"]
            g["files_render"] += r["render"] > 0
    lines = ["| subsystem | files: vendored / imported / used by a render | statements | run at boot | "
             "run by a render | render share |", "|---|---|---|---|---|---|"]
    tot = defaultdict(int)
    for name in sorted(agg, key=lambda n: (not n.startswith("core"), n)):
        g = agg[name]
        for k, v in g.items():
            tot[k] += v
        lines.append(f"| {name} | {g['files']} / {g['files_imported']} / {g['files_render']} | {g['stmts']:,} | "
                     f"{g['boot']:,} | {g['render']:,} | {100 * g['render'] / max(g['stmts'], 1):.1f} % |")
    lines.append(f"| **total** | {tot['files']} / {tot['files_imported']} / {tot['files_render']} | "
                 f"{tot['stmts']:,} | {tot['boot']:,} | {tot['render']:,} | "
                 f"{100 * tot['render'] / tot['stmts']:.1f} % |")
    top = sorted(((r.get("render", 0), p) for p, r in per_file.items()), reverse=True)[:30]
    lines += ["", "Top files by statements executed during renders:", ""]
    lines += [f"    {n:>5} / {per_file[p]['stmts']:>5}  {p}" for n, p in top]
    out = "\n".join(lines)
    print(out)
    d = Path(db).parent
    (d / "table.md").write_text(out + "\n")
    (d / "per_file.json").write_text(json.dumps(per_file, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])

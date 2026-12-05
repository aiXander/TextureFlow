"""Delete every vendored file the trace never touched.

    uv run modal run --env wzrd lab.py::trace      # → results/trace/touched.json
    uv run tools/prune.py results/trace/touched.json

Keeps: every file a traced render imported or opened, every directory it listed,
the packages' __init__.py files on those paths, and every LICENSE/NOTICE file.
Writes the manifest it pruned against to vendor/touched.json (so the cut is
reproducible: tools/vendor.py then tools/prune.py vendor/touched.json) and
prints per-pack before/after counts. Run lab.py::parity afterwards: a file the
trace could not see (read by C code, only reached on an untested branch) shows
up there as a crash or a diff.
"""

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "ComfyUI"
ALWAYS = ("LICENSE", "LICENCE", "NOTICE", "COPYING")


def group(rel: str) -> str:
    parts = rel.split("/")
    return f"custom_nodes/{parts[1]}" if parts[0] == "custom_nodes" and len(parts) > 2 else "core"


def py_lines(p: Path) -> int:
    return p.read_bytes().count(b"\n") if p.suffix == ".py" else 0


def main(manifest: Path) -> None:
    t = json.loads(manifest.read_text())
    keep: set[str] = set()
    for rel in t["imported"] + t["opened"]:
        keep.add(rel)
        parts = rel.split("/")
        for i in range(1, len(parts)):  # package __init__ files on the way down
            keep.add("/".join(parts[:i] + ["__init__.py"]))
    listed = set(t["listed"])

    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # files before/after, py lines before/after
    for p in sorted(VENDOR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(VENDOR).as_posix()
        s = stats[group(rel)]
        s[0] += 1
        s[2] += py_lines(p)
        if rel in keep or p.name.upper().startswith(ALWAYS):
            s[1] += 1
            s[3] += py_lines(p)
        else:
            p.unlink()
    # Drop emptied directories, except ones a render listed (code may expect them to exist).
    for d in sorted((d for d in VENDOR.rglob("*") if d.is_dir()), key=lambda d: -len(d.parts)):
        if not any(d.iterdir()) and d.relative_to(VENDOR).as_posix() not in listed:
            d.rmdir()
    if manifest.resolve() != (ROOT / "vendor" / "touched.json").resolve():
        shutil.copy(manifest, ROOT / "vendor" / "touched.json")

    print(f"{'part':<45}{'files':>16}{'python lines':>22}")
    tot = [0, 0, 0, 0]
    for g, s in sorted(stats.items()):
        print(f"{g:<45}{s[0]:>7} → {s[1]:<6}{s[2]:>11} → {s[3]:<8}")
        tot = [a + b for a, b in zip(tot, s, strict=True)]
    print(f"{'total':<45}{tot[0]:>7} → {tot[1]:<6}{tot[2]:>11} → {tot[3]:<8}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

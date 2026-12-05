"""Build the local GPU venv (desktop backend): the image's three install steps (`tflab/stack.py`) into
`$TFLAB_STATE/venvs/<lock hash>`, then point `$TFLAB_STATE/venv` at it. A finished venv is never rebuilt,
and the symlink only moves after a build succeeded, so a failed install never breaks the running one.

    uv run tools/local_setup.py            # build (if missing) + switch the venv symlink
    uv run tools/local_setup.py --check    # print the hash / path, build nothing

System packages it expects (the image's apt list): see `tflab.stack.APT`.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tflab import local, stack  # noqa: E402


def build(venv: Path) -> None:
    """Built in place (venv shebangs hardcode their path); `.complete` marks success, a partial dir is wiped."""
    shutil.rmtree(venv, ignore_errors=True)
    subprocess.run(["uv", "venv", "--python", stack.PYTHON, str(venv)], check=True)
    target = f"--python {venv / 'bin' / 'python'}"
    for cmd in stack.install_steps(target, constraints=str(ROOT / "constraints.txt"),
                                   lock=str(ROOT / "requirements.lock")):
        print(f"[setup] {cmd}", flush=True)
        subprocess.run(cmd, shell=True, check=True, cwd=ROOT)
    (venv / ".complete").write_text(stack.lock_hash(ROOT) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    venv = local.STATE / "venvs" / stack.lock_hash(ROOT)
    link = local.STATE / "venv"
    print(f"[setup] state {local.STATE}  venv {venv}  ready={(venv / '.complete').exists()}")
    if a.check:
        return
    venv.parent.mkdir(parents=True, exist_ok=True)
    if not (venv / ".complete").exists():
        build(venv)
    tmp_link = link.with_name("venv.new")
    if tmp_link.is_symlink():
        tmp_link.unlink()
    tmp_link.symlink_to(venv)
    os.replace(tmp_link, link)  # atomic swap
    print(f"[setup] {link} -> {venv}")


if __name__ == "__main__":
    main()

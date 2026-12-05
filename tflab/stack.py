"""The Python stack every TextureFlow backend installs: one home for the image's install steps.

`lab.py` and `deploy.py` build their Modal image layers from these strings, and `tools/local_setup.py`
runs the same three steps into a local venv, so the desktop stack can't drift from production's.
The Modal strings (`target="--system"`, `/root/...` paths) must stay byte-identical to what the image
had before this file existed: Modal hashes them, and a changed string rebuilds the heavy layers
(CLAUDE.md rule 5). The fallback `comfyui_app/app.py` keeps its own frozen copy on purpose.

No imports: lab.py reads this while Modal builds its image.
"""

import hashlib
from pathlib import Path

TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
UV = "uv==0.12.19"
PYTHON = "3.11"
APT = ("git", "git-lfs", "ffmpeg", "libgl1", "libglib2.0-0", "libmagic1", "libegl1",
       "build-essential", "pkg-config", "libcairo2-dev")
TORCH = "torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 xformers==0.0.35"
SAGE = "sageattention==1.0.6"


def install_steps(target: str = "--system", constraints: str = "/root/constraints.txt",
                  lock: str = "/root/requirements.lock") -> list[str]:
    """The three install commands, in order: torch + xformers, sageattention, requirements.lock.
    `target` is `--system` in the image, `--python <venv>/bin/python` locally."""
    return [
        f"uv pip install {target} --index-url {TORCH_INDEX} {TORCH}",
        f"uv pip install {target} {SAGE} -c {constraints}",
        f"uv pip install {target} -r {lock} --extra-index-url {TORCH_INDEX} --index-strategy unsafe-best-match",
    ]


def lock_hash(root: Path) -> str:
    """Names a local venv: everything that decides its contents (lock, constraints, the steps themselves)."""
    h = hashlib.sha256()
    for name in ("requirements.lock", "constraints.txt"):
        h.update((Path(root) / name).read_bytes())
    h.update("\n".join(install_steps()).encode())
    return h.hexdigest()[:12]

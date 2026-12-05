"""Load the repo's gitignored `.env` (KEY=VALUE lines) into os.environ, without overriding what's already set.

Holds the optional download keys (`CIVITAI_TOKEN`, `HF_TOKEN`; template: `.env.example`). Modal's own login lives
in `~/.modal.toml`, the desktop job server's token in `~/.config/textureflow/env`; neither belongs here.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def load_env(path: Path = ENV_FILE) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        value = value.strip().strip("'\"")
        if value:
            os.environ.setdefault(key.strip(), value)

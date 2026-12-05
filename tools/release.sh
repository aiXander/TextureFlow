#!/usr/bin/env bash
# Production release of the Modal app `textureflow` (env `wzrd`), run from Xander's laptop with his own
# Modal login. GitHub holds no Modal credential: a Modal token reaches the whole workspace (other
# projects' secrets included), and the one that used to sit in this repo's Actions secrets was stolen on 2026-11-11.
# Gate -> deploy -> check the deployed app (which also takes its GPU snapshot) -> roll back if the check fails.
# Reference: docs/reference/deploy.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export MODAL_ENVIRONMENT=wzrd  # not the workspace default; every command below also passes --env wzrd

# `modal deploy` bakes the working tree, not HEAD: refuse anything uncommitted in what the image contains,
# so the deployed code is always a commit (spec() reports HEAD as git_sha).
BAKED=(deploy.py tflab vendor reference requirements.lock constraints.txt pyproject.toml uv.lock)
if [[ -n "$(git status --porcelain -- "${BAKED[@]}")" ]]; then
  echo "refusing to release: uncommitted or untracked changes in what the image contains:" >&2
  git status --short -- "${BAKED[@]}" >&2
  exit 1
fi
echo "releasing $(git rev-parse --short HEAD) to textureflow (env wzrd)"

uv sync
uv run ruff check .
echo "== gate: lab smoke render of this commit"
uv run modal run --env wzrd lab.py::run --case smoke
echo "== deploy"
uv run modal deploy --env wzrd deploy.py
echo "== check the deployed app (also takes its GPU snapshot)"
if ! uv run modal run --env wzrd deploy.py::check; then
  echo "check failed: rolling back to the previous version" >&2
  uv run modal app rollback textureflow --env wzrd
  exit 1
fi
echo "released $(git rev-parse --short HEAD)"

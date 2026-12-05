#!/usr/bin/env bash
# Export this repo's HEAD to a separate public repo as one clean snapshot commit, without the private history
# (it holds an attacker's workflow from the 2026-11 compromise and old private details). Run it again later to
# add a new snapshot on top. It never pushes: review, then push the public repo yourself.
#
#   tools/public_export.sh [target-dir]      # default: ../textureflow-public
#
# Gates, any hit aborts: gitleaks on the snapshot, plus a grep for the private-detail patterns below.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
TARGET="${1:-../textureflow-public}"
AUTHOR_NAME="Xander Steenbrugge"
AUTHOR_EMAIL="24993604+aiXander@users.noreply.github.com"
SHA=$(git rev-parse --short HEAD)

[ -z "$(git status --porcelain --untracked-files=no)" ] || echo "note: uncommitted changes are NOT exported (HEAD only)"

mkdir -p "$TARGET"
if [ ! -d "$TARGET/.git" ]; then git -C "$TARGET" init -q -b main; fi
# Replace the snapshot's tree with HEAD's tracked files (keeps the public repo's own .git).
find "$TARGET" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
git archive HEAD | tar -x -C "$TARGET"

# Private-detail gate: Tailscale (CGNAT) IPs, user@host rsync targets, tailnet hostnames, CI secret dumps,
# private env files, S3 buckets, personal email addresses.
PATTERNS='\b100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}\b|[a-z0-9]+@[0-9]{1,3}\.[0-9]{1,3}\.|[a-z0-9-]+\.[a-z0-9-]+\.ts\.net|toJSON\(secrets\)|\.env\.(STAGE|PROD)|s3://|BUCKET *=|[A-Za-z0-9._%+-]+@gmail\.com'
if hits=$(grep -rnIE "$PATTERNS" "$TARGET" --exclude-dir=.git --exclude-dir=vendor --exclude=public_export.sh); then
  echo "ABORT: private details in the snapshot:"; echo "$hits"; exit 1
fi
(cd "$TARGET" && gitleaks dir . --no-banner --redact >/dev/null 2>&1) || {
  # The one known false positive (a model name in vendored ComfyUI code) is skipped via .gitleaksignore.
  echo "ABORT: gitleaks found something:"; (cd "$TARGET" && gitleaks dir . --no-banner --redact -v 2>&1 | tail -30); exit 1; }

git -C "$TARGET" add -A
if git -C "$TARGET" diff --cached --quiet; then echo "nothing changed since the last export"; exit 0; fi
GIT_AUTHOR_NAME="$AUTHOR_NAME" GIT_AUTHOR_EMAIL="$AUTHOR_EMAIL" \
GIT_COMMITTER_NAME="$AUTHOR_NAME" GIT_COMMITTER_EMAIL="$AUTHOR_EMAIL" \
  git -C "$TARGET" commit -q -m "TextureFlow snapshot (lab @ $SHA)"
echo "exported lab @ $SHA → $TARGET ($(git -C "$TARGET" rev-list --count HEAD) public commit(s)); review, then push it yourself"

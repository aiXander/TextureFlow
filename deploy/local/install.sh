#!/usr/bin/env bash
# The local job server as a systemd user service, running from its own clone (~/textureflow-service), so edits
# in a dev checkout never reach it until you sync. Enabled at boot: the server is light, its GPU worker boots on demand
# and exits when idle. WZRD's hub restarts a dead server over SSH with `~/.local/bin/textureflow-ctl start` (a symlink
# into the service clone, so sync updates it).
#   deploy/local/install.sh            clone, env file with a fresh token, unit + ctl, enable + start
#   deploy/local/install.sh sync       pull main into the service clone and restart (waits until no job runs)
#   deploy/local/install.sh token      print the token (for WZRD's TEXTUREFLOW_LOCAL_TOKEN)
# Needs once, as root: `sudo loginctl enable-linger $USER` (runs with nobody logged in).
set -euo pipefail
SVC=~/textureflow-service
ENVF=~/.config/textureflow/env
REPO=$(git -C "$(dirname "$0")" remote get-url origin)
PORT=$(grep -E '^TFLAB_PORT=' "$ENVF" 2>/dev/null | cut -d= -f2 || true)

health() {
  local tok; tok=$(grep -E '^TFLAB_TOKEN=' "$ENVF" | cut -d= -f2)
  curl -fsS -m 3 -H "Authorization: Bearer $tok" "http://$(tailscale ip -4 | head -1):${PORT:-8790}/v1/health"
}

case "${1:-install}" in
  install)
    [ -d "$SVC/.git" ] || git clone -q "$REPO" "$SVC"
    if [ ! -s "$ENVF" ]; then
      mkdir -p "$(dirname "$ENVF")"
      (umask 077; sed "s/^TFLAB_TOKEN=.*/TFLAB_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')/" \
        "$(dirname "$0")/env.example" > "$ENVF")
    fi
    mkdir -p ~/.config/systemd/user ~/.local/bin
    cp "$SVC/deploy/local/textureflow.service" ~/.config/systemd/user/
    ln -sf "$SVC/deploy/local/textureflow-ctl" ~/.local/bin/textureflow-ctl
    systemctl --user daemon-reload
    systemctl --user enable --now textureflow
    loginctl show-user "$USER" -p Linger | grep -q yes || echo "!! run once: sudo loginctl enable-linger $USER"
    echo "started; logs: journalctl --user -u textureflow -f" ;;
  sync)
    while systemctl --user -q is-active textureflow && ! health | grep -q '"busy": false'; do
      echo "a job is running; waiting 30 s"; sleep 30
    done
    git -C "$SVC" pull -q --ff-only
    cp "$SVC/deploy/local/textureflow.service" ~/.config/systemd/user/ && systemctl --user daemon-reload
    ln -sf "$SVC/deploy/local/textureflow-ctl" ~/.local/bin/textureflow-ctl
    systemctl --user restart textureflow
    echo "now at $(git -C "$SVC" log --oneline -1)" ;;
  token) grep -E '^TFLAB_TOKEN=' "$ENVF" | cut -d= -f2 ;;
  *) echo "usage: $0 [install|sync|token]"; exit 2 ;;
esac

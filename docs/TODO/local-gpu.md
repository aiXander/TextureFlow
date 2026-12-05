# Local GPU backend: TextureFlow on Xander's Ubuntu desktop (RTX 3090)

**Status (2026-10-24): built, installed and hooked up** — env, weights, CLI, VRAM fit, the job server WZRD calls with
`backend="local"` (a systemd service since 2026-10-24, owning the desktop's queue; WZRD's `.env` has its URL / token). How it all works: [../reference/local-gpu.md](../reference/local-gpu.md). Xander now works on the
desktop directly and keeps it in sync by hand.

## Open — pick up here

1. **Service clone on branch `local-server` (2026-10-24).** The queue / worker-lifecycle server commits touch `tflab/`,
   so pushing them to `main` redeploys Modal (Xander's go-ahead). Once `main` carries them:
   `git -C ~/textureflow-service checkout main && ~/textureflow-service/deploy/local/install.sh sync`, then delete the
   `local-server` branch on origin. Lab batches only yield to `gpu.want` once relaunched from a snapshot that has the
   new `tools/local_batch.py` (a running `explore02_src` snapshot predates it).
2. **Lab on the desktop (phase 6, wanted):** a local backend for `lab.py::run` / `ab` against an `RTX-3090` baseline
   slot (`baselines/<name>/RTX-3090/`, never mixed with Modal's). `tflab/local.py run` already renders any case; what's
   missing is `ab`'s baseline store + sheet. Optional: a local frozen reference tree for `parity` (Ampere needs no patch).
3. **Optional, skipped by Xander 2026-10-22** ("overly careful checks"): self-determinism (same seed twice → identical
   first pass), a pixel check of the `cn_once` per-window fallback, all 14 `PARITY_FULL` cases through the API, a
   reboot test. The auto-updater (timer: drain, smoke, rollback to last-good) is also skipped: `install.sh sync`
   instead.
4. **Memory cuts** (VRAM + host RAM, pixel-neutral first): sprint plan [memory-cuts.md](memory-cuts.md). Blocks
   `stress_max` on this box (its RIFE + encode tail would hold ≈ 100 GB of host RAM).
5. Candidate speedup, local only: the encode is 87 s of the 409 s HD bench on the CPU (libx264); NVENC would change
   pixels, so it's an `ab` experiment.

## Don't

- Don't copy the render logic for local. There is one `tflab/service.py`; `contract.py` stays the only arg contract.
- Don't change the torch stack for local unless the driver forces it; never touch the Modal image's heavy layers for it.
- Don't chase pixel parity between the 3090 and Modal (SSIM ≈ 0.8 across GPU types is normal), and never save local
  renders into Modal `ab` baselines.
- Don't render more than one job at a time or auto-retry a failed job. The server's queue is the desktop's one queue:
  every client (WZRD's hub included) submits into it, reads it (`/v1/queue`) and reorders it (`/v1/queue/order`); a
  client may hold jobs only while the server is unreachable (WZRD's render-queue plan, Q1). Don't build another.
- Don't route automatically or fall back between backends: the caller picks, Modal is the default.
- Don't change a v1 endpoint, field, status code or meaning (WZRD is built against it); a change is a `/v2`.
  Additions (optional parts, fields, values, routes) are fine and marked in the reference doc's contract table.
- Don't restart the service mid-render (`install.sh sync` waits), expose it beyond Tailscale, or run it without a token.
- Don't write to `textureflow-models` (a read-only pull is fine), don't change `TEXTUREFLOW_APP`.

## Decisions (Xander, 2026-10-21/22)

- **Routing:** the backend is chosen explicitly per call; Modal is the default. No `auto`, no fallback.
- **Network:** same Tailscale tailnet as the Mac. The desktop may be off: WZRD's health check fails in ≈ 2 s with a
  clear "unreachable", no Wake-on-LAN. Keep every lab entrypoint defaulting to Modal in code, but agents prefer
  the desktop GPU when it's free (CLAUDE.md, blast radius; Xander 2026-10-22).
- **Scope of local renders:** anything Modal can render, incl. draft → finish.
- **VRAM budget:** 23.5 GB; the model manager's default (budget 24.0, headroom 8) stays.
- **Retention:** no backend keeps renders past 24 h; Xander downloads the keepers.
- **Updates:** by hand (`install.sh sync`), no updater.

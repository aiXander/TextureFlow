"""Draft bundles: what a render keeps so a later `finish_from=<request_id>` can finish it without sampling again.

Every native render saves one bundle per request id (`Renderer(draft_dir=...)`; production: the outputs volume at
`/outputs/drafts/<request_id>/`), whether it was a `draft` or a full render, so any render of the last `TTL_H`
hours can be finished, or finished again with other upscale settings. One self-describing folder:

    <request_id>/
      meta.json            schema, request id, created / expires (UTC), spec version, code commit, app,
                           the resolved args (`params`, seed included), the first pass's size, file index
      latent.safetensors   the sampled first-pass latent, unscaled, fp32 (frames × 4 × h/8 × w/8; ≈ 4 MB for 6 s
                           at 768×432): bit-exact, so a finish decodes the first pass the full render decoded
      inputs/              the staged media the finish's steps 2–4 read again (style images, control input)
      previews/            control_signal_preview + mapping_motion_preview mp4s (a finish returns these as is)

Not saved, recomputed by the finish: the style images' 1024² tensors and the style masks (deterministic, ≈ 1 s;
masks are ≈ 200 MB at 6 styles), the IP-Adapter embeddings (milliseconds). `meta.json` is written last: a folder
without it is a half-written bundle (the sweep removes it after TTL_H).

Retention: everything a backend keeps lives `TTL_H` (24 h), the renders' own outputs too (`sweep_outputs`); keepers
are downloaded by the client (WZRD's media library).

A finish takes the draft's resolved args and lets the caller change only `FINISH_ARGS`, and only so far as the
first pass stays the same size (`contract.first_pass_size`, the one place that decides it). Anything else sent
with a different value is a `ValueError` naming it. A bundle from another code commit or spec version finishes
with a warning (the latent is still exactly what that render sampled; a changed finish stage is what a re-finish
is for); a different `SCHEMA` is refused.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

SCHEMA = 1
# How long a backend keeps anything it rendered: draft bundles and the renders' own outputs alike (Xander, 2026-10-22:
# "the modal volume should never keep renders forever … make these all auto-clear after 24h"; he downloads keepers)
TTL_H = 24.0
# Args a finish may set freshly: they only act after the first pass (11b auto levels, 12 latent pass, 13 ESRGAN +
# stretch, 14 RIFE, 15 encode). The size args are checked: the first pass's size must not move.
FINISH_ARGS = ("use_upscale", "upscale_resolution", "upscale_esrgan", "output_width", "output_height", "density",
               "auto_levels", "output_codec", "rife_multiplier")
PREVIEWS = ("control_signal_preview", "mapping_motion_preview")
_FMT = "%Y-%m-%dT%H:%M:%SZ"


def _iso(t: float) -> str:
    return time.strftime(_FMT, time.gmtime(t))


def save(root: str | Path, rid: str, *, latent, params: dict, media: dict, previews: dict, first_pass_size,
         spec_version: str, git_sha: str, app: str, stage: str, now: float | None = None) -> dict:
    """Write `<root>/<rid>/` (module docstring). `media`: `contract.stage_media`'s local paths; `previews`:
    {name: mp4 path}. Returns {"id", "expires_at", "bytes"} for the response's `info.draft`."""
    from safetensors.torch import save_file

    now = time.time() if now is None else now
    d = Path(root) / rid
    shutil.rmtree(d, ignore_errors=True)
    (d / "inputs").mkdir(parents=True)
    (d / "previews").mkdir()
    save_file({"latent": latent.contiguous()}, str(d / "latent.safetensors"), metadata={"request_id": rid})

    def keep(src: str | None, sub: str) -> str | None:
        if not src:
            return None
        dst = d / sub / Path(src).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return str(dst.relative_to(d))

    index = {"images": [keep(p, f"inputs/images/{i:02d}") for i, p in enumerate(media["images"])],
             "control_input": keep(media.get("control_input"), "inputs/control_input")}
    shown = {name: keep(str(previews[name]), "previews") for name in PREVIEWS}
    meta = {"schema": SCHEMA, "request_id": rid, "created_at": _iso(now), "expires_at": _iso(now + TTL_H * 3600),
            "expires_epoch": round(now + TTL_H * 3600, 3), "spec_version": spec_version, "git_sha": git_sha,
            "app": app, "stage": stage, "params": params, "first_pass_size": list(first_pass_size),
            "latent": {"file": "latent.safetensors", "shape": list(latent.shape), "dtype": str(latent.dtype)},
            "media": index, "previews": shown}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    return {"id": rid, "expires_at": meta["expires_at"], "bytes": size}


class Bundle:
    """A loaded draft: `meta`, `dir`, and the local paths a finish passes to the pipeline."""

    def __init__(self, d: Path, meta: dict):
        self.dir, self.meta = d, meta

    @property
    def media(self) -> dict:
        """`texture_flow`'s media kwargs from the bundle (no diffusion mask: a finish doesn't sample step 5)."""
        m = self.meta["media"]
        return {"images": [str(self.dir / p) for p in m["images"]],
                "control_input": str(self.dir / m["control_input"]) if m["control_input"] else None,
                "diffusion_mask": None}

    def resume(self, device=None) -> dict:
        """`texture_flow(resume=...)`: the latent + the preview mp4s."""
        from safetensors.torch import load_file

        latent = load_file(str(self.dir / self.meta["latent"]["file"]))["latent"]
        return {"latent": latent if device is None else latent.to(device),
                "previews": {k: str(self.dir / p) for k, p in self.meta["previews"].items()}}

    def info(self) -> dict:
        return {"id": self.meta["request_id"], "expires_at": self.meta["expires_at"]}


def load(root: str | Path | None, rid: str, now: float | None = None) -> Bundle:
    """The bundle of render `rid`; `ValueError` (the caller's mistake, before any GPU work) when this backend keeps
    no drafts, it is unknown or expired, or its schema is not this code's."""
    if not root:
        raise ValueError("finish_from: this backend keeps no drafts")
    if not rid or "/" in rid or rid.startswith("."):
        raise ValueError(f"finish_from: {rid!r} is not a request id")
    d = Path(root) / rid
    if not (d / "meta.json").exists():
        raise ValueError(f"finish_from: no draft {rid!r} (drafts are kept {TTL_H:g} h, on the backend that rendered "
                         "them)")
    meta = json.loads((d / "meta.json").read_text())
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"finish_from: draft {rid!r} has bundle schema {meta.get('schema')}, this server reads "
                         f"{SCHEMA}; render it again")
    if (time.time() if now is None else now) > meta["expires_epoch"]:
        raise ValueError(f"finish_from: draft {rid!r} expired at {meta['expires_at']}")
    return Bundle(d, meta)


def finish_args(bundle: Bundle, args: dict) -> tuple[dict, dict]:
    """The args a finish resolves: the draft's resolved args, `draft` off, `finish_from` kept, and the caller's
    `FINISH_ARGS` on top. Raises `ValueError` naming every other arg sent with a different value. Also returns the
    `files` stand-in `contract.resolve_args` checks media refs against (the bundle has the media itself)."""
    params = bundle.meta["params"]
    out = {**params, "draft": False, "finish_from": bundle.meta["request_id"]}
    clash = []
    for k, v in args.items():
        if k == "finish_from":
            continue
        if k in FINISH_ARGS:
            out[k] = v
        elif k == "draft":
            if v:
                clash.append("draft (a finish is never a draft)")
        elif v is not None and params.get(k) != v:
            clash.append(f"{k} ({v!r}; the draft rendered {params.get(k)!r})")
    if clash:
        raise ValueError("Invalid TextureFlow args:\n  - finish_from: these args shape the first pass, which a finish "
                         f"reuses from its draft; leave them out or send the draft's values: {', '.join(clash)}")
    refs = [*params.get("images", []), params.get("control_input"), params.get("diffusion_mask")]
    return out, {r: b"" for r in refs if isinstance(r, str) and not r.startswith(("http://", "https://"))}


def check_first_pass(bundle: Bundle, values: dict) -> None:
    """The finish's resolved args must give the draft's first-pass size (`contract.first_pass_size`)."""
    from tflab.contract import first_pass_size

    got, want = list(first_pass_size(**values)), bundle.meta["first_pass_size"]
    if got != want:
        raise ValueError(f"Invalid TextureFlow args:\n  - finish_from: these args would generate a {got[0]}x{got[1]} "
                         f"first pass, but the draft's is {want[0]}x{want[1]}: a finish can change the upscale and "
                         "output settings only as long as the first pass keeps its size (keep use_upscale, the "
                         "output's aspect ratio and density as drafted)")


def warnings(bundle: Bundle, spec_version: str, git_sha: str) -> list[str]:
    """Why this finish may not match a fresh full render exactly (it proceeds anyway)."""
    m, out = bundle.meta, []
    if m.get("spec_version") != spec_version:
        out.append(f"draft rendered under spec {m.get('spec_version')}, finishing under {spec_version}")
    if m.get("git_sha") and git_sha and m["git_sha"] != git_sha:
        out.append(f"draft rendered by commit {m['git_sha'][:12]}, finishing with {git_sha[:12]}")
    return out


def sweep(root: str | Path, now: float | None = None, dry_run: bool = False) -> list[str]:
    """Delete every bundle under `root` past its expiry (and half-written ones older than TTL_H). Returns the
    removed request ids. Production: the hourly `deploy.py::sweep_outputs`; a local backend: `Renderer(sweep_drafts=
    True)`."""
    now = time.time() if now is None else now
    root, gone = Path(root), []
    if not root.is_dir():
        return gone
    for d in root.iterdir():
        if not d.is_dir():
            continue
        try:
            expires = json.loads((d / "meta.json").read_text())["expires_epoch"]
        except (OSError, ValueError, KeyError):
            expires = d.stat().st_mtime + TTL_H * 3600
        if now > expires:
            if not dry_run:
                shutil.rmtree(d, ignore_errors=True)
            gone.append(d.name)
    return sorted(gone)


def sweep_outputs(root: str | Path, now: float | None = None, skip: tuple[str, ...] = ("drafts",),
                  dry_run: bool = False) -> list[str]:
    """Delete every entry directly under `root` (a render's output folder, or a stray file) whose newest file is
    older than TTL_H, except `skip` (the drafts folder: `sweep` handles it by each bundle's own expiry). Returns the
    removed names. Production: `/outputs/<request_id>/` (mp4s + params.json, also the fallback app's)."""
    now = time.time() if now is None else now
    root, gone = Path(root), []
    if not root.is_dir():
        return gone
    for e in root.iterdir():
        if e.name in skip:
            continue
        files = [e] if e.is_file() else [p for p in e.rglob("*") if p.is_file()] or [e]
        if now - max(p.stat().st_mtime for p in files) > TTL_H * 3600:
            if not dry_run:
                shutil.rmtree(e, ignore_errors=True) if e.is_dir() else e.unlink(missing_ok=True)
            gone.append(e.name)
    return sorted(gone)

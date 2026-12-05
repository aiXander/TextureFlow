# Sprint: cut VRAM and host-RAM use (pixel-neutral first)

**Status (2026-10-22): audit only, nothing implemented.** A read-only code audit (no renders) found where a render
holds memory it no longer needs, mostly whole-clip copies in fp32. Why it matters: on the RTX 3090 desktop
([../reference/local-gpu.md](../reference/local-gpu.md)) the `stress_max` case (`tflab/cases.py`) can't finish: the
GPU now gets through, but RIFE + encode would hold ≈ 100 GB on a 31 GB host. Production (Modal, 96 GB card) benefits
too: smaller containers and room for bigger renders. Line numbers below are approximate (2026-10-22, `main` at
`2d47a5b`); re-locate before editing.

## Rules for this sprint

- **Neutral = `first_pass_video` pixel-identical** in `lab.py::parity --only q1` (one render, rule 9). Run it after each
  group (host RAM, then VRAM); `--only q2` too if you touch style masks / >3 styles. Freeing earlier, chunking, moving to
  CPU, `del`, views instead of clones, and **uint8 storage of values that are already quantised** are neutral
  (`uint8.float()/255` restores the exact fp32 bits). `output_video` is RIFE-noisy (SSIM ≈ 0.97 is noise).
- **fp16/bf16 compute where it is fp32 today changes pixels** → an `ab` experiment, not this sprint (CLIP-H, the depth
  detector, RIFE). The old SD1.5 look must not move.
- **VAE chunking trap:** `native/vae.py::_auto_batch` sizes decode chunks from free VRAM (≈ 4.35 GB per frame at
  1328×752), so any VRAM fix can move late frames by a few LSB ("differs from frame N on", CLAUDE.md debugging
  priors). On q1 the clip is probably one chunk either way. If parity shows that pattern, pinning the VAE batch size
  makes the fixes exactly neutral but needs one `ab --save` re-baseline: ask Xander first.
- Measure before/after on the desktop: `$TFLAB_STATE/venv/bin/python tools/vram_fit.py --only stress` (≈ 30+ min; the
  job server must be stopped, it holds the GPU lock) and `/usr/bin/time -v` for host-RAM peak. Record in
  `docs/reference/local-gpu.md` (its measured table) and benchmarks.md.

## Sizes at `stress_max` (verified from the code)

192 first-pass frames at 1328×752 (24 s × 8 fps; `shape.png` is one frame looped to 192); latent pass 1536×864; ESRGAN
→ 3072×1728, then lanczos → 1920×1080; RIFE ×4 on 193 looped frames → 768 frames. One fp32 RGB frame: 12 MB at
1328×752, 16 MB at 1536×864, 64 MB at 3072×1728, 25 MB at 1920×1080.

## Host RAM (do first: this is what blocks `stress_max`)

| # | Where | Held | Size | Fix | LOC |
|---|---|---|---|---|---|
| H1 | `leaf.py` ≈ 820–848 (RIFE), `pipeline.py` ≈ 854–860, `leaf.py` ≈ 927 (encode) | RIFE's 576 in-between frames as an fp32 list (14.3 GB) → `torch.cat` to 769 frames (19.1 GB) → `final = smooth[...].clone()` (19.1 GB more, `smooth` alive to the end) → the encode's float32 temp + `np.clip` copy (≈ 2 × 19 GB) + uint8 + `.tobytes()` (2 × 4.8 GB) | **≈ 90 GB** | write frames into one preallocated **uint8** tensor, quantised with the encode's own formula (`clip(x·255+0.5)`), so the encode's bytes are identical; slice as a view, no clone; stream into ffmpeg's stdin per chunk | ~40 |
| H2 | `leaf.py` ≈ 652–666, `pipeline.py` ≈ 845–850 (ESRGAN) | ESRGAN's output list + `torch.cat` at 3072×1728 fp32 | **24.5 GB** | ESRGAN then the lanczos resize per batch; lanczos already rounds through uint8, so keep the 1920×1080 result as uint8 (1.2 GB) | ~15 |
| H3 | `texture_flow` locals, alive until it returns | `motion_source` + `motion_map` (4.6 GB, last used ≈ l.604) · `mask_frames` (2.3 GB, only channel 0 used ≈ l.624) · `big` (3.1 GB, dead once the latent pass has encoded it) · the hint looped to 192 frames (2.3 GB, one distinct frame) · mask slots 7–8 (1.5 GB, zeros, `leaf.py` ≈ 460) · the 6 style masks in fp32 (fp16 saves 2.3 GB; the GPU only ever gets fp16) | **≈ 16 GB** | `del` after last use; keep the single hint frame and index it; one shared zeros tensor; masks stored fp16 | ~20 |
| H4 | `native/vae.py` ≈ 221, `leaf.py` ≈ 118–119 | `torch.cat` / `torch.stack` of a chunk list doubles the clip for a moment | 2–6 GB | preallocate the output and fill it | ~10 |

With H1–H3 the render's tail should fit in ≈ 10 GB.

## VRAM

| # | Where | Size | Fix | LOC |
|---|---|---|---|---|
| G1 | `native/sampling.py` ≈ 375–399, the `cn_once` residual store (ControlNet run once per frame per step, results kept) | 9.9 GB (≈ 51 MB / frame at 1 MP) | compute the 16-frame chunks lazily, free each after the last window that uses it (≈ 3–4 chunks live, ≈ 3 GB); `cn_once` then stays on (it's a speedup) instead of hitting the `_store_fits` fallback added in `77e851a`. Same chunk calls and batch shapes, so neutral | ~40 |
| G2 | `native/render.py` ≈ 274, IP-Adapter slot masks in `st.attn.slots` | 6 × 383 MB fp16 = **2.3 GB**, on the resident Stack, **never freed**: through decode, ESRGAN, RIFE and into the next render | (a) clear the slots after each `sample()` (2 lines); (b) keep them on the CPU (pinned) and upload one window's 16 frames per window | 2 / ~20 |
| G3 | `native/ipadapter.py` ≈ 132, CLIP-ViT-H | `model.float()` stores weights that are fp16-rounded as fp32: 2.5 GB, 1.3 GB wasted | store fp16, upcast per op (ComfyUI's manual_cast; fp16→fp32 is exact). Also: the 6 style embeds are computed twice per render, cache them | ~25 |
| G4 | `tflab/manager.py`: models resident after their last use in the job | DepthAnythingV2-L fp32 1.34 GB (only step 8, the preprocessor) · ControlNet 0.72 GB (unused in the latent pass) · CLIP text encoder fp32 0.49 GB | offload to CPU after last use when the next stage needs room ("needed by this job" currently means never evicted) | ~30 |
| G5 | `pipeline.py` ≈ 395–403, `stretch_levels` (step 11b auto levels) | whole clip on the GPU twice, 4.6 GB transient | process in frame chunks; gather the quantile subsample per chunk in the same order (so the quantiles are identical) | ~10 |
| G6 | `leaf.py` ≈ 424–428, `kmeans_masks` | `image` (2.3 GB) alive next to `lab` through the chunk loop | `del image` once `lab` is built | 1 |
| G7 | `native/attention.py` ≈ 265, `_slot_mask` | `.repeat(1,1,channels)` builds a 160 MB tensor per slot per call; under NAG twice per slot per layer | broadcast `(b, seq, 1)`, cache per window and resolution; also faster | ~10 |

**Peaks today:** the VRAM peak is first-pass sampling. At that point ≈ 9 GB of models are loaded (UNet 1.7, motion 0.9,
CLIP-H 2.5, ControlNet 0.7, Depth 1.3, text 0.5, VAE, IP-Adapter), plus 2.3 GB of slot masks, plus the 9.9 GB
`cn_once` store, plus one window's activations: ≈ 21 GB before activations. After G1–G4 it would be ≈ 10 GB plus
activations. The host-RAM peak is RIFE + encode (above). The manager's budget and eviction logic itself is fine: no
duplicate weights, and the ESRGAN fp32 copy stays on the CPU.

## Order

1. H1 + H2 + H3 (+ H4) → `parity --only q1`, then the stress run on the desktop: it should now finish. Commit.
2. G1 + G2a + G6 → `parity --only q1` (+ `--only q2`). Commit.
3. G3, G4, G5, G7 if still worth it. Commit.
4. Doc pass: measured before/after into `docs/reference/local-gpu.md` + benchmarks.md, the `cn_once` note in
   native.md, then retire this file to `docs/finished/`.

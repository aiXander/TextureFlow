# Next steps (Xander's list, updated 2026-10-22)

**Production = spec 2.3.0** (lab `6da2cff`, CI-deployed 2026-10-22): the native denoiser (no ComfyUI), batch 1–2c
defaults, auto levels, 32 fps, exact output size + density, NAG guidance, window tiling + blending, loop noise, text
prompt, IP weight types, style fields (soft borders, tokens blend, crossfade + hold, per-region paths, flow_noise) and
draft → pick → finish (outputs on the volume expire after 24 h). WZRD's tool, Studio and skills follow it (WZRD
`1543229` / `d65f7d4` / `1528d4a` / `d049756`, spec snapshot v2.3.0). Every candidate's status:
[../research/00-overview.md](../research/00-overview.md). Each finished track gets its numbers into `docs/reference/`
and shrinks to a pointer here.

## Open, by plan

- [draft-pick-finish.md](draft-pick-finish.md): live; open = one real draft → Upscale in the running Studio (restart
  WZRD's hub first: it caches `spec()` at start), and "Re-finish" of a full render in the Studio UI.
- [style-fields.md](style-fields.md): live; open = the CLIP-space crossfade blend needs a test on very different
  style pairs.
- [text-prompt.md](text-prompt.md): arg `prompt` live, its 4-render look check never run (Xander's call).
- [trainable-graph.md](trainable-graph.md): ComfyUI exit phase 4 (gradients through one 16-frame window); Xander
  builds it next. Plan of the whole exit: [comfyui-exit.md](comfyui-exit.md) (phases 0–3 done).
- [local-gpu.md](local-gpu.md): the RTX 3090 desktop backend, built 2026-10-22 (env, weights, CLI, the job server WZRD
  calls with `backend="local"`: [../reference/local-gpu.md](../reference/local-gpu.md)); open: WZRD env hookup, lab
  `ab` on the desktop.
- [memory-cuts.md](memory-cuts.md): sprint, not started: ≈ 130 lines of pixel-neutral VRAM / host-RAM cuts (whole-clip
  fp32 copies in RIFE / ESRGAN / encode, the `cn_once` store, IP-Adapter masks never freed); gated by `parity --only q1`.
- [experiment-batch-3.md](experiment-batch-3.md): deferred by Xander 2026-10-21 (darkness LoRAs, QR Code Monster,
  per-region motion; ≈ $2).
- [research-roadmap.md](research-roadmap.md): the sweep + joint finetuning (eval harness E0, profiling E1); deferred
  ("later, not now").
- Unbuilt ideas (beat-length loops, region mattes output, whole-surface render, light budget, tileable textures,
  torch.compile, loop bridges, …): `docs/research/pipeline-ideas.html`.
- Optional leftovers: NVENC for the encode stage (≈ 10 s of the HD case); GPU bench L4 re-run, warm-container
  numbers, B200 at HD ([benchmarks.md](../reference/benchmarks.md)).

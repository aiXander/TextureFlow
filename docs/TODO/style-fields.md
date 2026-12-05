# Sprint: style fields (soft borders, blending in conditioning space, style crossfades over time)

**Status (2026-10-22):** shipped as args in two steps, both rated by Xander. Spec **2.1.0** (deployed): `style_softness`
0.2 + `style_blend` tokens by default, `mapping_mode: crossfade`. Spec **2.3.0** (deployed
2026-10-22, lab `6da2cff`): `mapping_mode: flow_noise`, `style_paths`, `style_hold` 0.5 (batch `20261022-fields`, 20 renders, $0.45;
its `release` group proves each arg pixel-identical to the knob render Xander rated). How it all works:
[native.md](../reference/native.md) "Style fields". Only the open questions below remain.

Origin: Xander, 2026-10-22: "smooth transitions in IP-adapter conditioning space between the style image regions",
plus whole-frame A → 50/50 → B over time. Idea E5 in `docs/research/pipeline-ideas.html`.

## Open

1. **CLIP-space blend (exp `style_path_blend: "clip"`): undecided.** Xander: "looks ok, but don't see a huge
   difference … need more diverse style interpolations to verify what this really does." Next: a small batch of
   crossfades between *very* different style pairs (e.g. crowd ↔ clover, foam ↔ lava, a photo ↔ a flat pattern),
   tokens vs clip, judged at the 50/50 frames (≈ 6 renders, < $0.2).
2. **Not built:** fields advected along the control clip's optical flow (only if flow_noise gets used a lot).

## Decided (2026-10-22, Xander's ratings of `20261022-fields`)

- flow_noise 3/5 at softness 0.1 (1/5 at 0.3) vs the control's 4: "very different aesthetic … more hit and miss" →
  an option (`mapping_mode`), not a default. edge_grow 1–2/5 → stays a lab knob.
- Per-region paths: "very cool … very creative. Shouldn't be default, but def be part of the options" → arg.
- Crossfade hold 0.5 rated 3 vs 2 (hold 0) and 1 (0.8) → `style_hold` default 0.5. This also answers the "the
  crossfade look lags its weights" question in practice: holding each style makes the switch land.
- Tokens vs attention at HD: "very very similar, impossible almost to distinguish" → tokens stays the default.

## Cross-cutting

- Every new knob goes in `tflab/exp.py::KNOBS` **and** `pipeline.NATIVE_KNOBS` (a knob missing from the latter routes
  the render to the ComfyUI path, which raises).
- Spec rule 8 + rule 10 (CLAUDE.md): new args are additive (minor bump), descriptions say what changes visually,
  WZRD's skill follows in the same task.

# Small task: an optional global text prompt (arg `prompt`)

**Status:** code done 2026-10-22, **unrendered** (Xander: no test renders for now). Origin: idea E4 in
`docs/research/pipeline-ideas.html` (only its global part; per-region prompts stay an idea). Xander: "prompts are hit
or miss and can have strong influence on top of the pure ip-adapter guidance. In my tests, I typically preferred empty
positive prompts."

## Open

1. **Gate:** with `prompt=""` renders are pixel-identical: `lab.py::ab --only q1` first pass identical (≈ 28 s).
2. **Show Xander:** three q1 renders with prompts of rising strength next to the empty prompt at the same seed
   (`ab --only q1` with the arg in the case, or a 4-render batch, under $0.3). Material / mood prompts ("molten
   glass", "bioluminescent", "dark background"), not scenes.
3. **WZRD side (not this repo):** the WZRD textureflow skill should repeat the "use sparingly, compare against an
   empty prompt" advice where agents choose args.

## Shipped

Spec arg `prompt` (folded into spec 2.0.0, which wasn't released yet), the positive conditioning of both passes on
both paths (native `render._denoiser`; ComfyUI path's `CLIPTextEncode`). The negative prompt stays fixed. Traps (one
77-token chunk, no `(word:1.2)` weighting): [native.md](../reference/native.md) "Traps"; under NAG the prompt sits in
the positive context Z⁺ and is amplified with a bounded step ([native.md](../reference/native.md) "Guidance: NAG").

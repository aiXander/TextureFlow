# Aesthetics: what Xander finds beautiful in TextureFlow renders (compounding log)

Read this **before choosing settings, style images or drives for any render Xander will look at**, and append to it
whenever he reacts to renders (add the verdict + what it teaches; correct a rule he contradicts; date every entry).
These are his judgements, not an agent's: an agent's critique (a subagent's 1–5 score, a "black share" stat) has
repeatedly disagreed with his eye, so his verdicts overrule them.

## Rules (current, highest-confidence first)

1. **Texture richness and material coherence beat everything.** The winners read as *one* convincing material (or
   two that belong together) flowing through a structure, with fine detail everywhere in the frame. Losers read as
   a collage, as mush, or as a literal photo. "Slop" = generic AI look: muddy blends, random objects, smeared
   detail, literal subject matter leaking in (a person from a style photo, a landscape horizon, a museum wall).
2. **Few style images that belong together: 1–2, at most 3.** Mashing 4–6 different styles into one video makes the
   texture "all over the place". Pick styles that share a palette or material family (two psychedelic liquids; two
   painterly skies; three minerals). More styles only where regions are the point *and* they're kin.
3. **ControlNet strength low enough to keep texture: ~0.35–0.5.** Higher strength flattens detail and texture
   richness; the drive should be *felt* (rhythm, flow direction, structure) not *drawn*. Hard binary drives (rings,
   stripes at 0.5) come out literal → soften the drive (blur) and/or lower strength.
4. **Decent render settings, always:** ≥ 10 first-pass steps (prefer 12), first-pass min(w, h) > 448 (e.g. 896×512
   or 832×480 at 16:9). 768×432 at 10 steps looked under-cooked. Upscale stays off for exploration (the first pass
   sets the look).
5. **Style images must be pure texture/material, frame-filling, no subject:** no people, no horizon/landscape, no
   object on a white or grey studio backdrop (the backdrop comes through), no text. Scene photos leak literally.
6. **Structural rhyme (hypothesis from his top pick, 2026-10-23): pick a drive whose line structure matches the style
   material's own structure.** Topographic contour lines + agate (a banded mineral) = "probably the coolest render
   yet": the model reads the drive as the material's own banding, so texture stays rich and the motion looks
   physical. Being tested: contours ↔ other banded materials, cell walls ↔ cells / cracked surfaces, flow lines ↔
   feathers / hair.

## What drives worked (Xander's picks, explore02 round 1–3, 2026-10-23)

| Render (results/explore02/…) | Styles | Drive | Why it works (agent's reading of his pick) |
|---|---|---|---|
| `10_shader/interference_liquidlight` | liquid light show + tie-dye spiral (both psychedelic liquids) | 3 moving wave sources' interference, soft luminance, `none` @ 0.45 | kin styles, soft drive gives flowing radial rhythm, rich detail everywhere |
| `11_edges/flowlines_vangogh_turner` | Van Gogh sky + Turner sky (both painterly skies) | curl-flow streak lines, LineArt @ 0.5 | brushstroke flow follows the line field: painterly motion, one coherent world |
| `07_light_lines/orbit_mycena_jelly` | glowing mushrooms + jellyfish on black | orbiting dots, `none` @ 0.55 | particles become glowing organisms on black |
| **`20_refined/contours_agate`** (top pick) | agate slice on black + polished agate (896×512, 12 steps) | topographic isolines of a warped moving noise field, Scribble @ 0.4 | glowing banded geodes morphing; the drive's lines become agate bands (rule 6) |
| `06_mineral/polygon_minerals_depth` | agate + malachite + bismuth (one mineral family) | nested counter-rotating polygons, Depth @ 0.55 | mineral rosette, kin materials, depth gives sculpted relief |

(A subagent had scored the polygon render 2.5/5 "muddy"; Xander picked it. Trust his picks over agent scores.)

**Everything else from rounds 1–3 he found "terrible"**, including the ones an agent liked for projection (e.g. the
beat-pulse nebula, blob-mask islands): treat "lots of black" as secondary to texture quality.

## Open questions to test next

- Do the procedural drive families (`tools/make_drive.py`: interference, flowlines, contours, plasma, kaleido, SDF
  depth scenes) hold up at the corrected settings with 1–2 kin styles and strength ≤ 0.5?
- Lab-only checkpoints (ToonYou, DreamShaper 8, ReV Animated via exp `base_model`) vs juggernaut, on a winning recipe.

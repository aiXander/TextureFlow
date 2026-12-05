# Sprint: draft, pick, finish

**Status:** built and **deployed** (2026-10-22, spec 2.2.0; production now 2.3.0). Open: an end-to-end check of the
WZRD side in the running Studio, and two of Xander's calls (end of file). How it works now:
[pipeline.md](../reference/pipeline.md) "Draft and finish" (the two stages), [deploy.md](../reference/deploy.md)
"Draft bundles" (storage, expiry, response fields), `tflab/drafts.py` (the bundle).

## Open

1. **Released** 2026-10-22 (lab `6da2cff`). Post-deploy `deploy.py::draft_check`: draft and finish on two
   containers, first pass pixel-identical, unknown id refused, sweep dry run 238 old folders (the hourly cron
   removes them).
2. **WZRD side: built, unit-tested only** (WZRD `d65f7d4`). Records keep `request_id` + stage + draft
   expiry, files are `texture_flow_<request_id>.mp4`, `texture_flow(finish_from=…)` needs no images and routes to the
   draft's backend, Studio has **Upscale · N h** on drafts, the Draft toggle sends the final's args + `draft: true`
   on 2.2.0 specs; skills `textureflow` + `run-sheet` updated. How it works: WZRD `docs/reference/textureflow.md`.
   **Open:** one real draft → Upscale in the running Studio (the hub caches `spec()` at start:
   restart it); "Re-finish" of a full render exists in the tool, not in the UI; WZRD's fallback spec snapshot is
   v2.3.0 since WZRD `d049756`.
3. **Local backend:** the bundle code is plain files (`pathlib` + `safetensors`), so any disk works; only
   `deploy.py` adds Modal's volume reload / commit and the cron. The desktop job server's worker
   ([../reference/local-gpu.md](../reference/local-gpu.md)) passes `Renderer(draft_dir=$TFLAB_STATE/drafts, sweep_drafts=True)` (sweeps at boot and
   before each render: no cron on a desktop). Proven on plain disk so far: the lab gate (container-local `/tmp`)
   and a CPU boot + sweep test; on the 3090 through the job server (2026-10-22) a draft rendered and saved its bundle, and a finish loaded it and checked
   its args; a full successful local finish (same first-pass size) is still untested. A finish is a
   normal v1 `POST /v1/render` with `args = {"finish_from": "<request_id>"}` and no files: v1 needs no change.
4. **Not built (additive later):** finishing a draft on the *other* backend (Modal draft → local finish). The
   bundle is one self-contained folder, so an export (bundle as a tar in the response) + import (`files` key) is
   purely additive; skipped because every render would ship its bundle home although most drafts are never
   finished, and v1's file endpoint only serves the four mp4 names.

## Decisions (2026-10-22, with why)

| Question | Decision | Why |
|---|---|---|
| One id end to end | The server's **`request_id`** (`tf-YYYYmmdd-HHMMSS-<hex6>`, already top-level in every response, also in the local server's result) is the key a finish takes (`finish_from`). WZRD stores it in the render record and puts it in the output filename (WZRD `d65f7d4`). | It exists on every backend, sorts by time, and the server is the one that holds the bundle. The server can't name WZRD's files, so `outputs[*].filename` stays as is (contract). |
| Bundle format | One folder per render: `meta.json` (schema, ids, created / expires UTC, spec version, commit, resolved args incl. seed, first-pass size, file index), `latent.safetensors` (the first-pass latent, **fp32**), `inputs/` (staged style images + control input), `previews/` (the two preview mp4s). Masks, 1024² style tensors and IP-Adapter embeddings are recomputed (≈ 1 s; masks would be ≈ 200 MB). | fp32 keeps the finish bit-exact with a full render (fp16 would move the decoded first pass); at ≈ 4 MB per 6 s draft it costs nothing. Inputs in the bundle make a finish a one-string request (`{"finish_from": id}`, no files). |
| Older bundle | Different `schema` → refused. Different commit or spec version → finishes, with `info.finish_warnings`. | The latent is exactly what that render sampled; a changed finish stage (e.g. a new upscaler) is what a re-finish is for, and refusing would kill every pending draft at each deploy (show days). |
| Storage + expiry | **Outputs volume** `textureflow-outputs` at `/outputs/drafts/<request_id>/`, **24 h** (`drafts.TTL_H`); an hourly cron `deploy.py::sweep_outputs` deletes expired ones (and every render's own outputs after 24 h too: Xander, "the modal volume should never keep renders forever"), and a finish refuses an expired bundle even before the sweep. | Volumes are $0.09/GiB-month with the first 1 TiB free (modal.com/pricing, 2026-10-22): drafts never cost money. The stateless option (bundle round-tripped through WZRD) needs a second store + sweep in WZRD and a v2 of the frozen local contract. A cron beats "sweep on boot / on render": no latency on renders, no two containers deleting at once, and it runs on idle days. |
| Draft sizing under spec 2.0.0 | New arg **`draft`**: send the final's args + `draft=true`. The first pass runs at `contract.first_pass_size(args)` (the one place that decides it), then 11b, RIFE and encode at that size; no latent pass, no ESRGAN, no stretch. The finish recomputes `first_pass_size` from its own args and refuses any change of it. | `use_upscale=false` no longer means "small" since 2.0.0 (it generates the output size itself). With the final's args the draft *is* the final's first pass, by construction. |
| What a finish may change | `use_upscale`, `upscale_resolution`, `upscale_esrgan`, `output_width` / `output_height`, `density`, `auto_levels`, `output_codec`, `rife_multiplier` (`drafts.FINISH_ARGS`), as long as the first-pass size stays; anything else sent with another value → `ValueError` naming it. | Those act only after the first pass, so draft + finish = the full render with the same args. `nag_scale`, `prompt`, `seed`, … also steer the latent pass but would give a video no full render produces. |
| Draft frame rate | Drafts keep RIFE (32 fps). | ≈ 1 s at draft size; a choppy 8 fps preview misjudges the motion. |

## Xander's calls (recommendations given, not blocking)

- **Retention 24 h** as asked; storage is free under 1 TiB, so a longer window (7 days) costs nothing if
  "upscale last week's draft" turns out to matter. One constant: `drafts.TTL_H`.
- ~~Renders' own outputs kept forever~~ — decided 2026-10-22: everything on the volume (and on the local job server)
  expires after 24 h; `sweep_outputs` does it.

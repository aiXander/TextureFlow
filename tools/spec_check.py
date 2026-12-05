"""Check the live arg contract `tflab/spec.yaml` (GPU-free, no Modal): well-formed, and in agreement with
the frozen `reference/api.yaml` on every param they share.

    uv run tools/spec_check.py        # exit 1 + one line per problem

Agreement = same type / items / anyOf, default, minimum, maximum, step, choices, min/max_length, required.
A spec-only param must be listed in SPEC_ONLY (with how the reference graph gets it, if at all); a lab change
that deliberately moves a shared param away from api.yaml goes in ALLOWED_DRIFT with the reason. Also checks
that preprocessor1's choices are exactly `pipeline.CONTROLNETS` and api.yaml's remap, and output_codec's are
`contract.OUTPUT_CODECS`.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tflab import contract  # noqa: E402

FIELDS = ("type", "items", "anyOf", "default", "minimum", "maximum", "step", "choices",
          "min_length", "max_length", "required")
SPEC_ONLY = {"output_codec": "reference graph: contract.inject writes OUTPUT_CODECS into nodes 249/226",
             "auto_levels": "not in the graph (pipeline step 11b); parity renders the lab with auto_levels 0",
             "output_width": "not in the graph (it takes the first pass's width / height); _render_ref injects "
                             "contract.first_pass_size",
             "output_height": "see output_width",
             "density": "see output_width",
             "prompt": "graph: positive prompt '' [4]; parity never sets it",
             "ip_adapter_weight_type": "graph: linear [84..106]; parity never sets it",
             "rife_multiplier": "graph: ×3 to 24 fps (step 14); parity renders the lab with REFERENCE_EXP",
             "draft": "not in the graph (draft → pick → finish, tflab/drafts.py); parity never sets it",
             "finish_from": "not in the graph (Renderer.render finishes from a saved draft); parity never sets it",
             "loop_noise": "not in the graph (native sampler noise, step 11); 0 = the graph's noise",
             "style_softness": "graph: k-means blur 5 = 0.1 [384]; parity renders the lab with REFERENCE_EXP",
             "style_blend": "graph: one attention per style ('attention') [84..106]; parity: REFERENCE_EXP",
             "style_paths": "not in the graph (style fields: per-region paths, native only); parity never sets it",
             "style_hold": "not in the graph (style fields: crossfade / paths envelopes); parity never sets it",
             "nag_scale": "not in the graph (cfg 1.5 there, literal [14]); parity renders the lab with REFERENCE_EXP "
                          "(exp guidance cfg)"}
ALLOWED_DRIFT: dict[tuple[str, str], str] = {  # (param, field) -> why the lab deliberately differs
    ("n_steps", "default"): "batch 2b/2c: 10 first-pass steps beat 6-8 (Xander 2026-10-21)",
    ("mapping_mode", "choices"): "spec 2.1.0: + crossfade (style fields, native only); 2.3.0: + flow_noise "
                                 "(procedural style fields, Xander 2026-10-22)",
    ("upscale_resolution", "default"): "batch 2/2b/2c: latent pass at 1024 px beat 1280 (steps mattered, size didn't)",
}
TYPES = {"integer", "float", "boolean", "string", "array"}


def _controlnets() -> dict:
    tree = ast.parse((ROOT / "tflab" / "pipeline.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "CONTROLNETS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit("CONTROLNETS not found in tflab/pipeline.py")


def problems() -> list[str]:
    spec = contract.load_spec()
    api = yaml.safe_load((ROOT / "reference" / "api.yaml").read_text())["parameters"]
    out = []
    for k in ("name", "version", "summary", "parameters"):
        if not spec.get(k):
            out.append(f"spec.yaml: missing top-level '{k}'")
    if not re.fullmatch(r"\d+\.\d+\.\d+", str(spec.get("version", ""))):
        out.append(f"spec.yaml: version {spec.get('version')!r} is not MAJOR.MINOR.PATCH")
    params = spec.get("parameters") or {}
    for name, p in params.items():
        if not p.get("description") or not p.get("label"):
            out.append(f"{name}: needs a label and a description")
        if "anyOf" not in p and p.get("type") not in TYPES:
            out.append(f"{name}: type {p.get('type')!r} is not one of {sorted(TYPES)} (or anyOf media)")
        for c in p.get("choice_notes") or {}:
            if c not in (p.get("choices") or []):
                out.append(f"{name}: choice_notes names {c!r}, not a choice")
        if "choices" in p and "default" in p and p["default"] not in p["choices"]:
            out.append(f"{name}: default {p['default']!r} is not a choice")
        if name not in api:
            if name not in SPEC_ONLY:
                out.append(f"{name}: not in api.yaml and not listed in SPEC_ONLY")
            continue
        for f in FIELDS:
            if (name, f) in ALLOWED_DRIFT:
                continue
            if p.get(f) != api[name].get(f):
                out.append(f"{name}.{f}: spec.yaml {p.get(f)!r} != api.yaml {api[name].get(f)!r}")
    for name in api:
        if name not in params and name not in contract.LEGACY_SIZE_ARGS:
            out.append(f"{name}: in api.yaml but missing from spec.yaml (a removal needs an alias + major bump)")
    cn = _controlnets()
    remap = api["preprocessor1"]["comfyui"]["remap"][0]["map"]
    if remap != cn:
        out.append(f"pipeline.CONTROLNETS != api.yaml preprocessor1 remap: {cn} vs {remap}")
    if set(params.get("preprocessor1", {}).get("choices") or []) != set(cn):
        out.append("spec.yaml preprocessor1 choices != pipeline.CONTROLNETS keys")
    if set(params.get("output_codec", {}).get("choices") or []) != set(contract.OUTPUT_CODECS):
        out.append("spec.yaml output_codec choices != contract.OUTPUT_CODECS")
    return out


if __name__ == "__main__":
    found = problems()
    for line in found:
        print(f"✗ {line}")
    n = len(contract.load_spec()["parameters"])
    print(f"spec.yaml: {n} params, {len(found)} problem(s)" if found else
          f"✓ spec.yaml ({n} params) is well-formed and agrees with api.yaml on every shared param")
    sys.exit(1 if found else 0)

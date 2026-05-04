"""Render Phase 1 candidate specs to text artifacts.

Usage:

    python scripts/render_prompt_pairs.py

No CLI args; the script always rewrites both artifacts in-place.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

# Repo-root-relative paths (sys.path insert mirrors the convention in the
# other scripts in this folder).
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reamp.prompt_pairs import spec_to_dict  # noqa: E402
from reamp.prompt_templates import build_all_specs  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "phase_1"
CANDIDATES_PATH = DATA_DIR / "candidates.json"
PROMPT_PAIRS_PATH = DATA_DIR / "prompt_pairs.yaml"

# BluelightAI feature-explorer link template 
BLUELIGHTAI_URL_TMPL = (
    "https://qwen3.bluelightai.com/model/qwen3-0.6b-base-20k"
    "?graph=coact-0&layer={source_layer}&index={feature_idx}"
)

# Auto-interp labels - quoted from the BluelightAI explorer pages.

AUTO_INTERP_LABELS = {
    "C1": (
        "the word 'is' before abstract / philosophical descriptions "
        "(off-distribution; on Phase 0a's curated set the feature behaves "
        "as a literal-attribute 'is' detector)"
    ),
    "C2": "an equals sign '=' (and variants =\\, =( ) after a number",
    "C3": "an equals sign after a variable or non-numerical symbol",
}


def _candidates_record(cid: str, spec) -> dict:
    return {
        "candidate_id": cid,
        "label": spec.label,
        "source_layer": spec.source_layer,
        "feature_idx": spec.feature_idx,
        "bluelightai_explorer_url": BLUELIGHTAI_URL_TMPL.format(
            source_layer=spec.source_layer, feature_idx=spec.feature_idx
        ),
        "auto_interp_label": AUTO_INTERP_LABELS[cid],
        "clean_source": spec.clean_source,
        "n_clean_prompts": len(spec.clean_prompts),
        "registered_categories": [c.category_id for c in spec.contrast_categories],
        "primary_category": spec.primary_category,
    }


def render() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    specs = build_all_specs()

    candidates = {
        "schema_version": 1,
        "candidates": [_candidates_record(cid, spec) for cid, spec in specs.items()],
        "notes": (
            "primary_category fields are null at render-time; the Phase 1 "
            "notebook selects each candidate's primary_category empirically "
            "via score_contrast_category and records the result in "
            "data/phase_1/final_writers.json (created post-Phase-1)."
        ),
    }

    with CANDIDATES_PATH.open("w", encoding="utf-8") as fh:
        json.dump(candidates, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"wrote {CANDIDATES_PATH.relative_to(REPO_ROOT)}")

    pairs_payload = {
        "schema_version": 1,
        "candidates": {cid: spec_to_dict(spec) for cid, spec in specs.items()},
    }
    with PROMPT_PAIRS_PATH.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            pairs_payload,
            fh,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
            width=200,
        )
    print(f"wrote {PROMPT_PAIRS_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    render()

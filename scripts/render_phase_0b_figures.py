#!/usr/bin/env python3
"""Render Phase 0b figures from the cached encode / score artifacts.

Produces:

* ``figures/phase_0b/feature_{source_layer:02d}_{feature_idx:05d}.png``
  - one per-feature two-panel figure (``plot_feature_profile``) for each
  entry of the hit list.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import matplotlib
import torch

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reamp.feature_scores import (  # noqa: E402
    FeatureScore,
    build_target_matrix,
    per_prompt_norm_ratios,
)
from reamp.inputs import load_curated_set  # noqa: E402
from reamp.plotting import plot_feature_profile  # noqa: E402

DEFAULT_ACTS = REPO_ROOT / "artifacts" / "phase_0b" / "clt_activations.pt"
DEFAULT_INPUTS = REPO_ROOT / "artifacts" / "phase_0b" / "scoring_inputs.pt"
DEFAULT_SCORES = REPO_ROOT / "artifacts" / "phase_0b" / "feature_scores.pt"
DEFAULT_PROMPTS = REPO_ROOT / "data" / "phase_0a" / "inputs.json"
DEFAULT_FIG_DIR = REPO_ROOT / "figures" / "phase_0b"


def _resolve_categories(
    prompts: list[str],
    prompts_json_path: Path,
) -> list[str] | None:
    """Look up category per prompt from the curated set, if available.

    The scoring artifacts record the prompt strings alongside sparse
    activations, but not the :class:`reamp.inputs.CuratedPrompt` category
    label.
    """
    if not prompts_json_path.exists():
        print(f"[warn] {prompts_json_path} not found; plotting without categories.")
        return None
    curated = load_curated_set(prompts_json_path)
    text_to_cat = {c.text: c.category for c in curated}
    cats: list[str] = []
    for p in prompts:
        if p not in text_to_cat:
            print(f"[warn] prompt not found in curated set: {p!r}; dropping category coloring.")
            return None
        cats.append(text_to_cat[p])
    return cats


def _load_scores(scores_path: Path) -> dict:
    return torch.load(scores_path, weights_only=False)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--activations", type=Path, default=DEFAULT_ACTS,
                   help=f"CLT activations (default: "
                        f"{DEFAULT_ACTS.relative_to(REPO_ROOT)}).")
    p.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS,
                   help=f"Scoring inputs (default: "
                        f"{DEFAULT_INPUTS.relative_to(REPO_ROOT)}).")
    p.add_argument("--scores", type=Path, default=DEFAULT_SCORES,
                   help=f"Feature scores (default: "
                        f"{DEFAULT_SCORES.relative_to(REPO_ROOT)}).")
    p.add_argument("--prompts-json", type=Path, default=DEFAULT_PROMPTS,
                   help="Curated prompts JSON (for category coloring).")
    p.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR,
                   help=f"Output directory (default: "
                        f"{DEFAULT_FIG_DIR.relative_to(REPO_ROOT)}).")
    p.add_argument("--normalization", default="mlp_out",
                   choices=("mlp_out", "resid_post"),
                   help="Which norm-ratio table to plot.")
    p.add_argument("--top-k-per-feature", type=int, default=None,
                   help="How many per-feature figures to produce. "
                        "Defaults to len(hit_list).")
    args = p.parse_args(argv)

    for pth in (args.activations, args.inputs, args.scores):
        if not pth.is_absolute():
            pth = REPO_ROOT / pth
        if not pth.exists():
            p.error(f"Missing artifact: {pth}")
    args.fig_dir.mkdir(parents=True, exist_ok=True)

  
    # Load
  
    print(f"[load] feature scores: {args.scores.relative_to(REPO_ROOT)}")
    scores_payload = _load_scores(args.scores)
    scores_by_norm: dict = scores_payload["scores"]
    primary_scores: list[FeatureScore] = scores_by_norm[args.normalization]
    hit_list_scores: list[FeatureScore] = scores_payload.get("hit_list", [])
    if not hit_list_scores:
        print("[warn] scores artifact has no hit_list; falling back to top-30.")
        hit_list_scores = sorted(
            primary_scores, key=lambda s: s.rising_window_score, reverse=True
        )[:30]

    # Per-feature figures need the actual ratios - reconstruct them from
    # the raw activations and the scoring-inputs artifact.
    print(f"[load] CLT activations: {args.activations.relative_to(REPO_ROOT)}")
    acts_payload = torch.load(args.activations, weights_only=False)
    per_prompt_acts = acts_payload["activations"]
    print(f"[load] scoring inputs: {args.inputs.relative_to(REPO_ROOT)}")
    inputs_payload = torch.load(args.inputs, weights_only=False)
    prompts: list[str] = inputs_payload["prompts"]
    if args.normalization == "mlp_out":
        denom = inputs_payload["mlp_out_norms"].to(torch.float32)
    else:
        denom = inputs_payload["resid_post_norms"].to(torch.float32)
    # n_layers comes from the per-prompt norm table (one column per layer);
    n_layers = int(denom.shape[1])
    decoder_norms_table: list[torch.Tensor] = inputs_payload["decoder_norms"]
    d_transcoder = int(inputs_payload["d_transcoder"])

    categories = _resolve_categories(prompts, args.prompts_json)

    t0 = time.perf_counter()
    target_feats = build_target_matrix(per_prompt_acts, d_transcoder=d_transcoder)
    print(f"[matrix] built target_feats shape={tuple(target_feats.shape)} "
          f"in {time.perf_counter() - t0:.2f} s.")

    # Per-feature two-panel figures
    to_plot = hit_list_scores[: args.top_k_per_feature] if args.top_k_per_feature is not None else hit_list_scores
    print(f"\n[per-feature] rendering {len(to_plot)} figures...")

    manifest: list[dict] = []
    for rank, s in enumerate(to_plot, 1):
        dec_row = decoder_norms_table[s.source_layer][s.feature_idx]
        pp = per_prompt_norm_ratios(
            target_feats, denom, dec_row,
            source_layer=s.source_layer,
            feature_idx=s.feature_idx,
        )
        out_name = f"feature_{s.source_layer:02d}_{s.feature_idx:05d}.png"
        out_path = args.fig_dir / out_name
        fig = plot_feature_profile(
            s, pp, dec_row,
            categories=categories,
            n_layers=n_layers,
            save_path=out_path,
        )
        plt.close(fig)
        manifest.append({
            "rank": rank,
            "source_layer": s.source_layer,
            "feature_idx": s.feature_idx,
            "rising_window_score": s.rising_window_score,
            "peak_layer": s.peak_layer,
            "activity_fraction": s.activity_fraction,
            "png": str(out_path.relative_to(REPO_ROOT)),
        })

    manifest_path = args.fig_dir / "hit_list_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "normalization": args.normalization,
                "n_features": len(to_plot),
                "features": manifest,
            },
            fh, indent=2,
        )
    print(f"[save] {manifest_path.relative_to(REPO_ROOT)}")
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

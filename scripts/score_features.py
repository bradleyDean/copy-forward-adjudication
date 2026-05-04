#!/usr/bin/env python3
"""Score every CLT feature and emit the Phase 0b hit-list.

Loads:

* ``artifacts/phase_0b/clt_activations.pt`` (from
  ``scripts/encode_clt_activations.py``): the per-prompt sparse CLT
  activations.
* ``artifacts/phase_0b/scoring_inputs.pt`` (from
  ``scripts/cache_scoring_inputs.py``): per-prompt target-position
  ``||m_l||`` and ``||h_post_l||`` norms plus the per-source-layer
  decoder-norm table.

Runs :func:`reamp.feature_scores.score_all_features` twice - once
under MLP-write normalization, once under residual normalization -
serializes the full score tables to ``artifacts/phase_0b/
feature_scores.pt``, and writes the top-K hit list to
``artifacts/phase_0b/hit_list.csv``.

"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reamp.feature_scores import (  # noqa: E402
    FeatureScore,
    build_target_matrix,
    hit_list,
    save_hit_list_csv,
    score_all_features,
)

DEFAULT_ACTS = REPO_ROOT / "artifacts" / "phase_0b" / "clt_activations.pt"
DEFAULT_INPUTS = REPO_ROOT / "artifacts" / "phase_0b" / "scoring_inputs.pt"
DEFAULT_OUT_PT = REPO_ROOT / "artifacts" / "phase_0b" / "feature_scores.pt"
DEFAULT_OUT_CSV = REPO_ROOT / "artifacts" / "phase_0b" / "hit_list.csv"


def _summary_line(
    tag: str,
    scores: Sequence[FeatureScore],
    top_k: int = 5,
) -> None:
    if not scores:
        print(f"[scores:{tag}] 0 features survived activity filter - nothing to score.")
        return
    rws = sorted((s.rising_window_score for s in scores), reverse=True)
    print(
        f"[scores:{tag}] n_features={len(scores)}  "
        f"rising_window: max={rws[0]:.4f}  "
        f"p50={rws[len(rws) // 2]:.4f}  "
        f"min={rws[-1]:.4f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--activations", type=Path, default=DEFAULT_ACTS,
                   help=f"Path to CLT activations artifact (default: "
                        f"{DEFAULT_ACTS.relative_to(REPO_ROOT)}).")
    p.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS,
                   help=f"Path to scoring-inputs artifact (default: "
                        f"{DEFAULT_INPUTS.relative_to(REPO_ROOT)}).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PT,
                   help=f"Output .pt path (default: {DEFAULT_OUT_PT.relative_to(REPO_ROOT)}).")
    p.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV,
                   help=f"Output hit-list CSV path (default: "
                        f"{DEFAULT_OUT_CSV.relative_to(REPO_ROOT)}).")
    p.add_argument("--activity-threshold", type=float, default=0.1,
                   help="Min fraction of prompts where a feature must fire to be scored.")
    p.add_argument("--min-rising-window", type=int, default=3,
                   help="Minimum contiguous-window length for the rising-window score.")
    p.add_argument("--k", type=int, default=30,
                   help="How many hits to keep in the CSV.")
    p.add_argument("--policy", default="rising_window",
                   choices=("rising_window", "slope", "mixed"),
                   help="Ranking policy for the hit list.")
    p.add_argument("--primary", default="mlp_out",
                   choices=("mlp_out", "resid_post"),
                   help="Which normalization's scores are used for the hit list.")
    args = p.parse_args(argv)

    for pth in (args.activations, args.inputs):
        if not pth.is_absolute():
            pth = REPO_ROOT / pth
        if not pth.exists():
            p.error(f"Missing required artifact: {pth}")
    for pth in (args.out, args.out_csv):
        if not pth.is_absolute():
            pth.parent.mkdir(parents=True, exist_ok=True)
        else:
            pth.parent.mkdir(parents=True, exist_ok=True)

  
    # Load inputs
  
    print(f"[load] activations: {args.activations.relative_to(REPO_ROOT)}")
    acts_payload = torch.load(args.activations, weights_only=False)
    per_prompt = acts_payload["activations"]

    print(f"[load] scoring inputs: {args.inputs.relative_to(REPO_ROOT)}")
    inputs_payload = torch.load(args.inputs, weights_only=False)
    mlp_out = inputs_payload["mlp_out_norms"].to(torch.float32)
    resid = inputs_payload["resid_post_norms"].to(torch.float32)
    decoder_norms: list[torch.Tensor] = inputs_payload["decoder_norms"]
    d_transcoder = int(inputs_payload["d_transcoder"])
    n_layers = int(inputs_payload["n_layers"])
    assert len(per_prompt) == mlp_out.shape[0], (
        f"prompt count mismatch: activations has {len(per_prompt)}, "
        f"scoring inputs has {mlp_out.shape[0]}"
    )
    assert mlp_out.shape == (len(per_prompt), n_layers), mlp_out.shape
    print(f"[load] n_prompts={len(per_prompt)} n_layers={n_layers} d_transcoder={d_transcoder}")

  
    # Build dense target-position matrix
  
    print(f"[matrix] densifying target-position activations...")
    t0 = time.perf_counter()
    target_feats = build_target_matrix(per_prompt, d_transcoder=d_transcoder)
    print(f"[matrix] done in {time.perf_counter() - t0:.2f} s. "
          f"shape={tuple(target_feats.shape)}  "
          f"nonzero_frac={(target_feats != 0).float().mean().item():.4f}")

  
    # Score under both normalizations
  
    all_scores: dict[str, list[FeatureScore]] = {}
    for label, denom in (("mlp_out", mlp_out), ("resid_post", resid)):
        print(f"[score] normalization={label}")
        t0 = time.perf_counter()
        scores = score_all_features(
            target_feats,
            denom,
            decoder_norms,
            normalization=label,
            activity_threshold=args.activity_threshold,
            min_rising_window=args.min_rising_window,
        )
        dt = time.perf_counter() - t0
        print(f"[score:{label}] {len(scores)} features scored in {dt:.2f} s.")
        _summary_line(label, scores)
        all_scores[label] = scores

  
    # Hit list
  
    primary_scores = all_scores[args.primary]
    hits = hit_list(primary_scores, k=args.k, policy=args.policy)

    print()
    print(f"Top {min(args.k, len(hits))} hits ({args.policy}, normalization={args.primary}):")
    header = (
        f"{'rank':>4}  "
        f"{'(src, feat)':>14}  "
        f"{'rw_score':>9}  "
        f"{'slope':>8}  "
        f"{'peak':>4}  "
        f"{'mnr@peak':>9}  "
        f"{'act':>4}  "
        f"{'spread':>6}"
    )
    print(header)
    print("-" * len(header))
    for rank, s in enumerate(hits, 1):
        print(
            f"{rank:>4}  "
            f"{'(' + str(s.source_layer) + ',' + str(s.feature_idx) + ')':>14}  "
            f"{s.rising_window_score:>9.4f}  "
            f"{s.slope_score:>8.4f}  "
            f"{s.peak_layer:>4d}  "
            f"{s.mean_norm_ratio_at_peak:>9.4f}  "
            f"{s.activity_fraction:>4.2f}  "
            f"{s.decoder_spread:>6.3f}"
        )

  
    # Save full score tables + hit list CSV
  
    payload = {
        "model_name": inputs_payload.get("model_name"),
        "clt_name": inputs_payload.get("clt_name"),
        "n_prompts": len(per_prompt),
        "n_layers": n_layers,
        "d_transcoder": d_transcoder,
        "activity_threshold": args.activity_threshold,
        "min_rising_window": args.min_rising_window,
        "scores": all_scores,
        "primary_policy": args.policy,
        "primary_normalization": args.primary,
        "hit_list": hits,
    }
    torch.save(payload, args.out)
    print(f"\n[save] wrote {args.out.relative_to(REPO_ROOT)}")

    save_hit_list_csv(hits, args.out_csv)
    print(f"[save] wrote {args.out_csv.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

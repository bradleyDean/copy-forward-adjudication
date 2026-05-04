"""Per-feature re-amplification scoring for Phase 0b.

Computes the rising-window score, slope score, decoder-spread score,
and the composite hit-list used to choose the Phase 1 candidate
features. Formulas, thresholds, and rationale are documented in the
writeup, Appendix A.1 ("Phase 0b screening: rising-window score") and
Section 5.2 ("Phase 0b Candidate Selection").
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Sequence

import torch

from reamp.clt import (
    PromptFeatureActivations,
    clt_scoring_positions,
    target_position_feature_matrix,
)

Normalization = Literal["mlp_out", "resid_post"]
Policy = Literal["rising_window", "slope", "mixed"]

__all__ = [
    "FeatureScore",
    "rising_window_score",
    "slope_score",
    "decoder_spread",
    "score_all_features",
    "hit_list",
    "save_hit_list_csv",
    "build_target_matrix",
    "per_prompt_norm_ratios",
    "clt_scoring_positions",
]



# Dataclass



@dataclass
class FeatureScore:
    """Scalar summary of a single CLT feature's cross-layer profile.

    A feature is ``F = (source_layer, feature_idx)``

    All ``*_layer`` fields are absolute destination-layer indices
    (same coordinates as Phase 0a plots), not offsets from
    ``source_layer``. The profile itself is length
    ``n_layers - source_layer``.
    """

    source_layer: int
    feature_idx: int
    normalization: str
    activity_fraction: float
    n_active_prompts: int
    # Rising-window (primary ranking score)
    rising_window_score: float
    rising_window_start: int
    rising_window_end: int
    # Slope (secondary ranking score)
    slope_score: float
    # Peak-layer descriptor (early / middle / late writer)
    peak_layer: int
    mean_norm_ratio_at_peak: float
    # Structural hint
    decoder_spread: float
    # Raw profile - kept for plotting + downstream inspection, not
    # a ranking score. Shape: (n_layers - source_layer,) fp32.
    profile: torch.Tensor = field(repr=False)



# Pure scoring functions



def rising_window_score(
    profile: torch.Tensor,
    min_window: int = 3,
) -> tuple[float, int, int]:
    """Largest (trailing-half mean - leading-half mean) over contiguous windows.

    Scans every contiguous window ``[i, j]`` of length at least
    ``min_window``, splits it in half, and returns the maximum
    ``mean(profile[mid:j+1]) - mean(profile[i:mid])`` across all
    windows. A single-layer spike scores 0 because ``min_window`` is
    enforced; a flat or falling profile scores ``<= 0``.

    Parameters
    ----------
    profile
        1-D tensor of length ``L``. Typically the mean-over-active-
        prompts norm-ratio for one feature across its destination
        layers.
    min_window
        Smallest window length to consider. Must be ``>= 2`` for the
        mean-of-halves to be defined; defaults to ``3``.

    Returns
    -------
    score, window_start_offset, window_end_offset
        ``score`` is the best leading-to-trailing-half delta.
        ``(start, end)`` are offsets into ``profile`` with ``end``
        inclusive (so the window has length ``end - start + 1``).
        If ``profile`` is shorter than ``min_window`` the triple
        ``(0.0, 0, max(0, L - 1))`` is returned so callers can
        unpack without length checks.
    """
    if min_window < 2:
        raise ValueError(f"min_window must be >= 2, got {min_window}")
    L = profile.shape[0]
    if L < min_window:
        return 0.0, 0, max(0, L - 1)

    # Prefix sums for O(1) half-means.
    prefix = torch.zeros(L + 1, dtype=profile.dtype)
    prefix[1:] = torch.cumsum(profile, dim=0)

    def half_mean(lo: int, hi: int) -> float:
        """Mean of profile[lo:hi] where hi is exclusive. Assumes hi > lo."""
        return float((prefix[hi] - prefix[lo]).item()) / (hi - lo)

    best_score = 0.0
    best_i, best_j = 0, min_window - 1
    for i in range(L - min_window + 1):
        for j in range(i + min_window - 1, L):
            window_len = j - i + 1
            mid = i + window_len // 2
            if mid == i or mid == j + 1:
                # degenerate half (shouldn't happen with window_len >= 2)
                continue
            lead = half_mean(i, mid)
            trail = half_mean(mid, j + 1)
            delta = trail - lead
            if delta > best_score:
                best_score = delta
                best_i, best_j = i, j
    return best_score, best_i, best_j


def slope_score(profile: torch.Tensor) -> float:
    """Linear-regression slope of ``profile`` vs layer offset.

    Simple least-squares slope with layer-offset :math:`0, 1, \\ldots,
    L-1`. Positive = globally rising; less sensitive to local dips than
    :func:`rising_window_score`. Returns ``0.0`` for ``L < 2`` (slope
    undefined).
    """
    L = profile.shape[0]
    if L < 2:
        return 0.0
    x = torch.arange(L, dtype=profile.dtype)
    x_mean = x.mean()
    y_mean = profile.mean()
    num = ((x - x_mean) * (profile - y_mean)).sum()
    den = ((x - x_mean) ** 2).sum().clamp(min=1e-12)
    return float((num / den).item())


def decoder_spread(dec_norms: torch.Tensor) -> float:
    """Normalized entropy of per-destination-layer decoder norms.

    ``1.0`` = uniform across destination layers; ``0.0`` = all mass at
    a single destination layer. A triage hint - *not* a ranking score.
    A single-destination-layer feature (``source_layer = n_layers - 1``)
    """
    L = dec_norms.shape[0]
    if L < 2:
        return 0.0
    p = dec_norms.to(torch.float32)
    p = p / p.sum().clamp(min=1e-12)
    entropy = -(p * p.clamp(min=1e-12).log()).sum()
    # log(L) so that uniform distribution maps to 1.0.
    return float((entropy / torch.log(torch.tensor(float(L)))).item())



# Matrix helpers



def build_target_matrix(
    per_prompt: Sequence[PromptFeatureActivations],
    d_transcoder: int,
) -> torch.Tensor:
    """Wrapper around :func:`target_position_feature_matrix` for scoring.

    Exists to keep the scoring driver's call site explicit about
    ``d_transcoder`` (required for correctness when some source layers
    happen to have zero active features across the entire pool).
    """
    return target_position_feature_matrix(
        list(per_prompt), n_features=d_transcoder, dtype=torch.float32
    ) # (n_prompts, n_layers, d_transcoder) 


def per_prompt_norm_ratios(
    target_feats: torch.Tensor,
    denom_norms: torch.Tensor,
    decoder_feature_norms: torch.Tensor,
    source_layer: int,
    feature_idx: int,
) -> torch.Tensor:
    """Per-prompt norm-ratio profile for a single feature across its
    destination layers.

    This is the unaggregated version of the ``(n_layers - source_layer,)``
    profile that :class:`FeatureScore` stores: one row per prompt, one
    column per destination layer. Inactive prompts (activation = 0 at
    the source layer) produce an all-zeros row - callers that want the
    "mean over active prompts" definition used in
    :func:`score_all_features` should drop those rows before averaging.

    Parameters
    ----------
    target_feats
        ``(n_prompts, n_layers, d_transcoder)`` target-position CLT
        activations (same tensor the scorer consumes).
    denom_norms
        ``(n_prompts, n_layers)`` per-prompt target-position norms to
        divide by.
    decoder_feature_norms
        ``(n_layers - source_layer,)`` L2 norms of this feature's
        decoder vectors at its destination layers.
    source_layer, feature_idx
        Feature identity ``F = (source_layer, feature_idx)``.

    Returns
    -------
    torch.Tensor
        Per-prompt norm-ratio profile of shape``(n_prompts, n_layers - source_layer)``.
    """
    n_prompts, n_layers, _ = target_feats.shape
    expected_len = n_layers - source_layer
    if decoder_feature_norms.shape[0] != expected_len:
        raise ValueError(
            f"decoder_feature_norms length {decoder_feature_norms.shape[0]} "
            f"does not match (n_layers - source_layer) = {expected_len}"
        )
    if denom_norms.shape != (n_prompts, n_layers):
        raise ValueError(
            f"denom_norms shape {tuple(denom_norms.shape)} does not match "
            f"(n_prompts, n_layers) = ({n_prompts}, {n_layers})"
        )

    acts = target_feats[:, source_layer, feature_idx].abs().to(torch.float32)
    dec = decoder_feature_norms.to(torch.float32)
    denom = denom_norms[:, source_layer:].to(torch.float32).clamp(min=1e-8)
    return acts.unsqueeze(1) * dec.unsqueeze(0) / denom



# Main scoring loop



def score_all_features(
    target_feats: torch.Tensor,
    denom_norms: torch.Tensor,
    decoder_norms: Sequence[torch.Tensor],
    *,
    normalization: Normalization,
    activity_threshold: float = 0.1,
    min_rising_window: int = 3,
) -> list[FeatureScore]:
    """Score every CLT feature that survives the activity filter. 
    See the writeup, Appendix A.1 for details.

    Parameters
    ----------
    target_feats
        ``(n_prompts, n_layers, d_transcoder)`` fp32 tensor of
        target-position CLT feature activations.
    denom_norms
        ``(n_prompts, n_layers)`` fp32 tensor of per-prompt,
        per-destination-layer norms at the target token position. 
    decoder_norms
        List of ``n_layers`` tensors.
    normalization
        Label recorded on each :class:`FeatureScore` so downstream
        plotting + CSV export know which denominator was used. Pass
        ``"mlp_out"`` or ``"resid_post"``.
    activity_threshold
        Minimum ``active_prompts / n_prompts`` for a feature to be
        scored. Features below this fire on too few prompts.
    min_rising_window
        Passed through to :func:`rising_window_score`.

    Returns
    -------
    list[FeatureScore]
        One score per surviving feature, unsorted. Call
        :func:`hit_list` to rank and truncate.
    """
    n_prompts, n_layers, d_transcoder = target_feats.shape
    if denom_norms.shape != (n_prompts, n_layers):
        raise ValueError(
            f"denom_norms shape {tuple(denom_norms.shape)} does not match "
            f"(n_prompts={n_prompts}, n_layers={n_layers})"
        )
    if len(decoder_norms) != n_layers:
        raise ValueError(
            f"decoder_norms has {len(decoder_norms)} entries; expected {n_layers}"
        )

    target_feats_fp = target_feats.to(torch.float32)
    denom_fp = denom_norms.to(torch.float32).clamp(min=1e-8)

    # For each source layer, vectorize norm-ratio aggregation across all
    # features at once, then scan surviving features for scoring.
    scores: list[FeatureScore] = []

    for s in range(n_layers):
        dec_table = decoder_norms[s].to(torch.float32)  # (d_transcoder, n_layers - s)
        if dec_table.shape[0] != d_transcoder:
            raise ValueError(
                f"decoder_norms[{s}] has {dec_table.shape[0]} features; "
                f"expected {d_transcoder}"
            )

        acts = target_feats_fp[:, s, :]  # (n_prompts, d_transcoder)
        active = acts != 0  # (n_prompts, d_transcoder) 
        n_active_per_feat = active.sum(dim=0)  # (d_transcoder,)
        activity = n_active_per_feat.to(torch.float32) / n_prompts

        survivors = (activity >= activity_threshold).nonzero(as_tuple=False).squeeze(-1)
        if survivors.numel() == 0:
            continue

        abs_acts = acts.abs() * active.to(torch.float32)
        E = abs_acts[:, survivors]  # (n_prompts, n_surv)
        n_active_surv = n_active_per_feat[survivors].to(torch.float32)  # (n_surv,)

        D_inv = 1.0 / denom_fp[:, s:]  # (n_prompts, n_layers - s)

        B = D_inv.T @ E  # (n_layers - s, n_surv)

        dec_surv = dec_table[survivors]  # (n_surv, n_layers - s)

        sum_fl = dec_surv * B.T  # (n_surv, n_layers - s)
        mean_fl = sum_fl / n_active_surv.unsqueeze(1).clamp(min=1.0)

        # Per-feature scoring
        for local_i, global_f in enumerate(survivors.tolist()):
            profile = mean_fl[local_i].cpu().contiguous()
            rw_score, rw_start_off, rw_end_off = rising_window_score(
                profile, min_window=min_rising_window
            )
            sl_score = slope_score(profile)
            peak_offset = int(torch.argmax(profile).item())
            dec_f = dec_table[global_f]
            dspread = decoder_spread(dec_f)

            scores.append(
                FeatureScore(
                    source_layer=s,
                    feature_idx=int(global_f),
                    normalization=normalization,
                    activity_fraction=float(activity[global_f].item()),
                    n_active_prompts=int(n_active_per_feat[global_f].item()),
                    rising_window_score=float(rw_score),
                    rising_window_start=s + rw_start_off,
                    rising_window_end=s + rw_end_off,
                    slope_score=float(sl_score),
                    peak_layer=s + peak_offset,
                    mean_norm_ratio_at_peak=float(profile[peak_offset].item()),
                    decoder_spread=float(dspread),
                    profile=profile,
                )
            )

    return scores



# Hit-list



def hit_list(
    scores: Sequence[FeatureScore],
    k: int = 30,
    policy: Policy = "rising_window",
) -> list[FeatureScore]:
    """Rank scores and return the top ``k`` according to a ``policy``.

    Policies:

    - ``"rising_window"``: sort by :attr:`FeatureScore.rising_window_score`
      descending; take top ``k``. This is the primary ranking.
    - ``"slope"``: sort by :attr:`FeatureScore.slope_score` descending;
      take top ``k``.
    - ``"mixed"``: take the top ``k // 2`` by rising-window, then
      fill up to ``k`` with the top-by-slope entries not already
      selected. De-duplicates on ``(source_layer, feature_idx)``.
    """
    if policy == "rising_window":
        ranked = sorted(scores, key=lambda s: s.rising_window_score, reverse=True)
        return list(ranked[:k])
    if policy == "slope":
        ranked = sorted(scores, key=lambda s: s.slope_score, reverse=True)
        return list(ranked[:k])
    if policy == "mixed":
        by_rw = sorted(scores, key=lambda s: s.rising_window_score, reverse=True)
        by_slope = sorted(scores, key=lambda s: s.slope_score, reverse=True)
        seen: set[tuple[int, int]] = set()
        out: list[FeatureScore] = []
        half = k // 2
        for entry in by_rw:
            if len(out) >= half:
                break
            key = (entry.source_layer, entry.feature_idx)
            if key in seen:
                continue
            seen.add(key)
            out.append(entry)
        for entry in by_slope:
            if len(out) >= k:
                break
            key = (entry.source_layer, entry.feature_idx)
            if key in seen:
                continue
            seen.add(key)
            out.append(entry)
        return out
    raise ValueError(f"Unknown policy {policy!r}; expected rising_window | slope | mixed")



# CSV export



_CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "source_layer",
    "feature_idx",
    "normalization",
    "rising_window_score",
    "rising_window_start",
    "rising_window_end",
    "slope_score",
    "peak_layer",
    "mean_norm_ratio_at_peak",
    "activity_fraction",
    "n_active_prompts",
    "decoder_spread",
)


def save_hit_list_csv(
    hits: Sequence[FeatureScore],
    path: str | Path,
) -> None:
    """Write a top-K hit list to ``path`` as CSV with the columns in :data:`_CSV_COLUMNS`.

    One row per hit, ``rank`` is 1-indexed in the provided order. 
    The profile tensor on each :class:`FeatureScore` is *not* serialized into the CSV - it lives
    in the ``.pt`` artifact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_CSV_COLUMNS))
        writer.writeheader()
        for rank, s in enumerate(hits, start=1):
            row = asdict(s)
            row.pop("profile", None)
            writer.writerow({
                "rank": rank,
                "source_layer": row["source_layer"],
                "feature_idx": row["feature_idx"],
                "normalization": row["normalization"],
                "rising_window_score": f"{row['rising_window_score']:.6f}",
                "rising_window_start": row["rising_window_start"],
                "rising_window_end": row["rising_window_end"],
                "slope_score": f"{row['slope_score']:.6f}",
                "peak_layer": row["peak_layer"],
                "mean_norm_ratio_at_peak": f"{row['mean_norm_ratio_at_peak']:.6f}",
                "activity_fraction": f"{row['activity_fraction']:.4f}",
                "n_active_prompts": row["n_active_prompts"],
                "decoder_spread": f"{row['decoder_spread']:.4f}",
            })

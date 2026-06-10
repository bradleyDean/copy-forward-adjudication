"""Unit tests for ``reamp.feature_scores``.

Covers the pure scoring math (``rising_window_score``,
``slope_score``, ``decoder_spread``), the end-to-end
``score_all_features`` aggregation on hand-built synthetic inputs, and
the hit-list / CSV export helpers.

No model load required — all inputs are constructed by hand so that
expected outputs are readily verifiable.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
import torch

from reamp.feature_scores import (
    FeatureScore,
    decoder_spread,
    hit_list,
    per_prompt_norm_ratios,
    rising_window_score,
    save_hit_list_csv,
    score_all_features,
    slope_score,
)


# ---------------------------------------------------------------------------
# rising_window_score
# ---------------------------------------------------------------------------


def test_rising_window_monotone_increasing() -> None:
    """Strict monotone rise should score > 0 and pick the full window."""
    profile = torch.arange(8, dtype=torch.float32)
    score, start, end = rising_window_score(profile, min_window=3)
    assert score > 0
    # Best window is the full one (trailing half mean - leading half mean is max).
    assert (start, end) == (0, 7)


def test_rising_window_flat_profile_scores_zero() -> None:
    profile = torch.full((6,), 3.14, dtype=torch.float32)
    score, _, _ = rising_window_score(profile, min_window=3)
    assert score == pytest.approx(0.0, abs=1e-6)


def test_rising_window_falling_profile_scores_zero() -> None:
    """Strictly falling profile has no rising window; score clamps at 0."""
    profile = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
    score, _, _ = rising_window_score(profile, min_window=3)
    assert score == pytest.approx(0.0, abs=1e-6)


def test_rising_window_finds_localized_rise() -> None:
    """With a flat prefix + sharp rise, the best window localizes around the rise."""
    profile = torch.tensor([0.1, 0.1, 0.1, 0.1, 1.0, 2.0, 3.0, 4.0])
    score, start, end = rising_window_score(profile, min_window=3)
    assert score > 0
    # Any chosen window should cover the rising segment.
    assert end >= 5


def test_rising_window_shorter_than_min_window_returns_zero() -> None:
    profile = torch.tensor([1.0, 2.0])
    score, start, end = rising_window_score(profile, min_window=3)
    assert score == 0.0
    assert start == 0
    assert end == 1


def test_rising_window_invalid_min_window_raises() -> None:
    with pytest.raises(ValueError):
        rising_window_score(torch.zeros(5), min_window=1)


# ---------------------------------------------------------------------------
# slope_score
# ---------------------------------------------------------------------------


def test_slope_matches_closed_form() -> None:
    profile = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    # y = x + 1 has slope 1.
    assert slope_score(profile) == pytest.approx(1.0, abs=1e-6)


def test_slope_negative_for_falling_profile() -> None:
    profile = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
    assert slope_score(profile) == pytest.approx(-1.0, abs=1e-6)


def test_slope_zero_for_singleton_profile() -> None:
    assert slope_score(torch.tensor([42.0])) == 0.0


def test_slope_insensitive_to_local_dip() -> None:
    """A global rise with one local dip still has a positive slope."""
    profile = torch.tensor([1.0, 2.0, 3.0, 1.0, 4.0, 5.0, 6.0])
    assert slope_score(profile) > 0


# ---------------------------------------------------------------------------
# decoder_spread
# ---------------------------------------------------------------------------


def test_decoder_spread_uniform_is_one() -> None:
    norms = torch.full((8,), 1.5, dtype=torch.float32)
    assert decoder_spread(norms) == pytest.approx(1.0, abs=1e-6)


def test_decoder_spread_concentrated_is_zero() -> None:
    norms = torch.zeros(10, dtype=torch.float32)
    norms[3] = 5.0
    assert decoder_spread(norms) == pytest.approx(0.0, abs=1e-6)


def test_decoder_spread_singleton_is_zero() -> None:
    assert decoder_spread(torch.tensor([2.71])) == 0.0


def test_decoder_spread_intermediate_case() -> None:
    """Two-peak distribution should score between uniform and concentrated."""
    norms = torch.zeros(6, dtype=torch.float32)
    norms[1] = 1.0
    norms[4] = 1.0
    spread = decoder_spread(norms)
    # Two equally-weighted entries out of 6 → entropy = log(2)/log(6).
    expected = math.log(2) / math.log(6)
    assert spread == pytest.approx(expected, abs=1e-5)


# ---------------------------------------------------------------------------
# score_all_features
# ---------------------------------------------------------------------------


def _make_synthetic_inputs(
    n_prompts: int = 5,
    n_layers: int = 4,
    d_transcoder: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Build toy ``target_feats``, ``denom_norms``, ``decoder_norms`` with
    known properties.

    - Feature (0, 0) is active on all prompts, constant activation 1.0;
      decoder norms are (1, 2, 4, 8) and denoms are all 1, so
      norm_ratio(p, (0,0), ℓ) == decoder_norm[ℓ] — strictly rising.
    - Feature (0, 1) is inactive everywhere → dropped by filter.
    - Feature (0, 2) is active on 1 prompt only → below 0.1 threshold on
      n_prompts=5 so still dropped (activity = 0.2, above 0.1 — kept,
      noisy).
    - Feature (1, 0) is active on half the prompts with activation 2.0;
      decoder norms are (1, 1, 1) — flat profile.
    """
    target_feats = torch.zeros(n_prompts, n_layers, d_transcoder)
    # Feature (0, 0): every prompt active with amplitude 1.0.
    target_feats[:, 0, 0] = 1.0
    # Feature (0, 2): one prompt only, amplitude 3.0 (activity = 0.2).
    target_feats[0, 0, 2] = 3.0
    # Feature (1, 0): three out of five prompts active (activity = 0.6).
    target_feats[0, 1, 0] = 2.0
    target_feats[2, 1, 0] = 2.0
    target_feats[4, 1, 0] = 2.0

    denom_norms = torch.ones(n_prompts, n_layers)

    decoder_norms = []
    # Source layer 0: rising profile for feature 0 only.
    dec0 = torch.zeros(d_transcoder, n_layers)
    dec0[0] = torch.tensor([1.0, 2.0, 4.0, 8.0])
    dec0[1] = torch.tensor([0.1, 0.1, 0.1, 0.1])  # irrelevant, feature dormant
    dec0[2] = torch.tensor([0.5, 0.5, 0.5, 0.5])  # flat for the noisy feature
    decoder_norms.append(dec0)
    # Source layer 1: flat profile for feature 0.
    dec1 = torch.zeros(d_transcoder, n_layers - 1)
    dec1[0] = torch.tensor([1.0, 1.0, 1.0])
    decoder_norms.append(dec1)
    # Source layers 2 and 3: empty decoders (no active features).
    decoder_norms.append(torch.zeros(d_transcoder, n_layers - 2))
    decoder_norms.append(torch.zeros(d_transcoder, n_layers - 3))

    return target_feats, denom_norms, decoder_norms


def test_score_all_features_returns_only_active_features() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    scores = score_all_features(
        target_feats, denom, dec, normalization="mlp_out", activity_threshold=0.1
    )
    keys = {(s.source_layer, s.feature_idx) for s in scores}
    # Expected survivors: (0, 0), (0, 2) [activity=0.2 >= 0.1], (1, 0) [0.6].
    assert keys == {(0, 0), (0, 2), (1, 0)}


def test_score_all_features_rising_feature_has_positive_rising_score() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    scores = score_all_features(
        target_feats, denom, dec, normalization="mlp_out"
    )
    by_key = {(s.source_layer, s.feature_idx): s for s in scores}
    rising = by_key[(0, 0)]
    flat = by_key[(1, 0)]
    assert rising.rising_window_score > 0
    assert rising.slope_score > 0
    assert rising.peak_layer == 3  # max of (1, 2, 4, 8) is at offset 3 → layer 3
    # Flat feature at (1, 0): rising-window score and slope are both 0.
    assert flat.rising_window_score == pytest.approx(0.0, abs=1e-6)
    assert flat.slope_score == pytest.approx(0.0, abs=1e-6)


def test_score_all_features_filter_threshold_drops_features() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    # Raise threshold above 0.2 to drop the noisy (0, 2) feature.
    scores = score_all_features(
        target_feats, denom, dec, normalization="mlp_out", activity_threshold=0.5
    )
    keys = {(s.source_layer, s.feature_idx) for s in scores}
    assert keys == {(0, 0), (1, 0)}


def test_score_all_features_activity_fraction_matches_ground_truth() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    scores = score_all_features(
        target_feats, denom, dec, normalization="mlp_out", activity_threshold=0.1
    )
    by_key = {(s.source_layer, s.feature_idx): s for s in scores}
    assert by_key[(0, 0)].activity_fraction == pytest.approx(1.0)
    assert by_key[(0, 0)].n_active_prompts == 5
    assert by_key[(0, 2)].activity_fraction == pytest.approx(0.2)
    assert by_key[(0, 2)].n_active_prompts == 1
    assert by_key[(1, 0)].activity_fraction == pytest.approx(0.6)
    assert by_key[(1, 0)].n_active_prompts == 3


def test_score_all_features_rejects_shape_mismatch() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    bad_denom = torch.ones(target_feats.shape[0] + 1, target_feats.shape[1])
    with pytest.raises(ValueError):
        score_all_features(target_feats, bad_denom, dec, normalization="mlp_out")


def test_score_all_features_records_normalization_label() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    for label in ("mlp_out", "resid_post"):
        scores = score_all_features(
            target_feats, denom, dec, normalization=label  # type: ignore[arg-type]
        )
        assert all(s.normalization == label for s in scores)


def test_score_all_features_profile_matches_hand_computation() -> None:
    """For feature (0, 0) with activation 1 everywhere, denom all ones,
    and decoder norms (1, 2, 4, 8), the per-destination mean norm-ratio
    is exactly (1, 2, 4, 8). Verify end-to-end bookkeeping."""
    target_feats, denom, dec = _make_synthetic_inputs()
    scores = score_all_features(target_feats, denom, dec, normalization="mlp_out")
    s00 = next(s for s in scores if s.source_layer == 0 and s.feature_idx == 0)
    torch.testing.assert_close(s00.profile, torch.tensor([1.0, 2.0, 4.0, 8.0]))


# ---------------------------------------------------------------------------
# hit_list
# ---------------------------------------------------------------------------


def _mk(src: int, idx: int, rw: float, sl: float) -> FeatureScore:
    return FeatureScore(
        source_layer=src,
        feature_idx=idx,
        normalization="mlp_out",
        activity_fraction=1.0,
        n_active_prompts=10,
        rising_window_score=rw,
        rising_window_start=0,
        rising_window_end=0,
        slope_score=sl,
        peak_layer=0,
        mean_norm_ratio_at_peak=0.0,
        decoder_spread=0.5,
        profile=torch.zeros(1),
    )


def test_hit_list_rising_window_sorts_descending_and_truncates() -> None:
    scores = [_mk(0, i, rw=float(i), sl=0.0) for i in range(5)]
    top = hit_list(scores, k=3, policy="rising_window")
    assert [s.feature_idx for s in top] == [4, 3, 2]


def test_hit_list_slope_sorts_descending() -> None:
    scores = [_mk(0, i, rw=0.0, sl=float(i)) for i in range(4)]
    top = hit_list(scores, k=2, policy="slope")
    assert [s.feature_idx for s in top] == [3, 2]


def test_hit_list_mixed_combines_and_dedups() -> None:
    """Mixed takes half by rising-window + half by slope, de-duping."""
    # Features with idx=0,1,2,3: rw = 4,3,2,1  and  sl = 1,2,3,4
    # Top half by rw (k=4 → half=2): idx 0, 1
    # Fill by slope skipping 0,1: idx 3, 2
    scores = [
        _mk(0, i, rw=float(4 - i), sl=float(i + 1)) for i in range(4)
    ]
    top = hit_list(scores, k=4, policy="mixed")
    assert [s.feature_idx for s in top] == [0, 1, 3, 2]


def test_hit_list_unknown_policy_raises() -> None:
    with pytest.raises(ValueError):
        hit_list([_mk(0, 0, 0.0, 0.0)], k=1, policy="oops")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# save_hit_list_csv
# ---------------------------------------------------------------------------


def test_save_hit_list_csv_writes_expected_header_and_ranks(tmp_path: Path) -> None:
    hits = [
        _mk(3, 42, rw=0.9, sl=0.2),
        _mk(5, 7, rw=0.5, sl=0.8),
    ]
    out = tmp_path / "hits.csv"
    save_hit_list_csv(hits, out)

    with out.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["rank"] == "1"
    assert rows[0]["source_layer"] == "3"
    assert rows[0]["feature_idx"] == "42"
    assert rows[0]["normalization"] == "mlp_out"
    assert float(rows[0]["rising_window_score"]) == pytest.approx(0.9, abs=1e-6)
    assert rows[1]["rank"] == "2"


# ---------------------------------------------------------------------------
# per_prompt_norm_ratios
# ---------------------------------------------------------------------------


def test_per_prompt_norm_ratios_shape_and_values() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    # Feature (0, 0): activation = 1 on every prompt; denom = 1 everywhere;
    # decoder norms at source 0 for feat 0: (1, 2, 4, 8).
    # Expected per-prompt profile: (1, 2, 4, 8) on every row.
    out = per_prompt_norm_ratios(
        target_feats, denom, dec[0][0], source_layer=0, feature_idx=0
    )
    assert out.shape == (target_feats.shape[0], target_feats.shape[1])
    for row in out:
        torch.testing.assert_close(row, torch.tensor([1.0, 2.0, 4.0, 8.0]))


def test_per_prompt_norm_ratios_inactive_prompt_is_zero_row() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    # Feature (0, 2) is active only on prompt 0.
    out = per_prompt_norm_ratios(
        target_feats, denom, dec[0][2], source_layer=0, feature_idx=2
    )
    # Prompt 0: activation=3.0, dec=(0.5, 0.5, 0.5, 0.5) → row = (1.5, 1.5, 1.5, 1.5).
    torch.testing.assert_close(out[0], torch.tensor([1.5, 1.5, 1.5, 1.5]))
    # All other prompts: activation=0 → zero row.
    for i in range(1, target_feats.shape[0]):
        torch.testing.assert_close(out[i], torch.zeros(4))


def test_per_prompt_norm_ratios_respects_source_layer_offset() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    out = per_prompt_norm_ratios(
        target_feats, denom, dec[1][0], source_layer=1, feature_idx=0
    )
    # Profile length should be n_layers - source_layer.
    assert out.shape[1] == target_feats.shape[1] - 1


def test_per_prompt_norm_ratios_rejects_wrong_decoder_length() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    # dec[1] entries have length 3 (= n_layers - 1); passing one to source_layer=0
    # should fail.
    with pytest.raises(ValueError):
        per_prompt_norm_ratios(
            target_feats, denom, dec[1][0], source_layer=0, feature_idx=0
        )


def test_per_prompt_norm_ratios_rejects_wrong_denom_shape() -> None:
    target_feats, denom, dec = _make_synthetic_inputs()
    bad_denom = denom[:-1]
    with pytest.raises(ValueError):
        per_prompt_norm_ratios(
            target_feats, bad_denom, dec[0][0], source_layer=0, feature_idx=0
        )


def test_save_hit_list_csv_does_not_serialize_profile(tmp_path: Path) -> None:
    hit = _mk(0, 0, 1.0, 0.0)
    hit.profile = torch.tensor([0.1, 0.2, 0.3])
    out = tmp_path / "h.csv"
    save_hit_list_csv([hit], out)
    contents = out.read_text(encoding="utf-8")
    assert "profile" not in contents.lower()

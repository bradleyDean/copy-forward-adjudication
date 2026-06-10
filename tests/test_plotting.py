"""Smoke tests for ``reamp.plotting``.

Plotting has no mathematical contract worth pytest-asserting on (any
visual regression is caught by eyeballing the saved PNG) — these tests
only verify that each plot function builds a ``Figure`` without
exceptions on minimal synthetic inputs, and that ``save_path`` writes
a non-empty file in the expected location. That's enough to catch
import-level breakage (e.g. a renamed matplotlib API) in CI.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pytest
import torch

matplotlib.use("Agg")  # non-interactive backend for headless test runs
import matplotlib.pyplot as plt  # noqa: E402

from types import SimpleNamespace  # noqa: E402

from reamp.feature_scores import FeatureScore  # noqa: E402
from reamp.metrics import METRIC_NAMES, AggregatedMetrics, PerPromptMetrics  # noqa: E402
from reamp.plotting import (  # noqa: E402
    plot_feature_overlay,
    plot_feature_profile,
    plot_macro_scan,
    plot_per_prompt_strip,
    plot_recovery_by_subcategory,
    plot_recovery_fraction,
    plot_source_writer_heatmap,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_agg(n_prompts: int = 3, n_layers: int = 6) -> AggregatedMetrics:
    """Minimal ``AggregatedMetrics`` with all six metrics populated."""
    per_prompt = []
    for i in range(n_prompts):
        values = {
            name: torch.linspace(0.1 * (i + 1), 1.0, n_layers)
            for name in METRIC_NAMES
        }
        per_prompt.append(
            PerPromptMetrics(prompt=f"p{i}", target_pos=0, values=values)
        )
    mean = {
        name: torch.stack([p.values[name] for p in per_prompt]).mean(dim=0)
        for name in METRIC_NAMES
    }
    std = {
        name: torch.stack([p.values[name] for p in per_prompt]).std(dim=0)
        for name in METRIC_NAMES
    }
    return AggregatedMetrics(per_prompt=per_prompt, mean=mean, std=std)


def _make_score(source_layer: int = 2, n_layers: int = 6) -> FeatureScore:
    profile = torch.linspace(0.05, 0.4, n_layers - source_layer)
    return FeatureScore(
        source_layer=source_layer,
        feature_idx=123,
        normalization="mlp_out",
        activity_fraction=0.8,
        n_active_prompts=4,
        rising_window_score=0.07,
        rising_window_start=source_layer,
        rising_window_end=n_layers - 1,
        slope_score=0.04,
        peak_layer=n_layers - 1,
        mean_norm_ratio_at_peak=0.4,
        decoder_spread=0.85,
        profile=profile,
    )


# ---------------------------------------------------------------------------
# plot_feature_profile
# ---------------------------------------------------------------------------


def test_plot_feature_profile_builds_and_saves(tmp_path: Path) -> None:
    score = _make_score()
    n_layers = 6
    n_prompts = 5
    prof_len = n_layers - score.source_layer
    per_prompt_ratios = torch.rand(n_prompts, prof_len)
    # Zero out one row so "active fraction < 1" is exercised.
    per_prompt_ratios[2] = 0.0
    decoder_feature_norms = torch.linspace(1.0, 4.0, prof_len)

    out = tmp_path / "feature.png"
    fig = plot_feature_profile(
        score, per_prompt_ratios, decoder_feature_norms,
        categories=["A", "B", "A", "A", "B"],
        n_layers=n_layers,
        save_path=out,
    )
    assert isinstance(fig, plt.Figure)
    assert out.exists() and out.stat().st_size > 1000
    plt.close(fig)


def test_plot_feature_profile_without_categories() -> None:
    score = _make_score()
    prof_len = len(score.profile)
    per_prompt_ratios = torch.rand(4, prof_len)
    decoder_feature_norms = torch.rand(prof_len) + 1.0
    fig = plot_feature_profile(
        score, per_prompt_ratios, decoder_feature_norms,
    )
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_feature_profile_all_inactive_prompts() -> None:
    """Degenerate case: no active prompts — figure should still build."""
    score = _make_score()
    prof_len = len(score.profile)
    per_prompt_ratios = torch.zeros(3, prof_len)
    decoder_feature_norms = torch.rand(prof_len) + 1.0
    fig = plot_feature_profile(
        score, per_prompt_ratios, decoder_feature_norms,
    )
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_feature_profile_rejects_per_prompt_length_mismatch() -> None:
    score = _make_score()
    bad = torch.rand(3, len(score.profile) + 1)
    dec = torch.rand(len(score.profile))
    with pytest.raises(ValueError):
        plot_feature_profile(score, bad, dec)


def test_plot_feature_profile_rejects_decoder_length_mismatch() -> None:
    score = _make_score()
    good = torch.rand(3, len(score.profile))
    bad_dec = torch.rand(len(score.profile) + 1)
    with pytest.raises(ValueError):
        plot_feature_profile(score, good, bad_dec)


def test_plot_feature_profile_rejects_wrong_categories_length() -> None:
    score = _make_score()
    per_prompt = torch.rand(3, len(score.profile))
    dec = torch.rand(len(score.profile))
    with pytest.raises(ValueError):
        plot_feature_profile(
            score, per_prompt, dec, categories=["A", "B"]
        )


# ---------------------------------------------------------------------------
# plot_feature_overlay
# ---------------------------------------------------------------------------


def test_plot_feature_overlay_builds_and_saves(tmp_path: Path) -> None:
    agg = _make_agg(n_layers=6)
    scores = [_make_score(source_layer=s) for s in (0, 2, 4)]
    out = tmp_path / "overlay.png"
    fig = plot_feature_overlay(
        agg, scores, metrics=("MCR", "MRC", "SRC"), save_path=out
    )
    assert isinstance(fig, plt.Figure)
    assert out.exists() and out.stat().st_size > 1000
    # 3 rows × 3 cols = 9 primary axes (twinx adds shadows that count too,
    # so just check >= n_rows * n_cols).
    assert len(fig.axes) >= 9
    plt.close(fig)


def test_plot_feature_overlay_empty_features_builds(tmp_path: Path) -> None:
    agg = _make_agg()
    fig = plot_feature_overlay(agg, [])
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_feature_overlay_rejects_unknown_metric() -> None:
    agg = _make_agg()
    with pytest.raises(ValueError):
        plot_feature_overlay(agg, [_make_score()], metrics=("MCR", "NOPE"))


def test_plot_feature_overlay_rejects_missing_metric_in_agg() -> None:
    agg = _make_agg()
    del agg.mean["MCR"]
    with pytest.raises(ValueError):
        plot_feature_overlay(agg, [_make_score()], metrics=("MCR",))


# ---------------------------------------------------------------------------
# Phase 0a regression smoke tests (plot_macro_scan, plot_per_prompt_strip)
# ---------------------------------------------------------------------------


def test_plot_macro_scan_still_builds() -> None:
    """Guard Phase 0a plots against accidental breakage during Phase 0b edits."""
    agg = _make_agg()
    fig = plot_macro_scan(agg, title="smoke")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_per_prompt_strip_still_builds() -> None:
    agg = _make_agg()
    fig = plot_per_prompt_strip(agg, metric="MCR",
                                categories=["A", "B", "A"])
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Phase 1: plot_recovery_fraction + plot_recovery_by_subcategory
# ---------------------------------------------------------------------------


def _fake_patching_result(
    *,
    candidate_id: str = "C0",
    category_id: str = "cat",
    n_layers: int = 6,
    peak_layer: int = 2,
    peak_recovery: float = 0.7,
    direct_effect_scale: float = 1.0,
):
    """Duck-typed :class:`PatchingResult` shim — the plotting code only
    reads ``recovery_fraction``, ``direct_effect``, ``candidate_id``,
    and ``category_id``, so we can avoid building the full dataclass
    here.
    """
    rec = torch.zeros(n_layers, dtype=torch.float32)
    rec[peak_layer] = peak_recovery
    de = rec * direct_effect_scale
    return SimpleNamespace(
        candidate_id=candidate_id,
        category_id=category_id,
        recovery_fraction=rec,
        direct_effect=de,
    )


def test_plot_recovery_fraction_smoke(tmp_path: Path) -> None:
    """Synthesize 2 pairs per candidate × 2 candidates and verify the
    figure builds, saves, and has at least n_panels primary axes
    (twin axes from ``twinx`` add more).
    """
    results = {
        "C1": [
            _fake_patching_result(candidate_id="C1", peak_layer=2, peak_recovery=0.6),
            _fake_patching_result(candidate_id="C1", peak_layer=2, peak_recovery=0.8),
        ],
        "C2": [
            _fake_patching_result(candidate_id="C2", peak_layer=4, peak_recovery=0.4,
                                  direct_effect_scale=2.0),
            _fake_patching_result(candidate_id="C2", peak_layer=4, peak_recovery=0.5,
                                  direct_effect_scale=2.0),
        ],
    }
    out = tmp_path / "fig3_recovery.png"
    fig = plot_recovery_fraction(
        results,
        candidate_meta={
            "C1": {"label": "literal-is", "quality_score": 0.81},
            "C2": {"label": "equals-after-number", "quality_score": 0.74},
        },
        save_path=out,
    )
    assert isinstance(fig, plt.Figure)
    assert out.exists() and out.stat().st_size > 1000
    # Two panels + two twin axes = 4; allow more if matplotlib internals add any.
    assert len(fig.axes) >= 4
    plt.close(fig)


def test_plot_recovery_handles_single_candidate() -> None:
    """Single-entry ``results_by_candidate`` produces a one-panel figure
    without panel-loop crash; ``squeeze=False`` keeps ``axes`` 2-D so
    the row index always works.
    """
    results = {
        "C2": [_fake_patching_result(candidate_id="C2", peak_layer=3)],
    }
    fig = plot_recovery_fraction(results)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_recovery_fraction_handles_empty_per_candidate_list() -> None:
    """A candidate filtered to zero pairs renders a placeholder panel
    instead of crashing — the soft-warning case from
    :file:`phase_1.md` Step 6 Part G.
    """
    results: dict = {
        "C1": [_fake_patching_result(candidate_id="C1", peak_layer=2)],
        "C2": [],
    }
    # n_layers must be inferable from the non-empty list.
    fig = plot_recovery_fraction(results)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_recovery_fraction_rejects_empty_input() -> None:
    """Loud failure on ``{}`` rather than producing an empty figure
    that the writeup might silently include.
    """
    with pytest.raises(ValueError, match="empty"):
        plot_recovery_fraction({})


def test_plot_recovery_fraction_layer_mismatch_raises() -> None:
    """Two pairs for the same candidate with different
    ``n_layers`` is a hard error — the dataset is internally
    inconsistent and patching results from different model loads have
    been mixed.
    """
    results = {
        "C1": [
            _fake_patching_result(candidate_id="C1", n_layers=6),
        ]
    }
    with pytest.raises(ValueError, match="length"):
        plot_recovery_fraction(results, n_layers=8)


def test_plot_recovery_by_subcategory_smoke(tmp_path: Path) -> None:
    """C3-style carry / no_carry split renders without error on a
    mixed-label list and saves a non-empty PNG.
    """
    results = [
        _fake_patching_result(candidate_id="C3", peak_layer=3, peak_recovery=0.6),
        _fake_patching_result(candidate_id="C3", peak_layer=3, peak_recovery=0.4),
        _fake_patching_result(candidate_id="C3", peak_layer=2, peak_recovery=0.5),
        _fake_patching_result(candidate_id="C3", peak_layer=2, peak_recovery=0.3),
    ]
    subcats = ["carry", "carry", "no_carry", "no_carry"]
    out = tmp_path / "c3_carry_split.png"
    fig = plot_recovery_by_subcategory(
        results, subcats,
        candidate_id="C3", candidate_label="equals-after-variable",
        save_path=out,
    )
    assert isinstance(fig, plt.Figure)
    assert out.exists() and out.stat().st_size > 1000
    plt.close(fig)


def test_plot_recovery_by_subcategory_skips_blank_labels() -> None:
    """Pairs whose subcategory label is ``None`` or empty are silently
    dropped (the metadata-key-missing case); the function does not
    raise just because a subset of the input is unlabeled.
    """
    results = [
        _fake_patching_result(peak_layer=2),
        _fake_patching_result(peak_layer=3),
        _fake_patching_result(peak_layer=4),
    ]
    subcats = ["carry", None, ""]  # type: ignore[list-item]
    fig = plot_recovery_by_subcategory(results, subcats)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_recovery_by_subcategory_length_mismatch_raises() -> None:
    results = [_fake_patching_result(), _fake_patching_result()]
    with pytest.raises(ValueError, match="does not match"):
        plot_recovery_by_subcategory(results, ["carry"])


def test_plot_recovery_by_subcategory_all_blank_raises() -> None:
    results = [_fake_patching_result(), _fake_patching_result()]
    with pytest.raises(ValueError, match="non-empty"):
        plot_recovery_by_subcategory(results, [None, ""])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# Phase 1 stretch / Phase 2: plot_source_writer_heatmap
# ---------------------------------------------------------------------------


def _fake_path_patching_result(
    *,
    candidate_id: str = "C0",
    pair_idx: int = 0,
    source_layers: tuple[int, ...] = (0, 1, 2, 3),
    writer_layers: tuple[int, ...] = (3, 4),
    fill_value: float = 0.3,
):
    """Duck-typed :class:`PathPatchingResult` shim. The plotting code
    only reads ``recovery_fraction``, ``source_layers``,
    ``writer_layers``, and ``pair_idx`` (for the grid-mismatch error
    message). Cells with ``i >= j`` are NaN to mirror the real result.
    """
    n_s, n_w = len(source_layers), len(writer_layers)
    rec = torch.full((n_s, n_w), fill_value, dtype=torch.float32)
    for s_idx, i in enumerate(source_layers):
        for w_idx, j in enumerate(writer_layers):
            if i >= j:
                rec[s_idx, w_idx] = float("nan")
    return SimpleNamespace(
        candidate_id=candidate_id,
        pair_idx=pair_idx,
        recovery_fraction=rec,
        source_layers=source_layers,
        writer_layers=writer_layers,
    )


def test_plot_source_writer_heatmap_smoke(tmp_path: Path) -> None:
    """Synthesize 3 pairs per candidate × 2 candidates and verify the
    figure builds, saves, and has at least one axis per panel plus a
    colorbar axis.
    """
    results = {
        "C1": [
            _fake_path_patching_result(
                candidate_id="C1", pair_idx=k, fill_value=0.4 + 0.05 * k
            )
            for k in range(3)
        ],
        "C2": [
            _fake_path_patching_result(
                candidate_id="C2",
                pair_idx=k,
                source_layers=(0, 1, 2),
                writer_layers=(2, 3),
                fill_value=0.2 + 0.05 * k,
            )
            for k in range(3)
        ],
    }
    out = tmp_path / "fig4_source_writer.png"
    fig = plot_source_writer_heatmap(
        results,
        candidate_meta={
            "C1": {
                "label": "literal-is",
                "primary_category": "no_is_present",
                "quality_score": 1.0,
            },
            "C2": {
                "label": "equals-after-number",
                "primary_category": "variable_equals",
                "quality_score": 0.79,
            },
        },
        save_path=out,
    )
    assert isinstance(fig, plt.Figure)
    assert out.exists() and out.stat().st_size > 1000
    # 2 heatmap axes + 1 colorbar axis = 3.
    assert len(fig.axes) >= 3
    plt.close(fig)


def test_plot_source_writer_heatmap_handles_single_candidate(
    tmp_path: Path,
) -> None:
    results = {
        "C2": [
            _fake_path_patching_result(candidate_id="C2", pair_idx=0),
        ]
    }
    fig = plot_source_writer_heatmap(results)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_source_writer_heatmap_rejects_empty_input() -> None:
    """Loud failure on ``{}``."""
    with pytest.raises(ValueError, match="empty"):
        plot_source_writer_heatmap({})


def test_plot_source_writer_heatmap_rejects_empty_candidate_list() -> None:
    """A candidate with an empty results list is a caller bug — every
    candidate must have at least one pair to define the grid.
    """
    with pytest.raises(ValueError, match="no\\s+results"):
        plot_source_writer_heatmap({"C1": []})


def test_plot_source_writer_heatmap_rejects_grid_mismatch() -> None:
    """Two pairs at the same candidate with different
    ``(source_layers, writer_layers)`` grids must raise — the
    aggregator can't average over inconsistent grids.
    """
    results = {
        "C1": [
            _fake_path_patching_result(
                candidate_id="C1",
                pair_idx=0,
                source_layers=(0, 1, 2),
                writer_layers=(2, 3),
            ),
            _fake_path_patching_result(
                candidate_id="C1",
                pair_idx=1,
                source_layers=(0, 1, 2, 3),
                writer_layers=(2, 3),
            ),
        ]
    }
    with pytest.raises(ValueError, match="grid disagrees"):
        plot_source_writer_heatmap(results)


def test_plot_source_writer_heatmap_renders_nan_cells_grey() -> None:
    """Cells with ``i >= j`` are NaN in the synthetic fixture; the
    function must build without exception and the underlying
    ``imshow`` artist must mask them.
    """
    results = {
        "C1": [
            _fake_path_patching_result(
                candidate_id="C1",
                pair_idx=0,
                source_layers=(0, 1, 2, 3, 4),
                writer_layers=(2, 3, 4),
            )
        ]
    }
    fig = plot_source_writer_heatmap(results, annotate=False)
    images = [
        a for ax in fig.axes for a in ax.get_images()
    ]
    assert images, "expected at least one imshow artist"
    arr = images[0].get_array()
    assert hasattr(arr, "mask")
    assert bool(arr.mask.any()), "expected at least one masked NaN cell"
    plt.close(fig)

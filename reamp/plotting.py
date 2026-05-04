"""Plotting helpers for all phases of the project.

One module-level entry point per writeup figure; each accepts tensors
/ dataclasses (driver scripts handle path resolution) and optionally
writes a PNG (``dpi=200``, ``bbox_inches="tight"``) next to returning
the ``Figure``. Figure-level interpretations in the
writeup, Section 5 ("Results").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from reamp.feature_scores import FeatureScore
from reamp.metrics import METRIC_NAMES, AggregatedMetrics

_RATIO_METRICS: list[tuple[str, str]] = [
    ("SCR", "SCR"),
    ("MCR", "MCR"),
    ("ACR", "ACR"),
]
_COSINE_METRICS: list[tuple[str, str]] = [
    ("SRC", "SRC"),
    ("MRC", "MRC"),
    ("ARC", "ARC"),
]


def _prepare_save_path(save_path: str | Path | None) -> Path | None:
    """Resolve ``save_path`` to a ``Path`` and ensure its parent dir exists."""
    if save_path is None:
        return None
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _as_np(t: torch.Tensor) -> np.ndarray:
    """Move a tensor to CPU float32 numpy for matplotlib consumption."""
    return t.detach().to(dtype=torch.float32, device="cpu").numpy()


def plot_macro_scan(
    agg: AggregatedMetrics,
    title: str,
    save_path: str | Path | None = None,
    ylim_left: tuple[float, float] | None = None,
    ylim_right: tuple[float, float] | None = None,
) -> plt.Figure:
    """Render the two-panel macro-scan figure (ratios + cosines) from ``agg``.  """
    assert all(name in agg.mean and name in agg.std for name in METRIC_NAMES), (
        "AggregatedMetrics is missing one of the expected metric keys"
    )

    n_layers = int(agg.mean["SCR"].shape[0])
    xs = np.arange(n_layers)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)

    # Left: contribution ratios.
    for name, label in _RATIO_METRICS:
        mean = _as_np(agg.mean[name])
        std = _as_np(agg.std[name])
        (line,) = axes[0].plot(xs, mean, label=label, linewidth=1.6)
        axes[0].fill_between(xs, mean - std, mean + std,
                             color=line.get_color(), alpha=0.18)
    axes[0].axhline(1.0, color="k", linewidth=0.5, linestyle="--", alpha=0.6)
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("contribution ratio")
    axes[0].set_title("Contribution ratios")
    axes[0].legend(loc="best", frameon=False)
    axes[0].grid(True, linestyle=":", alpha=0.35)
    if ylim_left is not None:
        axes[0].set_ylim(*ylim_left)

    # Right: cosine similarities.
    for name, label in _COSINE_METRICS:
        mean = _as_np(agg.mean[name])
        std = _as_np(agg.std[name])
        (line,) = axes[1].plot(xs, mean, label=label, linewidth=1.6)
        axes[1].fill_between(xs, mean - std, mean + std,
                             color=line.get_color(), alpha=0.18)
    axes[1].axhline(0.0, color="k", linewidth=0.5, linestyle="--", alpha=0.6)
    axes[1].set_xlabel("layer")
    axes[1].set_ylabel("cosine similarity")
    axes[1].set_title("Cosine similarities")
    axes[1].legend(loc="best", frameon=False)
    axes[1].grid(True, linestyle=":", alpha=0.35)
    if ylim_right is not None:
        axes[1].set_ylim(*ylim_right)

    fig.suptitle(title)
    fig.tight_layout()

    path = _prepare_save_path(save_path)
    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=200)

    return fig


def _category_color_map(categories: list[str]) -> dict[str, tuple]:
    """Deterministic color mapping.

    Sorting by name makes the mapping stable across runs and across
    plot functions, so e.g. ``arith_2d`` gets the same color in every
    plot.
    """
    unique_cats = sorted(set(categories))
    cmap = plt.get_cmap("tab10")
    return {cat: cmap(i % 10) for i, cat in enumerate(unique_cats)}


def plot_per_prompt_strip(
    agg: AggregatedMetrics,
    metric: str,
    save_path: str | Path | None = None,
    categories: list[str] | None = None,
    show_per_category_trend: bool = True,
    show_overall_mean: bool = True,
    jitter: float = 0.18,
    seed: int = 0,
) -> plt.Figure:
    """Per-prompt strip plot of a single metric across all layers.

    One dot per prompt per layer. Horizontal jitter is applied so the dots at
    each layer don't collapse into a single vertical line.

    Dots colored by category with a legend. """
    if metric not in METRIC_NAMES:
        raise ValueError(
            f"metric must be one of {METRIC_NAMES}, got {metric!r}"
        )

    n_prompts = len(agg.per_prompt)
    if n_prompts == 0:
        raise ValueError("agg.per_prompt is empty; nothing to plot")

    values = np.stack(
        [_as_np(p.values[metric]) for p in agg.per_prompt], axis=0
    )  # (n_prompts, n_layers)
    n_layers = values.shape[1]
    xs = np.arange(n_layers)

    rng = np.random.default_rng(seed)
    jitter_offsets = rng.uniform(-jitter, jitter, size=values.shape)
    xs_grid = xs[None, :] + jitter_offsets  # (n_prompts, n_layers)

    fig, ax = plt.subplots(figsize=(12, 4))

    cat_to_color: dict[str, tuple] = {}
    if categories is not None:
        if len(categories) != n_prompts:
            raise ValueError(
                f"categories length {len(categories)} does not match "
                f"n_prompts {n_prompts}"
            )
        cat_to_color = _category_color_map(categories)
        for cat in sorted(cat_to_color):
            idx = [i for i, c in enumerate(categories) if c == cat]
            ax.scatter(
                xs_grid[idx].ravel(),
                values[idx].ravel(),
                s=12,
                alpha=0.45,
                color=cat_to_color[cat],
                label=f"{cat} (n={len(idx)})",
                edgecolors="none",
            )
    else:
        ax.scatter(
            xs_grid.ravel(),
            values.ravel(),
            s=12,
            alpha=0.55,
            color="tab:blue",
            edgecolors="none",
        )

    if categories is not None and show_per_category_trend:
        for cat in sorted(cat_to_color):
            idx = [i for i, c in enumerate(categories) if c == cat]
            if len(idx) == 0:
                continue
            cat_mean = values[idx].mean(axis=0)
            ax.plot(
                xs, cat_mean,
                color=cat_to_color[cat],
                linewidth=1.8,
                label=f"{cat} mean",
            )

    if categories is None:
        # Single global mean (solid black), unchanged from the original API.
        ax.plot(
            xs, _as_np(agg.mean[metric]),
            color="black", linewidth=1.4, label="mean",
        )
    elif show_overall_mean:
        # With categories present, draw overall mean as a thin dashed
        ax.plot(
            xs, _as_np(agg.mean[metric]),
            color="black", linewidth=1.0, linestyle="--",
            alpha=0.75, label="overall mean",
        )

    ax.axhline(0.0 if metric in {"SRC", "MRC", "ARC"} else 1.0,
               color="k", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.set_xlabel("layer")
    ax.set_ylabel(metric)
    ax.set_title(f"Per-prompt {metric} across layers (n={n_prompts} prompts)")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="best", frameon=False, ncol=2 if categories is not None else 1)

    fig.tight_layout()

    path = _prepare_save_path(save_path)
    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=200)

    return fig



# Phase 0b: per-feature + overlay plots



def _feature_label(score: FeatureScore) -> str:
    """Canonical display label: ``F(s=14, f=10027)``."""
    return f"F(s={score.source_layer}, f={score.feature_idx})"


def plot_feature_profile(
    score: FeatureScore,
    per_prompt_ratios: torch.Tensor,
    decoder_feature_norms: torch.Tensor,
    categories: list[str] | None = None,
    n_layers: int | None = None,
    jitter: float = 0.18,
    seed: int = 0,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Two-panel single-feature figure (Phase 0b per-feature view).

    Top panel:
        Per-prompt norm-ratio dots (colored by category, if provided),
        with mean over active prompts as a thick black line and a
        +/-1 std band across active prompts. X-axis --> destination
        layers ``source_layer .. n_layers - 1``, earlier layers
        left blank.

    Bottom panel:
        Decoder L2 norms as a bar plot over the
        same x-range. Rising-window ``[start, end]`` shaded
        gray. The peak-layer (argmax of the mean norm-ratio
        profile) gets a vertical dashed line.

    Parameters
    ----------
    score
        :class:`FeatureScore` for the feature to plot. 
    per_prompt_ratios
        ``(n_prompts, n_layers - source_layer)`` fp32 tensor. Typically
        produced by :func:`reamp.feature_scores.per_prompt_norm_ratios`.

    decoder_feature_norms
        ``(n_layers - source_layer,)`` fp32 tensor of the feature's
        decoder-vector L2 norms at each destination layer.
    categories
        Optional per-prompt category labels for dot coloring. Must be
        aligned with ``per_prompt_ratios``' first axis.
    n_layers
        Total layer count.
    jitter, seed
        Horizontal jitter for the per-prompt dots, similar to 
        :func:`plot_per_prompt_strip`.
    save_path
        Where to save the PNG.
    """
    source_layer = score.source_layer
    profile = score.profile.detach().to(dtype=torch.float32, device="cpu").numpy()
    profile_len = profile.shape[0]
    if n_layers is None:
        n_layers = source_layer + profile_len

    per_prompt_np = _as_np(per_prompt_ratios)
    if per_prompt_np.shape[1] != profile_len:
        raise ValueError(
            f"per_prompt_ratios has {per_prompt_np.shape[1]} destination "
            f"layers; expected {profile_len} (len of score.profile)"
        )

    n_prompts_total = per_prompt_np.shape[0]
    if categories is not None and len(categories) != n_prompts_total:
        raise ValueError(
            f"categories length {len(categories)} does not match "
            f"n_prompts {n_prompts_total}"
        )

    # "Active" = row has at least one nonzero entry.
    active_mask = (per_prompt_np != 0).any(axis=1)
    n_active = int(active_mask.sum())

    dest_xs = np.arange(source_layer, source_layer + profile_len)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11, 6), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )

    # Top: per-prompt strip + mean + std band over active prompts
    rng = np.random.default_rng(seed)
    xs_grid = dest_xs[None, :] + rng.uniform(
        -jitter, jitter, size=per_prompt_np.shape
    )

    if categories is not None:
        active_categories = [categories[i] for i, keep in enumerate(active_mask) if keep]
        cat_to_color = _category_color_map(active_categories) if active_categories else {}
        for cat in sorted(cat_to_color):
            idx = [
                i for i, (c, keep) in enumerate(zip(categories, active_mask))
                if keep and c == cat
            ]
            if not idx:
                continue
            ax_top.scatter(
                xs_grid[idx].ravel(),
                per_prompt_np[idx].ravel(),
                s=14, alpha=0.45, color=cat_to_color[cat],
                label=f"{cat} (n={len(idx)})",
                edgecolors="none",
            )
    elif n_active > 0:
        ax_top.scatter(
            xs_grid[active_mask].ravel(),
            per_prompt_np[active_mask].ravel(),
            s=14, alpha=0.55, color="tab:blue", edgecolors="none",
        )

    if n_active > 0:
        active_rows = per_prompt_np[active_mask]
        mean_active = active_rows.mean(axis=0)
        std_active = (
            active_rows.std(axis=0, ddof=0) if n_active > 1 else np.zeros(profile_len)
        )
        ax_top.plot(dest_xs, mean_active, color="black", linewidth=1.8,
                    label=f"mean (n_active={n_active})")
        ax_top.fill_between(
            dest_xs, mean_active - std_active, mean_active + std_active,
            color="black", alpha=0.12, label="+/-1 std",
        )
        # Sanity check - our computed mean should agree with score.profile
        # to within float roundoff. if it doesn't, the caller passed a
        # mismatched denominator.
        if not np.allclose(mean_active, profile, rtol=1e-3, atol=1e-5):
            ax_top.text(
                0.02, 0.95,
                "warning: recomputed mean disagrees with score.profile",
                transform=ax_top.transAxes, color="crimson",
                fontsize=8, verticalalignment="top",
            )

    ax_top.set_xlim(-0.5, n_layers - 0.5)
    ax_top.set_ylabel("norm-ratio (target position)")
    ax_top.set_title(
        f"{_feature_label(score)}  |  "
        f"norm={score.normalization}  |  "
        f"activity={score.activity_fraction:.2f}  |  "
        f"rw={score.rising_window_score:.4f} over "
        f"[{score.rising_window_start}, {score.rising_window_end}]  |  "
        f"peak=L{score.peak_layer}  |  "
        f"decoder_spread={score.decoder_spread:.3f}"
    )
    ax_top.grid(True, linestyle=":", alpha=0.35)
    if ax_top.get_legend_handles_labels()[0]:
        ax_top.legend(loc="best", frameon=False, fontsize=8, ncol=2)

    # Shade the rising window (absolute layer coords) on the top panel too
    if score.rising_window_end >= score.rising_window_start:
        ax_top.axvspan(
            score.rising_window_start - 0.4,
            score.rising_window_end + 0.4,
            color="gray", alpha=0.08, zorder=0,
        )
    ax_top.axvline(score.peak_layer, color="tab:red",
                   linestyle=":", linewidth=1.2, alpha=0.7)

    # Bottom: decoder-norm bar plot
    dec_np = _as_np(decoder_feature_norms)
    if dec_np.shape[0] != profile_len:
        raise ValueError(
            f"decoder_feature_norms length {dec_np.shape[0]}; expected {profile_len}"
        )
    ax_bot.bar(dest_xs, dec_np, width=0.7, color="tab:blue", alpha=0.75,
               label="||w_dec||")
    if score.rising_window_end >= score.rising_window_start:
        ax_bot.axvspan(
            score.rising_window_start - 0.4,
            score.rising_window_end + 0.4,
            color="gray", alpha=0.20, zorder=0,
            label=f"rising window [{score.rising_window_start}, "
                  f"{score.rising_window_end}]",
        )
    ax_bot.axvline(score.peak_layer, color="tab:red",
                   linestyle="--", linewidth=1.2,
                   label=f"peak L{score.peak_layer}")
    ax_bot.set_xlim(-0.5, n_layers - 0.5)
    ax_bot.set_xlabel("destination layer")
    ax_bot.set_ylabel("||w_dec(s->ℓ,f)||")
    ax_bot.grid(True, linestyle=":", alpha=0.35)
    ax_bot.legend(loc="best", frameon=False, fontsize=8)

    fig.tight_layout()

    path = _prepare_save_path(save_path)
    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=200)

    return fig


# Phase 1: recovery-fraction bars (Figure 3)

# Bar color thresholds and palette. 
_RECOVERY_NEUTRAL_BAND: float = 0.05
_RECOVERY_WRITER_COLOR: str = "tab:blue"
_RECOVERY_ANTIWRITER_COLOR: str = "tab:red"
_RECOVERY_NEUTRAL_COLOR: str = "lightgrey"


def _stack_recovery(results: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(recovery_array, direct_effect_array)`` of shape
    ``(n_pairs, n_layers)`` from a list of :class:`PatchingResult`'s.

    ``Sequence[Any]`` rather than the strict type so notebooks /
    callers that pass ``SimpleNamespace`` shims work without importing 
    the dataclass. The required duck-typed attrs are ``recovery_fraction`` and 
    ``direct_effect``, each a 1-D tensor of length ``n_layers``.
    """
    rec_rows = [_as_np(r.recovery_fraction) for r in results]
    de_rows = [_as_np(r.direct_effect) for r in results]
    return np.stack(rec_rows, axis=0), np.stack(de_rows, axis=0)


def _bar_colors_by_sign(values: np.ndarray) -> list[str]:
    """Map each bar's value to its color via the writer / neutral / anti-
    writer scheme. ``values`` is the per-layer mean recovery fraction.
    """
    colors: list[str] = []
    for v in values:
        if abs(v) < _RECOVERY_NEUTRAL_BAND:
            colors.append(_RECOVERY_NEUTRAL_COLOR)
        elif v >= 0.0:
            colors.append(_RECOVERY_WRITER_COLOR)
        else:
            colors.append(_RECOVERY_ANTIWRITER_COLOR)
    return colors


def _peak_writer_layer(mean_recovery: np.ndarray) -> tuple[int, float]:
    """``(peak_layer, peak_recovery)`` from a per-layer mean array."""
    idx = int(np.argmax(mean_recovery))
    return idx, float(mean_recovery[idx])


def _format_panel_subtitle(
    candidate_id: str,
    label: str | None,
    category_id: str | None,
    n_pairs: int,
    quality_score: float | None,
    peak_layer: int,
    peak_recovery: float,
) -> str:
    """Build the per-panel subtitle string for Phase 1 plots."""
    parts: list[str] = []
    head = candidate_id
    if label:
        head = f"{candidate_id} - {label}"
    parts.append(head)
    if category_id:
        parts.append(f"category={category_id}")
    parts.append(f"n_pairs={n_pairs}")
    if quality_score is not None:
        parts.append(f"quality_score={quality_score:.2f}")
    parts.append(f"peak writer L{peak_layer} (avg r={peak_recovery:.2f})")
    return " | ".join(parts)


def plot_recovery_fraction(
    results_by_candidate: dict[str, Sequence[Any]],
    *,
    candidate_meta: dict[str, dict[str, Any]] | None = None,
    n_layers: int | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Phase 1 Figure 3 - multi-panel per-candidate recovery-fraction bars.

    One panel per ``(candidate_id, results_list)`` entry, stacked
    vertically (shared x-axis = layer index). Bars are the cross-pair
    mean ``recovery_fraction`` per layer; error bars are +/-1 std across
    pairs, bar color encodes sign. Two horizontal dashed
    reference lines for each panel: ``r = 1.0`` (full recovery) and
    ``r = 0.0`` (no effect).

    Thin grey line on a twin y-axis (right) overlays the cross-pair
    mean raw ``direct_effect`` at each layer, in logit-diff units. 

    Parameters
    ----------
    results_by_candidate
        ``{candidate_id: list[PatchingResult]}``. Each list should
        already be filtered to the candidate's chosen 
        :class:`ContrastCategory`.
    candidate_meta
        Optional ``{candidate_id: {"label": str | None,
        "quality_score": float | None}}`` for subtitle decoration.
    n_layers
        Total layer count for the x-axis.
    save_path
        PNG destination. """

    if not results_by_candidate:
        raise ValueError(
            "plot_recovery_fraction: results_by_candidate is empty; "
            "nothing to plot"
        )

    if n_layers is None:
        for results in results_by_candidate.values():
            if len(results) > 0:
                n_layers = int(results[0].recovery_fraction.shape[0])
                break
        if n_layers is None:
            raise ValueError(
                "plot_recovery_fraction: every candidate's results list "
                "is empty and n_layers was not provided"
            )

    candidate_ids = list(results_by_candidate.keys())
    n_panels = len(candidate_ids)
    fig, axes = plt.subplots(
        n_panels, 1,
        figsize=(12, 2.8 * n_panels + 0.6),
        sharex=True, squeeze=False,
    )
    xs = np.arange(n_layers)

    for row, cid in enumerate(candidate_ids):
        ax = axes[row, 0]
        results = list(results_by_candidate[cid])
        meta = (candidate_meta or {}).get(cid, {})
        label = meta.get("label")
        quality_score = meta.get("quality_score")

        if not results:
            ax.text(
                0.5, 0.5, f"{cid}: no surviving pairs",
                transform=ax.transAxes, ha="center", va="center", color="gray",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        rec, de = _stack_recovery(results)
        if rec.shape[1] != n_layers:
            raise ValueError(
                f"plot_recovery_fraction: candidate {cid!r} has "
                f"recovery_fraction of length {rec.shape[1]}; expected "
                f"{n_layers}"
            )

        n_pairs = rec.shape[0]
        mean_rec = rec.mean(axis=0)
        std_rec = rec.std(axis=0, ddof=1) if n_pairs >= 2 else np.zeros_like(mean_rec)
        mean_de = de.mean(axis=0)
        peak_layer, peak_rec = _peak_writer_layer(mean_rec)

        cat_ids = {r.category_id for r in results}
        category_id = next(iter(cat_ids)) if len(cat_ids) == 1 else None

        bar_colors = _bar_colors_by_sign(mean_rec)
        ax.bar(
            xs, mean_rec, width=0.78,
            color=bar_colors, edgecolor="black", linewidth=0.4,
        )
        ax.errorbar(
            xs, mean_rec, yerr=std_rec,
            fmt="none", ecolor="black", elinewidth=0.7, capsize=2.0, alpha=0.7,
        )
        ax.axhline(1.0, color="k", linewidth=0.5, linestyle="--", alpha=0.5)
        ax.axhline(0.0, color="k", linewidth=0.6, linestyle="-", alpha=0.5)

        # Twin y-axis: cross-pair mean raw direct effect (logit-diff units).
        ax2 = ax.twinx()
        ax2.plot(
            xs, mean_de,
            color="dimgray", linewidth=1.0, alpha=0.55,
            label="mean direct effect",
        )
        ax2.tick_params(axis="y", colors="dimgray", labelsize=8)
        ax2.set_ylabel("direct effect (logit diff)", color="dimgray", fontsize=9)

        ax.set_ylabel("recovery fraction")
        ax.set_xlim(-0.5, n_layers - 0.5)
        ax.grid(True, axis="y", linestyle=":", alpha=0.35)
        ax.set_title(
            _format_panel_subtitle(
                candidate_id=cid,
                label=label,
                category_id=category_id,
                n_pairs=n_pairs,
                quality_score=quality_score,
                peak_layer=peak_layer,
                peak_recovery=peak_rec,
            ),
            fontsize=10,
        )

    axes[-1, 0].set_xlabel("layer")
    fig.suptitle("Phase 1 Fig 3 - direct-effect activation patching: per-layer recovery fraction")
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    path = _prepare_save_path(save_path)
    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=200)

    return fig


# Phase 2 (MLP-only path-patching): source -> writer heatmap (Figure 4)


def _stack_path_recovery(
    results: Sequence[Any],
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    """``(recovery_array, source_layers, writer_layers)`` from a list of
    :class:`PathPatchingResult`'s.

    The returned ``recovery_array`` has shape
    ``(n_pairs, n_sources, n_writers)`` and the layer-index tuples
    follow the first result (all results in the list must agree on the
    grid.
    """
    if not results:
        raise ValueError(
            "_stack_path_recovery: empty results list; cannot infer grid"
        )
    src0 = tuple(int(i) for i in results[0].source_layers)
    wri0 = tuple(int(j) for j in results[0].writer_layers)
    rows: list[np.ndarray] = []
    for r in results:
        src_r = tuple(int(i) for i in r.source_layers)
        wri_r = tuple(int(j) for j in r.writer_layers)
        if src_r != src0 or wri_r != wri0:
            raise ValueError(
                f"_stack_path_recovery: pair {r.pair_idx!r} grid disagrees "
                f"with first pair: sources={src_r} vs {src0}, "
                f"writers={wri_r} vs {wri0}"
            )
        rows.append(_as_np(r.recovery_fraction))
    return np.stack(rows, axis=0), src0, wri0


def plot_source_writer_heatmap(
    results_by_candidate: dict[str, Sequence[Any]],
    *,
    candidate_meta: dict[str, dict[str, Any]] | None = None,
    vmin: float = -1.0,
    vmax: float = 1.0,
    cmap_name: str = "RdBu_r",
    annotate: bool = True,
    annotate_fmt: str = "{:.2f}",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Phase 2 Figure 4 - per-candidate source -> writer heatmaps of
    cross-pair mean recovery fraction.

    One panel per ``(candidate_id, results_list)`` entry, stacked
    vertically. Each panel plots a heatmap with rows = writer layers
    ``j`` (one writer per row, in input order) and columns = source
    layers ``i`` (in input order). Cell values are the cross-pair mean
    of ``recovery_fraction[s_idx, w_idx]`` from each
    :class:`reamp.path_patching.PathPatchingResult`. NaN cells (where
    ``i >= j``) as grey.

    Color scheme matches :func:`plot_recovery_fraction`

    Parameters
    ----------
    results_by_candidate
        ``{candidate_id: list[PathPatchingResult]}``. Each list must
        be non-empty and all results in a list must share the same
        ``(source_layers, writer_layers)`` grid.
    candidate_meta
        Optional ``{candidate_id: {"label": str | None,
        "primary_category": str | None, "quality_score": float | None}}``
        for subtitle.
    vmin, vmax
        Color-scale bounds for the map. Default ``(-1.0,
        1.0)`
    cmap_name
        Matplotlib colormap. Default ``"RdBu_r"``.
    annotate
        If ``True`` (default), each non-NaN cell is annotated with its
        value formatted by ``annotate_fmt``.
    annotate_fmt
        Format spec applied to each annotation. Default ``"{:.2f}"``.
    save_path
        PNG destination. 

    Returns
    -------
    Figure
        The matplotlib ``Figure``. Caller is responsible for
        ``plt.close(fig)``.

    Raises
    ------
    ValueError
        If ``results_by_candidate`` is empty"""
    if not results_by_candidate:
        raise ValueError(
            "plot_source_writer_heatmap: results_by_candidate is empty; "
            "nothing to plot"
        )

    candidate_ids = list(results_by_candidate.keys())
    n_panels = len(candidate_ids)

    panel_grids: list[tuple[np.ndarray, tuple[int, ...], tuple[int, ...], int]] = []
    panel_heights: list[float] = []
    for cid in candidate_ids:
        results = list(results_by_candidate[cid])
        if not results:
            raise ValueError(
                f"plot_source_writer_heatmap: candidate {cid!r} has no "
                "results; pass a non-empty list per candidate"
            )
        rec_stack, srcs, wris = _stack_path_recovery(results)
        import warnings as _warnings

        with _warnings.catch_warnings():
            _warnings.filterwarnings(
                "ignore",
                message="Mean of empty slice",
                category=RuntimeWarning,
            )
            with np.errstate(invalid="ignore"):
                mean = np.nanmean(rec_stack, axis=0)
        panel_grids.append((mean, srcs, wris, len(results)))
        panel_heights.append(0.55 * len(wris) + 1.2)

    total_height = sum(panel_heights) + 0.4 * (n_panels - 1) + 0.6
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=(12, total_height),
        gridspec_kw={"height_ratios": panel_heights},
        squeeze=False,
    )

    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color="lightgrey")

    last_im = None
    for row, cid in enumerate(candidate_ids):
        ax = axes[row, 0]
        mean, srcs, wris, n_pairs = panel_grids[row]
        meta = (candidate_meta or {}).get(cid, {})
        label = meta.get("label")
        primary_category = meta.get("primary_category")
        quality_score = meta.get("quality_score")

        masked = np.ma.masked_invalid(mean.T)

        im = ax.imshow(
            masked,
            aspect="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
            origin="upper",
        )
        last_im = im

        ax.set_xticks(np.arange(len(srcs)))
        ax.set_xticklabels(
            [f"L{i}" for i in srcs], fontsize=8, rotation=45, ha="right"
        )
        ax.set_yticks(np.arange(len(wris)))
        ax.set_yticklabels([f"L{j}" for j in wris], fontsize=9)
        ax.set_xlabel("source layer i" if row == n_panels - 1 else "")
        ax.set_ylabel("writer layer j", fontsize=9)

        if annotate:
            for w_idx, _j in enumerate(wris):
                for s_idx, _i in enumerate(srcs):
                    val = mean[s_idx, w_idx]
                    if not np.isfinite(val):
                        continue
                    norm_val = (
                        (val - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                    )
                    text_color = "white" if abs(norm_val - 0.5) > 0.35 else "black"
                    ax.text(
                        s_idx,
                        w_idx,
                        annotate_fmt.format(val),
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=7,
                    )

        title_parts: list[str] = []
        head = cid
        if label:
            head = f"{cid} - {label}"
        title_parts.append(head)
        if primary_category:
            title_parts.append(f"category={primary_category}")
        title_parts.append(f"n_pairs={n_pairs}")
        if quality_score is not None:
            title_parts.append(f"quality_score={quality_score:.2f}")
        ax.set_title(" | ".join(title_parts), fontsize=10)

    fig.suptitle(
        "Phase 2 - path patching: source -> writer, recovery fraction"
    )
    fig.tight_layout(rect=(0, 0, 0.92, 0.97))

    if last_im is not None:
        cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
        fig.colorbar(last_im, cax=cbar_ax, label="mean recovery fraction")

    path = _prepare_save_path(save_path)
    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=200)

    return fig

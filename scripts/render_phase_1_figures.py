#!/usr/bin/env python3
"""Render the Phase 1 recovery-fraction figures from the patching artifacts.

Examples

    # Default: render everything from the standard artifact paths.
    python scripts/render_phase_1_figures.py

    # Override C1's primary category at render time (e.g. before the
    # notebook has written final_writers.json).
    python scripts/render_phase_1_figures.py --primary C1=no_is_present

    # Render only C2 (skips the Figure 3 multi-panel; emits c2 only).
    python scripts/render_phase_1_figures.py --candidate C2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reamp.plotting import plot_recovery_fraction  # noqa: E402

from _shared import parse_candidate_filter  # noqa: E402


DEFAULT_RESULTS = REPO_ROOT / "artifacts" / "phase_1" / "patching_results.pt"
DEFAULT_CANDIDATES_JSON = REPO_ROOT / "data" / "phase_1" / "candidates.json"
DEFAULT_FINAL_WRITERS_JSON = REPO_ROOT / "data" / "phase_1" / "final_writers.json"
DEFAULT_FIG_DIR = REPO_ROOT / "figures" / "phase_1"

ALL_CANDIDATE_IDS = ("C1", "C2", "C3")


def _pretty(path: Path) -> str:
    """Pretty-print ``path`` relative to ``REPO_ROOT`` when possible,
    falling back to the absolute string for tmp-dir paths.
    """
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# Loading / parsing helpers

def _load_candidates_json(path: Path) -> dict[str, dict[str, Any]]:
    """Return ``{candidate_id: candidate_record}`` from
    :file:`data/phase_1/candidates.json`. Raises if the file is missing
    or its schema differs from the one this script was written against.
    """
    if not path.exists():
        raise FileNotFoundError(f"candidates.json not found at {path}")
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if payload.get("schema_version") != 1:
        raise ValueError(
            f"candidates.json schema_version "
            f"{payload.get('schema_version')!r} != 1"
        )
    return {entry["candidate_id"]: entry for entry in payload["candidates"]}


def _load_final_writers_json(path: Path) -> dict[str, str]:
    """Return ``{candidate_id: chosen_category_id}`` from the optional
    notebook-written :file:`data/phase_1/final_writers.json`. 

    The expected schema is ``{"writers": {"C1": {"primary_category":
    "no_is_present", ...}, ...}}``, we read only ``primary_category``
    here. 
    """
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    writers = payload.get("writers") or {}
    out: dict[str, str] = {}
    for cid, block in writers.items():
        cat = block.get("primary_category")
        if cat:
            out[cid] = cat
    return out


def _parse_primary_overrides(arg: str | None) -> dict[str, str]:
    """Parse ``--primary "C1=foo,C2=bar"`` into ``{"C1": "foo", "C2":
    "bar"}``. Empty / ``None`` returns ``{}``.
    """
    if not arg:
        return {}
    out: dict[str, str] = {}
    for chunk in arg.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(
                f"--primary entry {chunk!r} must be CID=CAT_ID"
            )
        cid, cat = chunk.split("=", 1)
        cid = cid.strip()
        cat = cat.strip()
        if cid not in ALL_CANDIDATE_IDS:
            raise ValueError(
                f"--primary candidate {cid!r} not in {ALL_CANDIDATE_IDS}"
            )
        if not cat:
            raise ValueError(f"--primary entry {chunk!r} has empty category")
        out[cid] = cat
    return out


# Primary-category resolution

def _empirical_best_category(
    results: Sequence[Any],
) -> str | None:
    """Pick the category with the highest cross-pair mean of
    ``max_layer recovery_fraction``. Used only as the last-resort
    fallback when no explicit primary has been recorded.
    """
    by_cat: dict[str, list[float]] = {}
    for r in results:
        rec = r.recovery_fraction.detach().to(dtype=torch.float32, device="cpu")
        by_cat.setdefault(r.category_id, []).append(float(rec.max()))
    if not by_cat:
        return None
    means = {cat: float(np.mean(vals)) for cat, vals in by_cat.items()}
    return max(means, key=means.get)


def _resolve_primary(
    candidate_id: str,
    *,
    cli_overrides: dict[str, str],
    final_writers: dict[str, str],
    candidates: dict[str, dict[str, Any]],
    results: Sequence[Any],
) -> tuple[str | None, str]:
    """Return ``(category_id, source_label)`` per the documented
    precedence (CLI > final_writers.json > candidates.json >
    empirical-fallback). ``category_id`` is ``None`` only when no
    results exist for the candidate at all.
    """
    if candidate_id in cli_overrides:
        return cli_overrides[candidate_id], "cli-override"
    if candidate_id in final_writers:
        return final_writers[candidate_id], "final_writers.json"
    cand = candidates.get(candidate_id) or {}
    if cand.get("primary_category"):
        return cand["primary_category"], "candidates.json"
    fallback = _empirical_best_category(results)
    if fallback is not None:
        return fallback, "empirical-best (no primary recorded)"
    return None, "empty-results"



# Rendering orchestration



def _filter_results_to_category(
    results: Sequence[Any],
    category_id: str,
) -> list[Any]:
    return [r for r in results if r.category_id == category_id]


def _render_main_figure(
    results_by_candidate: dict[str, list[Any]],
    candidate_meta: dict[str, dict[str, Any]],
    fig_dir: Path,
) -> Path:
    """Render the multi-panel ``fig3_recovery_fraction.png``."""
    out = fig_dir / "fig3_recovery_fraction.png"
    fig = plot_recovery_fraction(
        results_by_candidate,
        candidate_meta=candidate_meta,
        save_path=out,
    )
    plt.close(fig)
    return out


def _render_per_candidate_figure(
    candidate_id: str,
    results: list[Any],
    candidate_meta: dict[str, dict[str, Any]],
    fig_dir: Path,
) -> Path:
    """Render one PNG per candidate using the same
    :func:`plot_recovery_fraction` plotter with a length-1 dict (the
    ``test_plot_recovery_handles_single_candidate``
    """
    out = fig_dir / f"{candidate_id.lower()}_recovery.png"
    fig = plot_recovery_fraction(
        {candidate_id: results},
        candidate_meta={candidate_id: candidate_meta.get(candidate_id, {})},
        save_path=out,
    )
    plt.close(fig)
    return out



# CLI



def _parse_candidate_filter(arg: str | None) -> tuple[str, ...]:
    return parse_candidate_filter(arg, default=ALL_CANDIDATE_IDS, allowed=ALL_CANDIDATE_IDS)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--results", type=Path, default=DEFAULT_RESULTS,
        help=f"PatchingResult artifact (default: "
             f"{DEFAULT_RESULTS.relative_to(REPO_ROOT)}).",
    )
    p.add_argument(
        "--candidates-json", type=Path, default=DEFAULT_CANDIDATES_JSON,
        help=f"Phase 1 candidates.json (default: "
             f"{DEFAULT_CANDIDATES_JSON.relative_to(REPO_ROOT)}).",
    )
    p.add_argument(
        "--final-writers", type=Path, default=DEFAULT_FINAL_WRITERS_JSON,
        help=f"Optional final_writers.json from the Phase 1 notebook "
             f"(default: "
             f"{DEFAULT_FINAL_WRITERS_JSON.relative_to(REPO_ROOT)}).",
    )
    p.add_argument(
        "--primary", default=None,
        help='Primary-category overrides, e.g. "C1=no_is_present,C2=variable_equals".',
    )
    p.add_argument(
        "--candidate", default=None,
        help='Comma-separated subset of candidate IDs to render (default: all).',
    )
    p.add_argument(
        "--fig-dir", type=Path, default=DEFAULT_FIG_DIR,
        help=f"Output directory (default: "
             f"{DEFAULT_FIG_DIR.relative_to(REPO_ROOT)}).",
    )
    args = p.parse_args(argv)

    try:
        cand_filter = _parse_candidate_filter(args.candidate)
        cli_overrides = _parse_primary_overrides(args.primary)
    except ValueError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2

    if not args.results.exists():
        print(f"[error] results artifact not found: {args.results}", file=sys.stderr)
        return 2

    candidates = _load_candidates_json(args.candidates_json)
    final_writers = _load_final_writers_json(args.final_writers)

    print(f"[load] {_pretty(args.results)}")
    payload = torch.load(args.results, weights_only=False)
    if "results" not in payload:
        print(
            "[error] patching_results.pt does not contain a 'results' key; "
            "is this a Phase 1 artifact?", file=sys.stderr,
        )
        return 2
    all_results: dict[str, list[Any]] = payload["results"]

    print(
        f"[meta] model={payload.get('model_name', '?')} "
        f"freeze_attn={payload.get('freeze_downstream_attn', '?')} "
        f"elapsed={payload.get('elapsed_s', '?')}"
    )

    args.fig_dir.mkdir(parents=True, exist_ok=True)

    selected: dict[str, list[Any]] = {}
    candidate_meta: dict[str, dict[str, Any]] = {}
    chosen_categories: dict[str, str] = {}

    for cid in cand_filter:
        cand_results = all_results.get(cid, [])
        if not cand_results:
            print(f"[warn] no PatchingResult entries for {cid}; skipping.")
            continue
        category, source = _resolve_primary(
            cid,
            cli_overrides=cli_overrides,
            final_writers=final_writers,
            candidates=candidates,
            results=cand_results,
        )
        if category is None:
            print(f"[warn] could not resolve primary category for {cid}; skipping.")
            continue
        cat_results = _filter_results_to_category(cand_results, category)
        if not cat_results:
            print(
                f"[warn] {cid} primary category {category!r} has no surviving "
                f"pairs after correctness filtering; skipping."
            )
            continue
        if source.startswith("empirical"):
            print(
                f"[warn] {cid}: primary_category resolved by {source}; "
                f"final_writers.json or candidates.json should record it "
                f"explicitly before the writeup."
            )
        else:
            print(f"[primary] {cid} -> {category} (source: {source})")

        selected[cid] = cat_results
        chosen_categories[cid] = category
        candidate_meta[cid] = {
            "label": (candidates.get(cid) or {}).get("label"),
            "quality_score": None,  # filled in by the notebook (Part E),
                                    # not available at render time.
        }

    if not selected:
        print("[error] no candidates rendered; nothing to do.", file=sys.stderr)
        return 2

    manifest: dict[str, Any] = {
        "model_name": payload.get("model_name"),
        "freeze_downstream_attn": payload.get("freeze_downstream_attn"),
        "candidates": {},
    }

    # Multi-panel headline (only if more than one candidate selected;
    # for a single candidate the per-candidate PNG is the same image).
    if len(selected) >= 2:
        out = _render_main_figure(selected, candidate_meta, args.fig_dir)
        print(f"[save] {_pretty(out)}")
        manifest["fig3_recovery_fraction_png"] = _pretty(out)

    for cid, results in selected.items():
        out = _render_per_candidate_figure(cid, results, candidate_meta, args.fig_dir)
        print(f"[save] {_pretty(out)}")
        manifest["candidates"][cid] = {
            "category": chosen_categories[cid],
            "n_pairs": len(results),
            "recovery_png": _pretty(out),
        }

    manifest_path = args.fig_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    print(f"[save] {_pretty(manifest_path)}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

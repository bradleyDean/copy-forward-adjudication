#!/usr/bin/env python3
"""Run Phase 1 stretch - Phase 2 MLP-only path patching across the
candidates' identified writers and write artifacts.

For each candidate listed in ``--candidates``, this script:

1. Loads the candidate spec (:mod:`reamp.prompt_templates.build_all_specs`)
   and the writer-layer manifest from
   :file:`data/phase_1/final_writers.json` (Phase 1 Part L output).
2. Reads the primary contrast category (also from
   ``final_writers.json``) for each candidate, expands its prompt-pair
   pool, and applies the Phase 1 correctness filter so the surviving
   pair set is identical to Phase 1's.
3. For each surviving pair, runs
   :func:`reamp.path_patching.compute_path_patching_results` over the
   ``(source * writer)`` cell grid.

Outputs (all under ``artifacts/phase_1/``):

* ``path_patching_results.pt`` - ``{candidate_id: list[PathPatchingResult]}``
  plus a metadata dict (model name, dtype, freeze-attn flag, run time,
  primary categories per candidate, source/writer choices per
  candidate).
* ``path_patching_summary.csv`` - one row per (candidate_id, source_layer,
  writer_layer) with mean recovery, std recovery, n_pairs.
* (no separate filter-report file - pair filtering is identical to
  Phase 1, whose ``correctness_filter_report.json`` is the source of
  truth.)

Examples
--------
::

    # CI-safe dry-run (no model load): validates final_writers.json,
    # prints the per-candidate (source * writer) grid plan.
    python scripts/compute_path_patching.py --dry-run

    # Default headline run (C1 + C2; intermediate MLP freeze, attn
    # reflows, top-3 writers from Phase 1).
    python scripts/compute_path_patching.py

    # Only C2 with the top-1 writer (peak_writer_layer):
    python scripts/compute_path_patching.py --candidates C2 \\
        --writers-mode peak

"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reamp.prompt_pairs import (  # noqa: E402
    CandidateFeatureSpec,
    FilterReport,
    apply_correctness_filter,
    expand_to_pairs,
)

from _shared import (  # noqa: E402
    make_decode_fn as _make_decode_fn,
    parse_candidate_filter,
    write_summary_csv as _write_summary_csv,
)

DEFAULT_CANDIDATES_JSON = REPO_ROOT / "data" / "phase_1" / "candidates.json"
DEFAULT_PROMPT_PAIRS_YAML = REPO_ROOT / "data" / "phase_1" / "prompt_pairs.yaml"
DEFAULT_FINAL_WRITERS_JSON = REPO_ROOT / "data" / "phase_1" / "final_writers.json"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "phase_1"
ALL_CANDIDATE_IDS = ("C1", "C2", "C3")
DEFAULT_CANDIDATES = ("C1", "C2")  # C3 skipped: Phase 1 quality_score=0.000.


# Final-writers loading + plan building (dry-run path; no torch)

def _load_final_writers(path: Path) -> dict[str, Any]:
    """Load + sanity-check ``final_writers.json``.

    Performs three checks:

    Returns the parsed dict; raises ``ValueError`` on any failure.
    """
    if not path.exists():
        raise FileNotFoundError(f"final_writers.json not found at {path}")
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if payload.get("schema_version") != 1:
        raise ValueError(
            f"final_writers.json schema_version is "
            f"{payload.get('schema_version')!r}; expected 1"
        )

    candidates = payload.get("candidates", {})
    if not candidates:
        raise ValueError("final_writers.json has no candidates")

    required_fields = (
        "primary_category",
        "peak_writer_layer",
        "top_writer_layers",
        "primary_quality_score",
    )
    for cid, record in candidates.items():
        for field in required_fields:
            if field not in record:
                raise ValueError(
                    f"final_writers.json[{cid}] missing required field {field!r}"
                )
        top = record["top_writer_layers"]
        if not isinstance(top, list) or not top:
            raise ValueError(
                f"final_writers.json[{cid}].top_writer_layers must be a "
                f"non-empty list; got {top!r}"
            )
        for layer in top:
            if not isinstance(layer, int):
                raise ValueError(
                    f"final_writers.json[{cid}].top_writer_layers must be "
                    f"a list of ints; got {layer!r}"
                )

    return payload


def _resolve_writers(
    record: dict[str, Any], mode: str
) -> tuple[int, ...]:
    """Pick the writer layer list per ``--writers-mode``.

    - ``"top3"`` (default): ``top_writer_layers`` (typically 3).
    - ``"peak"``: just ``[peak_writer_layer]``.
    """
    if mode == "top3":
        return tuple(int(j) for j in record["top_writer_layers"])
    if mode == "peak":
        return (int(record["peak_writer_layer"]),)
    raise ValueError(
        f"unknown writers-mode {mode!r}; expected 'top3' or 'peak'"
    )


def _resolve_sources(
    writer_layers: Sequence[int],
    n_layers: int,
    *,
    sources_mode: str,
) -> tuple[int, ...]:
    """Pick the source layer list per ``--sources-mode``.

    - ``"all_below_min_writer"`` (default): every layer in
      ``[0, min(writer_layers))``. For a writer set, the lowest
      writer's lower-half is the largest source range that gives every
      cell ``i < j``.
    """
    if sources_mode == "all_below_min_writer":
        min_writer = min(writer_layers)
        return tuple(range(0, min_writer))
    raise ValueError(
        f"unknown sources-mode {sources_mode!r}; expected 'all_below_min_writer'"
    )


def _build_plan(
    final_writers: dict[str, Any],
    candidates_to_run: Sequence[str],
    writers_mode: str,
    sources_mode: str,
    n_layers_hint: int,
) -> list[dict[str, Any]]:
    """Build the per-candidate run plan (source/writer layers, primary
    category) without touching torch.

    ``n_layers_hint`` is used in dry-run mode to populate the source-
    layer list when no model is loaded.
    """
    plan: list[dict[str, Any]] = []
    for cid in candidates_to_run:
        record = final_writers["candidates"].get(cid)
        if record is None:
            raise ValueError(
                f"candidate {cid!r} not in final_writers.json; "
                f"available: {list(final_writers['candidates'])}"
            )
        writers = _resolve_writers(record, writers_mode)
        sources = _resolve_sources(
            writers, n_layers_hint, sources_mode=sources_mode
        )
        plan.append(
            {
                "candidate_id": cid,
                "primary_category": record["primary_category"],
                "primary_quality_score": float(record["primary_quality_score"]),
                "writer_layers": writers,
                "source_layers": sources,
                "n_cells": sum(1 for j in writers for _ in sources),
            }
        )
    return plan


def _print_dry_run_summary(
    plan: list[dict[str, Any]],
    *,
    n_layers_hint: int,
    freeze_attn: bool,
) -> None:
    print(
        f"[dry-run] plan validated; n_layers_hint={n_layers_hint} "
        f"freeze_attn={freeze_attn}"
    )
    for entry in plan:
        s = entry["source_layers"]
        w = entry["writer_layers"]
        s_range = f"L{s[0]}..L{s[-1]}" if s else "<empty>"
        print(
            f"  {entry['candidate_id']} "
            f"primary={entry['primary_category']} "
            f"quality={entry['primary_quality_score']:.3f} "
            f"writers={list(w)} sources={s_range} (n={len(s)}) "
            f"cells={entry['n_cells']}"
        )


# Aggregation (CSV-row builder, no torch)


def _summarize_one_cell(
    candidate_id: str,
    source_layer: int,
    writer_layer: int,
    primary_category: str,
    n_pairs_scored: int,
    recoveries: Sequence[float],
    direct_effects: Sequence[float],
    freeze_attn: bool,
) -> dict[str, Any]:
    """Aggregate per-pair recovery/direct-effect values for one
    (source, writer) cell into a CSV row.

    Mean / std drop NaN entries (cells with ``i >= j`` are NaN by
    construction; a finite-only mean is the right thing for cross-
    pair aggregation). When all pairs at a cell are NaN, all numeric
    fields are NaN.
    """

    def _mean(xs: Sequence[float]) -> float:
        finite = [x for x in xs if math.isfinite(x)]
        return sum(finite) / len(finite) if finite else float("nan")

    def _std(xs: Sequence[float]) -> float:
        finite = [x for x in xs if math.isfinite(x)]
        if len(finite) < 2:
            return float("nan")
        mu = sum(finite) / len(finite)
        return math.sqrt(sum((x - mu) ** 2 for x in finite) / (len(finite) - 1))

    def _n_finite(xs: Sequence[float]) -> int:
        return sum(1 for x in xs if math.isfinite(x))

    return {
        "candidate_id": candidate_id,
        "primary_category": primary_category,
        "source_layer": source_layer,
        "writer_layer": writer_layer,
        "n_pairs_scored": n_pairs_scored,
        "n_pairs_finite": _n_finite(recoveries),
        "mean_recovery_fraction": _mean(recoveries),
        "std_recovery_fraction": _std(recoveries),
        "mean_direct_effect": _mean(direct_effects),
        "freeze_attn_used": freeze_attn,
    }


# Full-run path (imports torch lazily so dry-run remains fast in CI)

def _run_one_candidate(
    model: Any,
    spec: CandidateFeatureSpec,
    *,
    primary_category: str,
    source_layers: Sequence[int],
    writer_layers: Sequence[int],
    freeze_attn: bool,
    limit_pairs: int | None,
    decode_fn: Any,
) -> tuple[list[Any], FilterReport, int]:
    """Run path patching for one candidate's primary category.

    Phase 2 only runs the primary category.
    """
    from reamp.path_patching import compute_path_patching_results

    pairs = expand_to_pairs(spec, primary_category)
    in_pool = len(pairs)
    survivors, report = apply_correctness_filter(pairs, decode_fn=decode_fn)
    if limit_pairs is not None:
        survivors = survivors[:limit_pairs]
    print(
        f"  [{spec.candidate_id}/{primary_category}] "
        f"in_pool={in_pool} after_filter={report.n_out} "
        f"to_score={len(survivors)} "
        f"(killed: collision={report.killed_token_collision} "
        f"clean={report.killed_clean_mismatch} "
        f"corrupted={report.killed_corrupted_mismatch} "
        f"multi={report.killed_multi_token_answer})"
    )
    print(
        f"  [{spec.candidate_id}] "
        f"sources=L{source_layers[0]}..L{source_layers[-1]} (n={len(source_layers)}) "
        f"writers={list(writer_layers)} "
        f"cells_per_pair={len(source_layers) * len(writer_layers)} "
        f"forwards_per_pair={len(source_layers) * len(writer_layers) * 2 + 2}"
    )

    results: list[Any] = []
    for pair in survivors:
        result = compute_path_patching_results(
            model,
            pair,
            source_layers=source_layers,
            writer_layers=writer_layers,
            target_position=-1,
            freeze_downstream_attn=freeze_attn,
        )
        results.append(result)
    return results, report, in_pool


# CLI entry point


def _parse_candidate_filter(arg: str | None) -> tuple[str, ...]:
    return parse_candidate_filter(arg, default=DEFAULT_CANDIDATES, allowed=ALL_CANDIDATE_IDS)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--candidates",
        default=None,
        help=(
            "Comma-separated candidate IDs to run (subset of "
            f"{','.join(ALL_CANDIDATE_IDS)}). "
            f"Default: {','.join(DEFAULT_CANDIDATES)} (C3 skipped - Phase 1 "
            "left it inconclusive on quality_score)."
        ),
    )
    p.add_argument(
        "--writers-mode",
        choices=("top3", "peak"),
        default="top3",
        help=(
            "How to choose the writer layer set per candidate. "
            "'top3' (default) = top_writer_layers from final_writers.json; "
            "'peak' = just peak_writer_layer."
        ),
    )
    p.add_argument(
        "--sources-mode",
        choices=("all_below_min_writer",),
        default="all_below_min_writer",
        help=(
            "How to choose the source layer set per candidate. Currently "
            "only 'all_below_min_writer' (every layer strictly below the "
            "lowest writer layer) is supported."
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate final_writers.json + candidates.json + prompt_pairs.yaml "
            "and print the per-candidate (source * writer) plan. No model "
            "load, no artifacts written. Used in CI."
        ),
    )
    p.add_argument(
        "--freeze-attn",
        action="store_true",
        help=(
            "Pass freeze_downstream_attn=True to "
            "compute_path_patching_results - the strict-path appendix variant "
            "where intermediate attention is also frozen at corrupted in "
            "Stage 1."
        ),
    )
    p.add_argument(
        "--device",
        default=None,
        help="Torch device override (default: cuda if available else cpu).",
    )
    p.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="ReplacementModel load dtype (default: bfloat16).",
    )
    p.add_argument(
        "--candidates-json",
        type=Path,
        default=DEFAULT_CANDIDATES_JSON,
        help=f"Path to candidates.json (default: {DEFAULT_CANDIDATES_JSON.relative_to(REPO_ROOT)}).",
    )
    p.add_argument(
        "--prompt-pairs-yaml",
        type=Path,
        default=DEFAULT_PROMPT_PAIRS_YAML,
        help=f"Path to prompt_pairs.yaml (default: {DEFAULT_PROMPT_PAIRS_YAML.relative_to(REPO_ROOT)}).",
    )
    p.add_argument(
        "--final-writers-json",
        type=Path,
        default=DEFAULT_FINAL_WRITERS_JSON,
        help=f"Path to final_writers.json (default: {DEFAULT_FINAL_WRITERS_JSON.relative_to(REPO_ROOT)}).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR.relative_to(REPO_ROOT)}).",
    )
    p.add_argument(
        "--limit-pairs",
        type=int,
        default=None,
        help="Cap the surviving pair count for smoke runs (default: no cap).",
    )
    p.add_argument(
        "--n-layers-hint",
        type=int,
        default=28,
        help=(
            "Dry-run only: number of layers to assume when populating the "
            "source range. Ignored in full-run mode (overridden from the "
            "loaded model). Default: 28 (Qwen3-0.6B-Base)."
        ),
    )
    args = p.parse_args(argv)

    try:
        requested = _parse_candidate_filter(args.candidates)
    except ValueError as exc:
        p.error(str(exc))

    final_writers_path = (
        args.final_writers_json
        if args.final_writers_json.is_absolute()
        else REPO_ROOT / args.final_writers_json
    )
    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir

    try:
        final_writers = _load_final_writers(final_writers_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    try:
        plan = _build_plan(
            final_writers,
            candidates_to_run=requested,
            writers_mode=args.writers_mode,
            sources_mode=args.sources_mode,
            n_layers_hint=args.n_layers_hint,
        )
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        _print_dry_run_summary(
            plan,
            n_layers_hint=args.n_layers_hint,
            freeze_attn=args.freeze_attn,
        )
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)

    import torch

    from reamp.clt import CLT_NAME, load_replacement_model
    from reamp.model import MODEL_NAME
    from reamp.prompt_templates import build_all_specs

    specs_all = build_all_specs()
    specs = {cid: specs_all[cid] for cid in requested}

    print(
        f"[load] {MODEL_NAME} + {CLT_NAME} (dtype={args.dtype}, "
        f"device={args.device or 'auto'})"
    )
    t0 = time.perf_counter()
    model = load_replacement_model(device=args.device, dtype=args.dtype)
    print(f"[load] model ready in {time.perf_counter() - t0:.1f} s")

    base_model = model.model if hasattr(model, "model") else model
    n_layers_actual = base_model.cfg.n_layers
    if n_layers_actual != args.n_layers_hint:
        print(
            f"[note] model n_layers={n_layers_actual} differs from hint "
            f"{args.n_layers_hint}; rebuilding plan against actual."
        )
        plan = _build_plan(
            final_writers,
            candidates_to_run=requested,
            writers_mode=args.writers_mode,
            sources_mode=args.sources_mode,
            n_layers_hint=n_layers_actual,
        )

    decode_fn = _make_decode_fn(base_model)

    all_results: dict[str, list[Any]] = {}
    all_filter_reports: dict[str, FilterReport] = {}
    in_pool_counts: dict[str, int] = {}
    summary_rows: list[dict[str, Any]] = []
    t_run = time.perf_counter()
    for entry in plan:
        cid = entry["candidate_id"]
        spec = specs[cid]
        primary_cat = entry["primary_category"]
        srcs = entry["source_layers"]
        wris = entry["writer_layers"]
        print(f"[run] candidate {cid} ({spec.label}) primary={primary_cat}")
        results, report, in_pool = _run_one_candidate(
            base_model,
            spec,
            primary_category=primary_cat,
            source_layers=srcs,
            writer_layers=wris,
            freeze_attn=args.freeze_attn,
            limit_pairs=args.limit_pairs,
            decode_fn=decode_fn,
        )
        all_results[cid] = results
        all_filter_reports[cid] = report
        in_pool_counts[cid] = in_pool

        for s_idx, i in enumerate(srcs):
            for w_idx, j in enumerate(wris):
                recoveries = [
                    float(r.recovery_fraction[s_idx, w_idx].item())
                    for r in results
                ]
                direct_effects = [
                    float(r.direct_effect[s_idx, w_idx].item())
                    for r in results
                ]
                summary_rows.append(
                    _summarize_one_cell(
                        candidate_id=cid,
                        source_layer=i,
                        writer_layer=j,
                        primary_category=primary_cat,
                        n_pairs_scored=len(results),
                        recoveries=recoveries,
                        direct_effects=direct_effects,
                        freeze_attn=args.freeze_attn,
                    )
                )

    elapsed = time.perf_counter() - t_run
    print(f"[run] all candidates done in {elapsed:.1f} s")

    pt_path = out_dir / "path_patching_results.pt"
    csv_path = out_dir / "path_patching_summary.csv"

    payload = {
        "model_name": MODEL_NAME,
        "clt_name": CLT_NAME,
        "dtype": args.dtype,
        "freeze_downstream_attn": args.freeze_attn,
        "writers_mode": args.writers_mode,
        "sources_mode": args.sources_mode,
        "candidates_run": list(requested),
        "limit_pairs": args.limit_pairs,
        "elapsed_s": elapsed,
        "plan": plan,
        "in_pool_counts": in_pool_counts,
        "filter_reports": {
            cid: rep.to_dict() for cid, rep in all_filter_reports.items()
        },
        "results": all_results,
    }
    torch.save(payload, pt_path)
    print(f"[save] wrote {pt_path.relative_to(REPO_ROOT)}")

    _write_summary_csv(summary_rows, csv_path)
    print(f"[save] wrote {csv_path.relative_to(REPO_ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run Phase 1 direct-effect activation patching across all candidates and
write the three artifacts the notebook + writeup consume.

For each candidate in :file:`data/phase_1/candidates.json`, this script:

1. Loads the spec from :mod:`reamp.prompt_templates` (the live, version-
   controlled source) and cross-checks it against the rendered
   :file:`data/phase_1/prompt_pairs.yaml` schema_version + candidate-id
   set.
2. For each registered :class:`ContrastCategory`, expands the category
   into a flat ``list[PromptPair]`` and applies the model-greedy
   correctness filter (``apply_correctness_filter``), recording per-rule
   kill counts.
3. For each surviving pair, runs
   :func:`reamp.patching.compute_patching_results` (``n_layers + 3``
   forwards per pair).
4. Aggregates per ``(candidate_id, category_id)`` into a summary table.

Outputs (all under ``artifacts/phase_1/``):

Examples
--------
::

    # CI-safe dry-run (no model load): validates yaml + json, prints
    # the candidate / category / pair-count summary.
    python scripts/compute_patching_results.py --dry-run

    # Default headline run (downstream MLPs frozen at corrupted;
    # downstream attention reflows naturally).
    python scripts/compute_patching_results.py

    # Subset run (one candidate at a time during development).
    python scripts/compute_patching_results.py --candidate C2

    # Smoke run - first 3 pairs per category.
    python scripts/compute_patching_results.py --limit-pairs 3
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
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "phase_1"

ALL_CANDIDATE_IDS = ("C1", "C2", "C3")


# Artifact validation (dry-run path; no torch / no model load)

def _validate_artifacts(
    candidates_json: Path, prompt_pairs_yaml: Path
) -> dict[str, Any]:
    """Load both rendered artifacts and sanity-check them; return a summary
    dict suitable for printing in dry-run mode and re-using in full-run
    mode.

    Failures raise ``ValueError`` with a one-line diagnostic.
    """
    if not candidates_json.exists():
        raise FileNotFoundError(f"candidates.json not found at {candidates_json}")
    if not prompt_pairs_yaml.exists():
        raise FileNotFoundError(
            f"prompt_pairs.yaml not found at {prompt_pairs_yaml}"
        )

    with candidates_json.open("r", encoding="utf-8") as fh:
        cand_payload = json.load(fh)
    with prompt_pairs_yaml.open("r", encoding="utf-8") as fh:
        pairs_payload = yaml.safe_load(fh)

    if cand_payload.get("schema_version") != 1:
        raise ValueError(
            f"candidates.json schema_version is "
            f"{cand_payload.get('schema_version')!r}; expected 1"
        )
    if pairs_payload.get("schema_version") != 1:
        raise ValueError(
            f"prompt_pairs.yaml schema_version is "
            f"{pairs_payload.get('schema_version')!r}; expected 1"
        )

    cand_ids_json = [c["candidate_id"] for c in cand_payload["candidates"]]
    cand_ids_yaml = list(pairs_payload["candidates"].keys())
    if set(cand_ids_json) != set(cand_ids_yaml):
        raise ValueError(
            "candidate-id mismatch between candidates.json "
            f"({sorted(cand_ids_json)}) and prompt_pairs.yaml "
            f"({sorted(cand_ids_yaml)})"
        )

    summaries: list[dict[str, Any]] = []
    for record in cand_payload["candidates"]:
        cid = record["candidate_id"]
        yaml_categories = [
            cat["category_id"]
            for cat in pairs_payload["candidates"][cid]["contrast_categories"]
        ]
        json_categories = list(record["registered_categories"])
        if set(yaml_categories) != set(json_categories):
            raise ValueError(
                f"{cid}: registered_categories mismatch - "
                f"json={json_categories}, yaml={yaml_categories}"
            )
        summaries.append(
            {
                "candidate_id": cid,
                "label": record["label"],
                "source_layer": record["source_layer"],
                "feature_idx": record["feature_idx"],
                "n_clean_prompts": record["n_clean_prompts"],
                "registered_categories": json_categories,
                "primary_category": record["primary_category"],
            }
        )

    return {
        "candidates_json_path": str(candidates_json),
        "prompt_pairs_yaml_path": str(prompt_pairs_yaml),
        "candidates": summaries,
    }


def _print_dry_run_summary(payload: dict[str, Any]) -> None:
    print(
        f"[dry-run] artifacts validated: "
        f"{Path(payload['candidates_json_path']).name} + "
        f"{Path(payload['prompt_pairs_yaml_path']).name}"
    )
    for s in payload["candidates"]:
        primary = s["primary_category"] or "<unset; notebook picks>"
        print(
            f"  {s['candidate_id']} ({s['label']}) "
            f"feat=({s['source_layer']},{s['feature_idx']}) "
            f"n_clean={s['n_clean_prompts']} "
            f"categories={s['registered_categories']} "
            f"primary={primary}"
        )


# Aggregation (CSV-row builder; no torch / no model load)

def _summarize_one_category(
    candidate_id: str,
    category_id: str,
    is_primary: bool,
    n_pairs_in_pool: int,
    filter_report: FilterReport,
    results: Sequence[Any],
    freeze_attn: bool,
) -> dict[str, Any]:
    """Aggregate per-pair :class:`PatchingResult`'s into one CSV row.

    Peak writer layer per pair = ``argmax`` of that pair's
    ``recovery_fraction`` tensor (first-occurrence convention on ties);
    peak recovery = the max value; swing and the patch-all ratio go in
    as raw means.

    With ``len(results) == 0`` (every pair filtered out) every numeric
    field is ``nan``, the row still appears in the CSV so the writeup
    can cite "n_pairs_scored=0 for category X" without a missing-row
    surprise.
    """
    n_scored = len(results)
    if n_scored == 0:
        return {
            "candidate_id": candidate_id,
            "category_id": category_id,
            "is_primary": is_primary,
            "n_pairs_in_pool": n_pairs_in_pool,
            "n_pairs_after_filter": filter_report.n_out,
            "n_pairs_scored": 0,
            "mean_peak_writer_layer": float("nan"),
            "std_peak_writer_layer": float("nan"),
            "mean_peak_recovery_fraction": float("nan"),
            "mean_swing": float("nan"),
            "mean_patch_all_recovery_ratio": float("nan"),
            "frac_patch_all_within_5pct": float("nan"),
            "freeze_attn_used": freeze_attn,
        }

    peak_layers: list[int] = []
    peak_recoveries: list[float] = []
    swings: list[float] = []
    patch_all_ratios: list[float] = []
    for r in results:
        rf = r.recovery_fraction
        peak_layers.append(int(rf.argmax().item()))
        peak_recoveries.append(float(rf.max().item()))
        swings.append(float(r.swing))
        if abs(r.D_clean) < 1e-9:
            patch_all_ratios.append(float("nan"))
        else:
            patch_all_ratios.append(float(r.patch_all_recovery / r.D_clean))

    def _mean(xs: Sequence[float]) -> float:
        finite = [x for x in xs if math.isfinite(x)]
        return sum(finite) / len(finite) if finite else float("nan")

    def _std(xs: Sequence[float]) -> float:
        finite = [x for x in xs if math.isfinite(x)]
        if len(finite) < 2:
            return float("nan")
        mu = sum(finite) / len(finite)
        return math.sqrt(sum((x - mu) ** 2 for x in finite) / (len(finite) - 1))

    n_within = sum(
        1 for r in patch_all_ratios if math.isfinite(r) and 0.95 <= r <= 1.05
    )
    return {
        "candidate_id": candidate_id,
        "category_id": category_id,
        "is_primary": is_primary,
        "n_pairs_in_pool": n_pairs_in_pool,
        "n_pairs_after_filter": filter_report.n_out,
        "n_pairs_scored": n_scored,
        "mean_peak_writer_layer": _mean([float(x) for x in peak_layers]),
        "std_peak_writer_layer": _std([float(x) for x in peak_layers]),
        "mean_peak_recovery_fraction": _mean(peak_recoveries),
        "mean_swing": _mean(swings),
        "mean_patch_all_recovery_ratio": _mean(patch_all_ratios),
        "frac_patch_all_within_5pct": (
            n_within / len(patch_all_ratios) if patch_all_ratios else float("nan")
        ),
        "freeze_attn_used": freeze_attn,
    }


# Full-run path (imports torch lazily so dry-run remains fast in CI)


def _run_one_candidate(
    model: Any,
    spec: CandidateFeatureSpec,
    *,
    freeze_attn: bool,
    limit_pairs: int | None,
    decode_fn: Any,
) -> tuple[list[Any], dict[str, FilterReport], dict[str, int]]:
    """Run patching for every registered category of one candidate.

    Returns a flat ``list[PatchingResult]`` (across categories), the
    per-category :class:`FilterReport`'s, and the per-category in-pool
    count (pre-filter; useful for the writeup's "we generated N,
    survived M" framing).
    """
    from reamp.patching import compute_patching_results

    all_results: list[Any] = []
    filter_reports: dict[str, FilterReport] = {}
    in_pool_counts: dict[str, int] = {}

    for cat in spec.contrast_categories:
        cid = cat.category_id
        pairs = expand_to_pairs(spec, cid)
        in_pool_counts[cid] = len(pairs)
        survivors, report = apply_correctness_filter(pairs, decode_fn=decode_fn)
        filter_reports[cid] = report
        if limit_pairs is not None:
            survivors = survivors[:limit_pairs]
        print(
            f"  [{spec.candidate_id}/{cid}] "
            f"in_pool={len(pairs)} after_filter={report.n_out} "
            f"to_score={len(survivors)} "
            f"(killed: collision={report.killed_token_collision} "
            f"clean={report.killed_clean_mismatch} "
            f"corrupted={report.killed_corrupted_mismatch} "
            f"multi={report.killed_multi_token_answer})"
        )
        for pair in survivors:
            result = compute_patching_results(
                model,
                pair,
                target_position=-1,
                freeze_downstream_attn=freeze_attn,
            )
            all_results.append(result)

    return all_results, filter_reports, in_pool_counts


def _filter_reports_to_dict(
    reports: dict[str, dict[str, FilterReport]],
) -> dict[str, dict[str, dict[str, int]]]:
    return {
        cid: {cat: rep.to_dict() for cat, rep in cat_reports.items()}
        for cid, cat_reports in reports.items()
    }


# CLI entry point

def _parse_candidate_filter(arg: str | None) -> tuple[str, ...]:
    return parse_candidate_filter(arg, default=ALL_CANDIDATE_IDS, allowed=ALL_CANDIDATE_IDS)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--candidate",
        default=None,
        help=(
            "Comma-separated candidate IDs to run (subset of "
            f"{','.join(ALL_CANDIDATE_IDS)}). Default: all."
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate data/phase_1/candidates.json and prompt_pairs.yaml "
            "and print the candidate/category summary. No model load, no "
            "artifacts written. Used in CI."
        ),
    )
    p.add_argument(
        "--freeze-attn",
        action="store_true",
        help=(
            "Pass freeze_downstream_attn=True to compute_patching_results - "
            "the robustness-check variant."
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
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR.relative_to(REPO_ROOT)}).",
    )
    p.add_argument(
        "--limit-pairs",
        type=int,
        default=None,
        help="Cap the per-category survivor count for smoke runs (default: no cap).",
    )
    args = p.parse_args(argv)

    try:
        requested = _parse_candidate_filter(args.candidate)
    except ValueError as exc:
        p.error(str(exc))

    candidates_json = (
        args.candidates_json
        if args.candidates_json.is_absolute()
        else REPO_ROOT / args.candidates_json
    )
    prompt_pairs_yaml = (
        args.prompt_pairs_yaml
        if args.prompt_pairs_yaml.is_absolute()
        else REPO_ROOT / args.prompt_pairs_yaml
    )
    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir

    try:
        validation = _validate_artifacts(candidates_json, prompt_pairs_yaml)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        _print_dry_run_summary(validation)
        if requested != ALL_CANDIDATE_IDS:
            print(f"[dry-run] would run only: {list(requested)}")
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

    decode_fn = _make_decode_fn(model)

    primary_categories: dict[str, str | None] = {
        rec["candidate_id"]: rec["primary_category"]
        for rec in validation["candidates"]
    }

    all_results: dict[str, list[Any]] = {}
    all_filter_reports: dict[str, dict[str, FilterReport]] = {}
    summary_rows: list[dict[str, Any]] = []
    t_run = time.perf_counter()
    for cid, spec in specs.items():
        print(f"[run] candidate {cid} ({spec.label})")
        results, filter_reports, in_pool_counts = _run_one_candidate(
            model,
            spec,
            freeze_attn=args.freeze_attn,
            limit_pairs=args.limit_pairs,
            decode_fn=decode_fn,
        )
        all_results[cid] = results
        all_filter_reports[cid] = filter_reports
        primary_for_cid = primary_categories.get(cid)
        for cat in spec.contrast_categories:
            cat_id = cat.category_id
            cat_results = [r for r in results if r.category_id == cat_id]
            summary_rows.append(
                _summarize_one_category(
                    candidate_id=cid,
                    category_id=cat_id,
                    is_primary=(primary_for_cid == cat_id),
                    n_pairs_in_pool=in_pool_counts[cat_id],
                    filter_report=filter_reports[cat_id],
                    results=cat_results,
                    freeze_attn=args.freeze_attn,
                )
            )
    elapsed = time.perf_counter() - t_run
    print(f"[run] all candidates done in {elapsed:.1f} s")

    pt_path = out_dir / "patching_results.pt"
    csv_path = out_dir / "patching_summary.csv"
    json_path = out_dir / "correctness_filter_report.json"

    payload = {
        "model_name": MODEL_NAME,
        "clt_name": CLT_NAME,
        "dtype": args.dtype,
        "freeze_downstream_attn": args.freeze_attn,
        "candidates_run": list(specs.keys()),
        "limit_pairs": args.limit_pairs,
        "elapsed_s": elapsed,
        "results": all_results,
    }
    torch.save(payload, pt_path)
    print(f"[save] wrote {pt_path.relative_to(REPO_ROOT)}")

    _write_summary_csv(summary_rows, csv_path)
    print(f"[save] wrote {csv_path.relative_to(REPO_ROOT)}")

    filter_payload = {
        "model_name": MODEL_NAME,
        "freeze_downstream_attn": args.freeze_attn,
        "candidates_run": list(specs.keys()),
        "limit_pairs": args.limit_pairs,
        "filter_reports": _filter_reports_to_dict(all_filter_reports),
    }
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(filter_payload, fh, indent=2)
        fh.write("\n")
    print(f"[save] wrote {json_path.relative_to(REPO_ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

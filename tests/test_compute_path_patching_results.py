"""Unit tests for :mod:`scripts.compute_path_patching`.

CPU-only. Exercises the dry-run / argparse / final_writers loading /
plan-building / per-cell aggregation surface of the Phase 1 stretch
caching script. No model load — the torch-dependent paths (model load,
``compute_path_patching_results`` call, ``torch.save``) are integration-
tested by the Step 8 notebook running end-to-end on Colab L4.
"""

from __future__ import annotations

import csv
import importlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

cpp = importlib.import_module("compute_path_patching")


# ---------------------------------------------------------------------------
# Synthetic PathPatchingResult fixtures
# ---------------------------------------------------------------------------


def _fake_path_result(
    *,
    candidate_id: str = "C0",
    category_id: str = "cat",
    pair_idx: int = 0,
    n_sources: int = 2,
    n_writers: int = 2,
    recovery_value: float = 0.5,
    direct_effect_value: float = 0.5,
):
    """Duck-typed PathPatchingResult — only the fields _summarize_one_cell
    reads. Diagonal cells are NaN to mirror the i >= j masking in the
    real result.
    """
    rf = torch.full((n_sources, n_writers), recovery_value, dtype=torch.float32)
    de = torch.full((n_sources, n_writers), direct_effect_value, dtype=torch.float32)
    for s in range(n_sources):
        for w in range(n_writers):
            if s >= w:
                rf[s, w] = float("nan")
                de[s, w] = float("nan")
    return SimpleNamespace(
        candidate_id=candidate_id,
        category_id=category_id,
        pair_idx=pair_idx,
        recovery_fraction=rf,
        direct_effect=de,
        D_patched=rf,
        D_clean=1.0,
        D_corrupted=0.0,
        swing=1.0,
        clean_tok=1,
        corrupted_tok=2,
        clean_prompt="x",
        corrupted_prompt="y",
        source_layers=tuple(range(n_sources)),
        writer_layers=tuple(range(1, n_writers + 1)),
        freeze_downstream_attn_used=False,
    )


# ---------------------------------------------------------------------------
# _load_final_writers
# ---------------------------------------------------------------------------


class TestLoadFinalWriters:
    def test_loads_real_artifact(self) -> None:
        """The real ``data/phase_1/final_writers.json`` must validate cleanly
        and expose all three candidates (C1/C2/C3).
        """
        payload = cpp._load_final_writers(cpp.DEFAULT_FINAL_WRITERS_JSON)
        assert payload["schema_version"] == 1
        cids = set(payload["candidates"].keys())
        assert cids == {"C1", "C2", "C3"}
        for cid in cids:
            record = payload["candidates"][cid]
            assert "primary_category" in record
            assert "peak_writer_layer" in record
            assert "top_writer_layers" in record
            assert isinstance(record["top_writer_layers"], list)
            assert len(record["top_writer_layers"]) >= 1

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="final_writers.json"):
            cpp._load_final_writers(tmp_path / "nope.json")

    def test_schema_version_mismatch_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "fw.json"
        bad.write_text(
            json.dumps({"schema_version": 99, "candidates": {}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="schema_version"):
            cpp._load_final_writers(bad)

    def test_missing_required_field_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "fw.json"
        bad.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "candidates": {
                        "C1": {
                            "primary_category": "x",
                            "peak_writer_layer": 5,
                            # top_writer_layers missing
                            "primary_quality_score": 1.0,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="missing required field"):
            cpp._load_final_writers(bad)

    def test_empty_top_writers_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "fw.json"
        bad.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "candidates": {
                        "C1": {
                            "primary_category": "x",
                            "peak_writer_layer": 5,
                            "top_writer_layers": [],
                            "primary_quality_score": 1.0,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="must be a non-empty list"):
            cpp._load_final_writers(bad)

    def test_no_candidates_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "fw.json"
        bad.write_text(
            json.dumps({"schema_version": 1, "candidates": {}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="no candidates"):
            cpp._load_final_writers(bad)


# ---------------------------------------------------------------------------
# _resolve_writers / _resolve_sources / _build_plan
# ---------------------------------------------------------------------------


class TestResolveWriters:
    def test_top3_returns_full_list(self) -> None:
        record = {
            "top_writer_layers": [23, 21, 20],
            "peak_writer_layer": 23,
        }
        assert cpp._resolve_writers(record, "top3") == (23, 21, 20)

    def test_peak_returns_singleton(self) -> None:
        record = {
            "top_writer_layers": [23, 21, 20],
            "peak_writer_layer": 23,
        }
        assert cpp._resolve_writers(record, "peak") == (23,)

    def test_unknown_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown writers-mode"):
            cpp._resolve_writers(
                {"top_writer_layers": [1], "peak_writer_layer": 1}, "bogus"
            )


class TestResolveSources:
    def test_all_below_min_writer(self) -> None:
        # min(writers) = 17 → sources are 0..16
        result = cpp._resolve_sources(
            [21, 17, 23], n_layers=28, sources_mode="all_below_min_writer"
        )
        assert result == tuple(range(0, 17))

    def test_writer_at_zero_yields_empty(self) -> None:
        # min(writers) = 0 → no source layer satisfies i < j
        result = cpp._resolve_sources(
            [0, 1], n_layers=28, sources_mode="all_below_min_writer"
        )
        assert result == ()

    def test_unknown_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown sources-mode"):
            cpp._resolve_sources([5], n_layers=28, sources_mode="bogus")


class TestBuildPlan:
    def test_basic_plan(self) -> None:
        fw = {
            "schema_version": 1,
            "candidates": {
                "C1": {
                    "primary_category": "no_is_present",
                    "peak_writer_layer": 23,
                    "top_writer_layers": [23, 21, 20],
                    "primary_quality_score": 1.0,
                },
                "C2": {
                    "primary_category": "variable_equals",
                    "peak_writer_layer": 21,
                    "top_writer_layers": [21, 22, 25],
                    "primary_quality_score": 0.794,
                },
            },
        }
        plan = cpp._build_plan(
            fw,
            candidates_to_run=("C1", "C2"),
            writers_mode="top3",
            sources_mode="all_below_min_writer",
            n_layers_hint=28,
        )
        assert len(plan) == 2
        c1 = plan[0]
        assert c1["candidate_id"] == "C1"
        assert c1["primary_category"] == "no_is_present"
        assert c1["writer_layers"] == (23, 21, 20)
        # min writer = 20 → sources L0..L19
        assert c1["source_layers"] == tuple(range(20))
        assert c1["n_cells"] == 3 * 20

        c2 = plan[1]
        assert c2["primary_category"] == "variable_equals"
        # min writer for C2 = 21
        assert c2["source_layers"] == tuple(range(21))
        assert c2["n_cells"] == 3 * 21

    def test_unknown_candidate_raises(self) -> None:
        fw = {
            "schema_version": 1,
            "candidates": {"C1": {}},
        }
        with pytest.raises(ValueError, match="not in final_writers.json"):
            cpp._build_plan(
                fw,
                candidates_to_run=("C99",),
                writers_mode="top3",
                sources_mode="all_below_min_writer",
                n_layers_hint=28,
            )


# ---------------------------------------------------------------------------
# _summarize_one_cell aggregation
# ---------------------------------------------------------------------------


class TestSummarizeOneCell:
    def test_basic_aggregation(self) -> None:
        """Two pairs at the same (source, writer) cell with recoveries
        0.4 and 0.6 → mean 0.5; std with n=2, ddof=1 = 0.1414... .
        """
        row = cpp._summarize_one_cell(
            candidate_id="C1",
            source_layer=10,
            writer_layer=23,
            primary_category="no_is_present",
            n_pairs_scored=2,
            recoveries=[0.4, 0.6],
            direct_effects=[1.0, 2.0],
            freeze_attn=False,
        )
        assert row["candidate_id"] == "C1"
        assert row["source_layer"] == 10
        assert row["writer_layer"] == 23
        assert row["n_pairs_scored"] == 2
        assert row["n_pairs_finite"] == 2
        assert row["mean_recovery_fraction"] == pytest.approx(0.5)
        assert row["std_recovery_fraction"] == pytest.approx(
            math.sqrt(((0.4 - 0.5) ** 2 + (0.6 - 0.5) ** 2) / 1.0)
        )
        assert row["mean_direct_effect"] == pytest.approx(1.5)
        assert row["freeze_attn_used"] is False

    def test_all_nan_yields_nan_aggregates(self) -> None:
        """All NaN inputs → mean / std are NaN; n_pairs_finite=0."""
        row = cpp._summarize_one_cell(
            candidate_id="C1",
            source_layer=20,
            writer_layer=15,
            primary_category="cat",
            n_pairs_scored=3,
            recoveries=[float("nan")] * 3,
            direct_effects=[float("nan")] * 3,
            freeze_attn=False,
        )
        assert row["n_pairs_scored"] == 3
        assert row["n_pairs_finite"] == 0
        assert math.isnan(row["mean_recovery_fraction"])
        assert math.isnan(row["std_recovery_fraction"])
        assert math.isnan(row["mean_direct_effect"])

    def test_mixed_finite_and_nan_drops_nan(self) -> None:
        """Two finite + one NaN → mean/std computed on finite only; std
        with n=2, ddof=1 still defined.
        """
        row = cpp._summarize_one_cell(
            candidate_id="C1",
            source_layer=5,
            writer_layer=10,
            primary_category="cat",
            n_pairs_scored=3,
            recoveries=[0.4, float("nan"), 0.6],
            direct_effects=[1.0, float("nan"), 2.0],
            freeze_attn=False,
        )
        assert row["n_pairs_finite"] == 2
        assert row["mean_recovery_fraction"] == pytest.approx(0.5)
        assert row["std_recovery_fraction"] == pytest.approx(
            math.sqrt(((0.4 - 0.5) ** 2 + (0.6 - 0.5) ** 2) / 1.0)
        )

    def test_n_lt_2_yields_nan_std(self) -> None:
        """A single finite value cannot define a sample stddev with
        ddof=1; std must be NaN.
        """
        row = cpp._summarize_one_cell(
            candidate_id="C1",
            source_layer=5,
            writer_layer=10,
            primary_category="cat",
            n_pairs_scored=1,
            recoveries=[0.5],
            direct_effects=[1.0],
            freeze_attn=False,
        )
        assert row["mean_recovery_fraction"] == pytest.approx(0.5)
        assert math.isnan(row["std_recovery_fraction"])

    def test_freeze_attn_propagates(self) -> None:
        row = cpp._summarize_one_cell(
            candidate_id="C0",
            source_layer=0,
            writer_layer=1,
            primary_category="cat",
            n_pairs_scored=1,
            recoveries=[0.5],
            direct_effects=[1.0],
            freeze_attn=True,
        )
        assert row["freeze_attn_used"] is True


class TestWriteSummaryCsv:
    def test_round_trip(self, tmp_path: Path) -> None:
        rows = [
            cpp._summarize_one_cell(
                candidate_id="C1",
                source_layer=0,
                writer_layer=23,
                primary_category="cat_a",
                n_pairs_scored=2,
                recoveries=[0.4, 0.6],
                direct_effects=[1.0, 2.0],
                freeze_attn=False,
            ),
            cpp._summarize_one_cell(
                candidate_id="C2",
                source_layer=0,
                writer_layer=21,
                primary_category="cat_b",
                n_pairs_scored=1,
                recoveries=[0.5],
                direct_effects=[1.0],
                freeze_attn=True,
            ),
        ]
        path = tmp_path / "summary.csv"
        cpp._write_summary_csv(rows, path)
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames is not None
            assert reader.fieldnames[0] == "candidate_id"
            loaded = list(reader)
        assert len(loaded) == 2
        assert loaded[0]["candidate_id"] == "C1"
        assert loaded[1]["candidate_id"] == "C2"


# ---------------------------------------------------------------------------
# _parse_candidate_filter
# ---------------------------------------------------------------------------


class TestParseCandidateFilter:
    def test_default_returns_phase_1_subset(self) -> None:
        """Default = (C1, C2); C3 is intentionally excluded because
        Phase 1's quality_score=0.000 ruled it out as a meaningful
        path-patching target.
        """
        assert cpp._parse_candidate_filter(None) == cpp.DEFAULT_CANDIDATES
        assert cpp.DEFAULT_CANDIDATES == ("C1", "C2")

    def test_explicit_subset(self) -> None:
        assert cpp._parse_candidate_filter("C2") == ("C2",)
        assert cpp._parse_candidate_filter("C1,C3") == ("C1", "C3")

    def test_strips_whitespace(self) -> None:
        assert cpp._parse_candidate_filter(" C1 , C2 ") == ("C1", "C2")

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown candidate id"):
            cpp._parse_candidate_filter("C1,XX")


# ---------------------------------------------------------------------------
# main() in --dry-run mode (CI gate)
# ---------------------------------------------------------------------------


class TestMainDryRun:
    def test_dry_run_default_returns_zero(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        rc = cpp.main(["--dry-run"])
        captured = capsys.readouterr()
        assert rc == 0
        # Default = (C1, C2); C3 should not appear by default.
        assert "C1 primary=" in captured.out
        assert "C2 primary=" in captured.out
        assert "C3 primary=" not in captured.out

    def test_dry_run_explicit_c3_appears(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        rc = cpp.main(["--dry-run", "--candidates", "C3"])
        captured = capsys.readouterr()
        assert rc == 0
        assert "C3 primary=" in captured.out

    def test_dry_run_peak_mode_yields_one_writer_per_candidate(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        rc = cpp.main(["--dry-run", "--writers-mode", "peak", "--candidates", "C1"])
        captured = capsys.readouterr()
        assert rc == 0
        # Real C1 peak = 23 → writers should be [23] only.
        assert "writers=[23]" in captured.out

    def test_dry_run_unknown_candidate_exits_two(self) -> None:
        with pytest.raises(SystemExit) as exc_info:
            cpp.main(["--dry-run", "--candidates", "XX"])
        assert exc_info.value.code == 2

    def test_dry_run_missing_final_writers_returns_two(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        rc = cpp.main(
            [
                "--dry-run",
                "--final-writers-json",
                str(tmp_path / "missing.json"),
            ]
        )
        assert rc == 2
        captured = capsys.readouterr()
        assert "final_writers.json not found" in captured.err

"""Unit tests for :mod:`scripts.compute_patching_results`.

CPU-only. Exercises the dry-run / argparse / artifact-validation / CSV-
aggregation surface of the Step 3 caching script. No model load — the
torch-dependent paths (model load, ``compute_patching_results`` call,
``torch.save``) are integration-tested by the Step 6 notebook running
end-to-end on Colab L4.
"""

from __future__ import annotations

import csv
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# Reload-safe import path: by adding scripts/ to sys.path we can import
# the script as a regular module without a ``scripts.__init__`` file.
cpr = importlib.import_module("compute_patching_results")

from reamp.prompt_pairs import FilterReport  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic PatchingResult fixtures
# ---------------------------------------------------------------------------


def _fake_result(
    *,
    candidate_id: str = "C0",
    category_id: str = "cat",
    pair_idx: int = 0,
    n_layers: int = 4,
    peak_layer: int = 2,
    peak_recovery: float = 0.7,
    swing: float = 1.0,
    D_clean: float = 1.0,
    patch_all_recovery: float = 0.95,
):
    """Build a duck-typed object with the fields ``_summarize_one_category``
    actually reads. Avoids constructing a full :class:`PatchingResult`
    (which would pull in ``torch.float32`` tensor allocation for tests
    that only need the shape contract).
    """
    rf = torch.zeros(n_layers, dtype=torch.float32)
    rf[peak_layer] = peak_recovery
    return SimpleNamespace(
        candidate_id=candidate_id,
        category_id=category_id,
        pair_idx=pair_idx,
        recovery_fraction=rf,
        D_patched=rf,
        direct_effect=rf,
        D_clean=D_clean,
        D_corrupted=0.0,
        swing=swing,
        patch_all_recovery=patch_all_recovery,
        clean_tok=1,
        corrupted_tok=2,
        clean_prompt="x",
        corrupted_prompt="y",
        freeze_downstream_attn_used=False,
    )


def _empty_filter_report(n_in: int) -> FilterReport:
    return FilterReport(
        n_in=n_in,
        n_out=n_in,
        killed_token_collision=0,
        killed_clean_mismatch=0,
        killed_corrupted_mismatch=0,
        killed_multi_token_answer=0,
    )


# ---------------------------------------------------------------------------
# _validate_artifacts (dry-run path)
# ---------------------------------------------------------------------------


class TestValidateArtifacts:
    def test_loads_real_artifacts(self) -> None:
        """The real ``data/phase_1`` artifacts must validate cleanly."""
        payload = cpr._validate_artifacts(
            cpr.DEFAULT_CANDIDATES_JSON, cpr.DEFAULT_PROMPT_PAIRS_YAML
        )
        cids = {s["candidate_id"] for s in payload["candidates"]}
        assert cids == {"C1", "C2", "C3"}
        # Each summary record carries the documented fields.
        for s in payload["candidates"]:
            assert s["n_clean_prompts"] == 30
            assert isinstance(s["registered_categories"], list)

    def test_missing_candidates_json_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="candidates.json"):
            cpr._validate_artifacts(
                tmp_path / "missing.json", cpr.DEFAULT_PROMPT_PAIRS_YAML
            )

    def test_schema_version_mismatch_raises(self, tmp_path: Path) -> None:
        bad_json = tmp_path / "candidates.json"
        bad_json.write_text(
            json.dumps({"schema_version": 99, "candidates": []}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="schema_version"):
            cpr._validate_artifacts(bad_json, cpr.DEFAULT_PROMPT_PAIRS_YAML)

    def test_candidate_id_mismatch_raises(self, tmp_path: Path) -> None:
        """yaml advertises a candidate the json doesn't list (or vice versa)
        → loud error rather than silent partial run.
        """
        bad_json = tmp_path / "candidates.json"
        bad_json.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "candidates": [
                        {
                            "candidate_id": "C99",
                            "label": "x",
                            "source_layer": 0,
                            "feature_idx": 0,
                            "n_clean_prompts": 1,
                            "registered_categories": [],
                            "primary_category": None,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="candidate-id mismatch"):
            cpr._validate_artifacts(bad_json, cpr.DEFAULT_PROMPT_PAIRS_YAML)

    def test_category_set_mismatch_raises(self, tmp_path: Path) -> None:
        """``registered_categories`` in json must match
        ``contrast_categories`` in yaml for each candidate.
        """
        bad_yaml = tmp_path / "prompt_pairs.yaml"
        with cpr.DEFAULT_PROMPT_PAIRS_YAML.open("r", encoding="utf-8") as fh:
            payload = yaml.safe_load(fh)
        payload["candidates"]["C1"]["contrast_categories"] = [
            {"category_id": "fake_cat", "description": "", "corrupted_prompts": []}
        ]
        bad_yaml.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="registered_categories mismatch"):
            cpr._validate_artifacts(cpr.DEFAULT_CANDIDATES_JSON, bad_yaml)


# ---------------------------------------------------------------------------
# _summarize_one_category aggregation
# ---------------------------------------------------------------------------


class TestSummarizeOneCategory:
    def test_basic_aggregation(self) -> None:
        """Two synthetic results — one peaks at layer 2, one at layer 3.
        Mean peak layer = 2.5, mean peak recovery = 0.75, etc.
        """
        results = [
            _fake_result(peak_layer=2, peak_recovery=0.7, swing=1.0, D_clean=1.0,
                         patch_all_recovery=0.97),
            _fake_result(peak_layer=3, peak_recovery=0.8, swing=2.0, D_clean=2.0,
                         patch_all_recovery=1.99),
        ]
        row = cpr._summarize_one_category(
            candidate_id="C1",
            category_id="cat_a",
            is_primary=True,
            n_pairs_in_pool=5,
            filter_report=_empty_filter_report(5),
            results=results,
            freeze_attn=False,
        )
        assert row["candidate_id"] == "C1"
        assert row["category_id"] == "cat_a"
        assert row["is_primary"] is True
        assert row["n_pairs_scored"] == 2
        assert row["mean_peak_writer_layer"] == pytest.approx(2.5)
        assert row["std_peak_writer_layer"] == pytest.approx(0.7071067811865476)
        assert row["mean_peak_recovery_fraction"] == pytest.approx(0.75)
        assert row["mean_swing"] == pytest.approx(1.5)
        # patch_all/D_clean ratios = 0.97 and 0.995; mean ≈ 0.9825
        assert row["mean_patch_all_recovery_ratio"] == pytest.approx(
            (0.97 + 0.995) / 2
        )
        # Both ratios within [0.95, 1.05] → frac = 1.0
        assert row["frac_patch_all_within_5pct"] == pytest.approx(1.0)
        assert row["freeze_attn_used"] is False

    def test_empty_results_yields_nan_row(self) -> None:
        """Filtered-to-zero category still gets a CSV row, all numeric
        means are NaN, n_pairs_scored=0.
        """
        import math

        row = cpr._summarize_one_category(
            candidate_id="C9",
            category_id="cat_z",
            is_primary=False,
            n_pairs_in_pool=10,
            filter_report=FilterReport(
                n_in=10, n_out=0,
                killed_token_collision=10,
                killed_clean_mismatch=0,
                killed_corrupted_mismatch=0,
                killed_multi_token_answer=0,
            ),
            results=[],
            freeze_attn=False,
        )
        assert row["n_pairs_scored"] == 0
        assert row["n_pairs_in_pool"] == 10
        assert row["n_pairs_after_filter"] == 0
        assert math.isnan(row["mean_peak_writer_layer"])
        assert math.isnan(row["mean_peak_recovery_fraction"])
        assert math.isnan(row["frac_patch_all_within_5pct"])

    def test_zero_dclean_yields_nan_ratio(self) -> None:
        """D_clean ≈ 0 (degenerate) ⇒ patch-all/D_clean ratio is NaN
        rather than ±inf; the surrounding row aggregator handles it.
        """
        results = [
            _fake_result(D_clean=0.0, patch_all_recovery=0.05, swing=0.05),
        ]
        row = cpr._summarize_one_category(
            candidate_id="C0",
            category_id="cat",
            is_primary=False,
            n_pairs_in_pool=1,
            filter_report=_empty_filter_report(1),
            results=results,
            freeze_attn=False,
        )
        import math

        assert math.isnan(row["mean_patch_all_recovery_ratio"])

    def test_freeze_attn_flag_propagates(self) -> None:
        row = cpr._summarize_one_category(
            candidate_id="C0",
            category_id="cat",
            is_primary=False,
            n_pairs_in_pool=1,
            filter_report=_empty_filter_report(1),
            results=[_fake_result()],
            freeze_attn=True,
        )
        assert row["freeze_attn_used"] is True


class TestWriteSummaryCsv:
    def test_round_trip(self, tmp_path: Path) -> None:
        """``_write_summary_csv`` produces a file that csv.DictReader can
        round-trip; column order is preserved from the input dict.
        """
        rows = [
            cpr._summarize_one_category(
                candidate_id="C1",
                category_id="cat_a",
                is_primary=True,
                n_pairs_in_pool=2,
                filter_report=_empty_filter_report(2),
                results=[_fake_result()],
                freeze_attn=False,
            ),
            cpr._summarize_one_category(
                candidate_id="C2",
                category_id="cat_b",
                is_primary=False,
                n_pairs_in_pool=2,
                filter_report=_empty_filter_report(2),
                results=[],
                freeze_attn=True,
            ),
        ]
        path = tmp_path / "summary.csv"
        cpr._write_summary_csv(rows, path)
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames is not None
            assert reader.fieldnames[0] == "candidate_id"
            loaded = list(reader)
        assert len(loaded) == 2
        assert loaded[0]["candidate_id"] == "C1"
        assert loaded[1]["candidate_id"] == "C2"


class TestParseCandidateFilter:
    def test_default_returns_all(self) -> None:
        assert cpr._parse_candidate_filter(None) == cpr.ALL_CANDIDATE_IDS

    def test_subset(self) -> None:
        assert cpr._parse_candidate_filter("C2,C1") == ("C2", "C1")

    def test_strips_whitespace(self) -> None:
        assert cpr._parse_candidate_filter(" C1 , C3 ") == ("C1", "C3")

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown candidate id"):
            cpr._parse_candidate_filter("C1,XX")


# ---------------------------------------------------------------------------
# main() in --dry-run mode (CI gate)
# ---------------------------------------------------------------------------


class TestMainDryRun:
    def test_dry_run_default_returns_zero(self, capsys: pytest.CaptureFixture) -> None:
        rc = cpr.main(["--dry-run"])
        captured = capsys.readouterr()
        assert rc == 0
        assert "C1 (literal-is)" in captured.out
        assert "C2 (equals-after-number)" in captured.out
        assert "C3 (equals-after-variable)" in captured.out

    def test_dry_run_subset_filters_summary_line(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        rc = cpr.main(["--dry-run", "--candidate", "C2"])
        captured = capsys.readouterr()
        assert rc == 0
        assert "would run only: ['C2']" in captured.out

    def test_dry_run_unknown_candidate_exits_two(self) -> None:
        with pytest.raises(SystemExit) as exc_info:
            cpr.main(["--dry-run", "--candidate", "XX"])
        assert exc_info.value.code == 2

    def test_dry_run_missing_yaml_returns_two(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        rc = cpr.main(
            [
                "--dry-run",
                "--prompt-pairs-yaml",
                str(tmp_path / "missing.yaml"),
            ]
        )
        assert rc == 2
        captured = capsys.readouterr()
        assert "prompt_pairs.yaml not found" in captured.err

"""Unit tests for :mod:`scripts.render_phase_1_figures`.

CPU-only. Covers the parsing helpers, the primary-category resolver
chain, the carry-metadata lookup, and an end-to-end dry-run-style
``main()`` invocation that synthesizes a tiny ``patching_results.pt``
on disk and verifies every expected PNG (multi-panel + per-candidate
+ C3 carry split + manifest) gets written.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import pytest
import torch
import yaml

matplotlib.use("Agg")  # headless

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

rpf = importlib.import_module("render_phase_1_figures")


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


def _fake_result(
    *,
    candidate_id: str,
    category_id: str,
    pair_idx: int,
    n_layers: int = 6,
    peak_layer: int = 2,
    peak_recovery: float = 0.5,
):
    """Duck-typed :class:`PatchingResult` shim with only the fields
    the render script reads (``recovery_fraction``, ``direct_effect``,
    ``candidate_id``, ``category_id``, ``pair_idx``).
    """
    rec = torch.zeros(n_layers, dtype=torch.float32)
    rec[peak_layer] = peak_recovery
    return SimpleNamespace(
        candidate_id=candidate_id,
        category_id=category_id,
        pair_idx=pair_idx,
        recovery_fraction=rec,
        direct_effect=rec,
    )


def _write_results_pt(path: Path, results: dict[str, list]) -> None:
    payload = {
        "model_name": "fake-model",
        "clt_name": "fake-clt",
        "dtype": "float32",
        "freeze_downstream_attn": False,
        "candidates_run": list(results.keys()),
        "limit_pairs": None,
        "elapsed_s": 0.1,
        "results": results,
    }
    torch.save(payload, path)


def _write_minimal_artifacts(
    base: Path,
    *,
    c1_primary: str | None = None,
    include_c3_carry: bool = True,
) -> tuple[Path, Path, Path]:
    """Produce ``patching_results.pt``, ``candidates.json``, and
    ``prompt_pairs.yaml`` in ``base/`` with the structure the render
    script expects. C1 has two registered categories so the resolver
    chain has something to choose between; C2 and C3 each have one.
    """
    results = {
        "C1": [
            _fake_result(candidate_id="C1", category_id="no_is_present",
                         pair_idx=0, peak_layer=2, peak_recovery=0.7),
            _fake_result(candidate_id="C1", category_id="no_is_present",
                         pair_idx=1, peak_layer=2, peak_recovery=0.5),
            _fake_result(candidate_id="C1", category_id="past_tense_was",
                         pair_idx=0, peak_layer=3, peak_recovery=0.3),
            _fake_result(candidate_id="C1", category_id="past_tense_was",
                         pair_idx=1, peak_layer=3, peak_recovery=0.4),
        ],
        "C2": [
            _fake_result(candidate_id="C2", category_id="variable_equals",
                         pair_idx=0, peak_layer=4, peak_recovery=0.8),
            _fake_result(candidate_id="C2", category_id="variable_equals",
                         pair_idx=1, peak_layer=4, peak_recovery=0.6),
        ],
        "C3": [
            _fake_result(candidate_id="C3", category_id="number_equals",
                         pair_idx=0, peak_layer=3, peak_recovery=0.5),
            _fake_result(candidate_id="C3", category_id="number_equals",
                         pair_idx=1, peak_layer=3, peak_recovery=0.4),
            _fake_result(candidate_id="C3", category_id="number_equals",
                         pair_idx=2, peak_layer=3, peak_recovery=0.6),
        ],
    }
    pt_path = base / "patching_results.pt"
    _write_results_pt(pt_path, results)

    candidates = {
        "schema_version": 1,
        "candidates": [
            {"candidate_id": "C1", "label": "literal-is",
             "registered_categories": ["no_is_present", "past_tense_was"],
             "primary_category": c1_primary},
            {"candidate_id": "C2", "label": "equals-after-number",
             "registered_categories": ["variable_equals"],
             "primary_category": "variable_equals"},
            {"candidate_id": "C3", "label": "equals-after-variable",
             "registered_categories": ["number_equals"],
             "primary_category": "number_equals"},
        ],
    }
    cand_path = base / "candidates.json"
    cand_path.write_text(json.dumps(candidates), encoding="utf-8")

    # Carry metadata: pair_idx 0 -> True, 1 -> False, 2 -> None on
    # C3's number_equals category. The render script's carry-split
    # path needs at least one True / False to fire.
    pair_meta = (
        [{"carry": True}, {"carry": False}, {"carry": None}]
        if include_c3_carry
        else [{"carry": None}, {"carry": None}, {"carry": None}]
    )
    pp_payload = {
        "schema_version": 1,
        "candidates": {
            "C1": {"contrast_categories": [
                {"category_id": "no_is_present", "pair_metadata": None},
                {"category_id": "past_tense_was", "pair_metadata": None},
            ]},
            "C2": {"contrast_categories": [
                {"category_id": "variable_equals", "pair_metadata": None},
            ]},
            "C3": {"contrast_categories": [
                {"category_id": "number_equals", "pair_metadata": pair_meta},
            ]},
        },
    }
    yaml_path = base / "prompt_pairs.yaml"
    yaml_path.write_text(yaml.safe_dump(pp_payload), encoding="utf-8")

    return pt_path, cand_path, yaml_path


# ---------------------------------------------------------------------------
# _parse_primary_overrides / _parse_candidate_filter
# ---------------------------------------------------------------------------


class TestParsePrimaryOverrides:
    def test_empty_returns_empty_dict(self) -> None:
        assert rpf._parse_primary_overrides(None) == {}
        assert rpf._parse_primary_overrides("") == {}

    def test_basic_pairs(self) -> None:
        assert rpf._parse_primary_overrides("C1=foo,C2=bar") == {
            "C1": "foo", "C2": "bar",
        }

    def test_strips_whitespace(self) -> None:
        assert rpf._parse_primary_overrides(" C1 = foo , C3 = baz ") == {
            "C1": "foo", "C3": "baz",
        }

    def test_unknown_candidate_raises(self) -> None:
        with pytest.raises(ValueError, match="C99"):
            rpf._parse_primary_overrides("C99=foo")

    def test_missing_equals_raises(self) -> None:
        with pytest.raises(ValueError, match="must be CID=CAT_ID"):
            rpf._parse_primary_overrides("C1foo")

    def test_empty_category_raises(self) -> None:
        with pytest.raises(ValueError, match="empty category"):
            rpf._parse_primary_overrides("C1=")


class TestParseCandidateFilter:
    def test_default_returns_all(self) -> None:
        assert rpf._parse_candidate_filter(None) == ("C1", "C2", "C3")

    def test_subset(self) -> None:
        assert rpf._parse_candidate_filter("C1, C3") == ("C1", "C3")

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="not in"):
            rpf._parse_candidate_filter("C99")


# ---------------------------------------------------------------------------
# _resolve_primary precedence chain
# ---------------------------------------------------------------------------


class TestResolvePrimary:
    def _candidates(self, c1_primary: str | None = None) -> dict:
        return {
            "C1": {"primary_category": c1_primary},
            "C2": {"primary_category": "variable_equals"},
        }

    def test_cli_override_wins(self) -> None:
        results = [_fake_result(candidate_id="C1", category_id="x", pair_idx=0)]
        cat, src = rpf._resolve_primary(
            "C1",
            cli_overrides={"C1": "explicit"},
            final_writers={"C1": "from_writers"},
            candidates=self._candidates(c1_primary="from_json"),
            results=results,
        )
        assert cat == "explicit"
        assert "cli" in src

    def test_final_writers_when_no_cli(self) -> None:
        results = [_fake_result(candidate_id="C1", category_id="x", pair_idx=0)]
        cat, src = rpf._resolve_primary(
            "C1",
            cli_overrides={},
            final_writers={"C1": "from_writers"},
            candidates=self._candidates(c1_primary="from_json"),
            results=results,
        )
        assert cat == "from_writers"
        assert "final_writers" in src

    def test_candidates_json_when_no_writers(self) -> None:
        results = [_fake_result(candidate_id="C1", category_id="x", pair_idx=0)]
        cat, src = rpf._resolve_primary(
            "C1",
            cli_overrides={},
            final_writers={},
            candidates=self._candidates(c1_primary="from_json"),
            results=results,
        )
        assert cat == "from_json"
        assert "candidates.json" in src

    def test_empirical_fallback_when_all_blank(self) -> None:
        # Two categories: A peaks at 0.9, B peaks at 0.3 → fallback picks A.
        results = [
            _fake_result(candidate_id="C1", category_id="A", pair_idx=0,
                         peak_recovery=0.9),
            _fake_result(candidate_id="C1", category_id="B", pair_idx=0,
                         peak_recovery=0.3),
        ]
        cat, src = rpf._resolve_primary(
            "C1",
            cli_overrides={},
            final_writers={},
            candidates=self._candidates(c1_primary=None),
            results=results,
        )
        assert cat == "A"
        assert "empirical" in src

    def test_empty_results_returns_none(self) -> None:
        cat, src = rpf._resolve_primary(
            "C1",
            cli_overrides={},
            final_writers={},
            candidates=self._candidates(c1_primary=None),
            results=[],
        )
        assert cat is None
        assert src == "empty-results"


# ---------------------------------------------------------------------------
# _carry_metadata_for_pair
# ---------------------------------------------------------------------------


class TestCarryMetadataLookup:
    def test_returns_carry_when_present(self) -> None:
        yaml_block = {
            "contrast_categories": [
                {"category_id": "number_equals",
                 "pair_metadata": [
                     {"carry": True}, {"carry": False}, {"carry": None},
                 ]},
            ],
        }
        assert rpf._carry_metadata_for_pair(yaml_block, "number_equals", 0) is True
        assert rpf._carry_metadata_for_pair(yaml_block, "number_equals", 1) is False
        assert rpf._carry_metadata_for_pair(yaml_block, "number_equals", 2) is None

    def test_returns_none_for_unknown_category(self) -> None:
        yaml_block = {"contrast_categories": []}
        assert rpf._carry_metadata_for_pair(yaml_block, "anything", 0) is None

    def test_returns_none_for_out_of_range_idx(self) -> None:
        yaml_block = {
            "contrast_categories": [
                {"category_id": "x", "pair_metadata": [{"carry": True}]},
            ],
        }
        assert rpf._carry_metadata_for_pair(yaml_block, "x", 99) is None

    def test_returns_none_when_pair_metadata_is_null(self) -> None:
        yaml_block = {
            "contrast_categories": [
                {"category_id": "x", "pair_metadata": None},
            ],
        }
        assert rpf._carry_metadata_for_pair(yaml_block, "x", 0) is None


# ---------------------------------------------------------------------------
# main() end-to-end smoke test
# ---------------------------------------------------------------------------


class TestMainEndToEnd:
    def _run(
        self, tmp_path: Path, *,
        extra_argv: list[str] | None = None,
        c1_primary: str | None = "no_is_present",
        include_c3_carry: bool = True,
    ) -> tuple[int, Path]:
        pt, cand, yml = _write_minimal_artifacts(
            tmp_path, c1_primary=c1_primary,
            include_c3_carry=include_c3_carry,
        )
        fig_dir = tmp_path / "figures"
        argv = [
            "--results", str(pt),
            "--candidates-json", str(cand),
            "--prompt-pairs-yaml", str(yml),
            "--final-writers", str(tmp_path / "does_not_exist.json"),
            "--fig-dir", str(fig_dir),
        ] + (extra_argv or [])
        rc = rpf.main(argv)
        return rc, fig_dir

    def test_full_run_produces_all_expected_pngs(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        rc, fig_dir = self._run(tmp_path)
        assert rc == 0
        for name in (
            "fig3_recovery_fraction.png",
            "c1_recovery.png",
            "c2_recovery.png",
            "c3_recovery.png",
            "fig3_c3_carry_split.png",
            "manifest.json",
        ):
            p = fig_dir / name
            assert p.exists(), f"missing: {p}"
            if name.endswith(".png"):
                assert p.stat().st_size > 1000, f"PNG too small: {p}"

        manifest = json.loads((fig_dir / "manifest.json").read_text())
        assert set(manifest["candidates"].keys()) == {"C1", "C2", "C3"}
        # C1 falls back to candidates.json's primary (no_is_present);
        # only those pairs survive the category filter, hence n_pairs=2.
        assert manifest["candidates"]["C1"]["category"] == "no_is_present"
        assert manifest["candidates"]["C1"]["n_pairs"] == 2
        assert "carry_split_png" in manifest["candidates"]["C3"]

    def test_cli_override_changes_c1_category(self, tmp_path: Path) -> None:
        rc, fig_dir = self._run(
            tmp_path, extra_argv=["--primary", "C1=past_tense_was"],
        )
        assert rc == 0
        manifest = json.loads((fig_dir / "manifest.json").read_text())
        assert manifest["candidates"]["C1"]["category"] == "past_tense_was"
        assert manifest["candidates"]["C1"]["n_pairs"] == 2

    def test_subset_candidate_filter_skips_others(self, tmp_path: Path) -> None:
        rc, fig_dir = self._run(
            tmp_path, extra_argv=["--candidate", "C2"],
        )
        assert rc == 0
        # Only C2 PNG; multi-panel skipped because <2 candidates.
        assert (fig_dir / "c2_recovery.png").exists()
        assert not (fig_dir / "c1_recovery.png").exists()
        assert not (fig_dir / "c3_recovery.png").exists()
        assert not (fig_dir / "fig3_recovery_fraction.png").exists()
        assert not (fig_dir / "fig3_c3_carry_split.png").exists()

    def test_c3_carry_split_skipped_when_no_carry_pairs(
        self, tmp_path: Path
    ) -> None:
        rc, fig_dir = self._run(tmp_path, include_c3_carry=False)
        assert rc == 0
        # C3's per-candidate PNG still renders, but the carry split does not.
        assert (fig_dir / "c3_recovery.png").exists()
        assert not (fig_dir / "fig3_c3_carry_split.png").exists()
        manifest = json.loads((fig_dir / "manifest.json").read_text())
        assert "carry_split_png" not in manifest["candidates"]["C3"]

    def test_missing_results_pt_returns_two(self, tmp_path: Path) -> None:
        # No artifacts written; the script should refuse.
        cand_path = tmp_path / "candidates.json"
        cand_path.write_text(json.dumps({
            "schema_version": 1,
            "candidates": [
                {"candidate_id": "C1", "primary_category": None,
                 "registered_categories": []},
            ],
        }))
        yml_path = tmp_path / "prompt_pairs.yaml"
        yml_path.write_text(yaml.safe_dump({
            "schema_version": 1, "candidates": {},
        }))
        rc = rpf.main([
            "--results", str(tmp_path / "does_not_exist.pt"),
            "--candidates-json", str(cand_path),
            "--prompt-pairs-yaml", str(yml_path),
            "--final-writers", str(tmp_path / "absent.json"),
            "--fig-dir", str(tmp_path / "figures"),
        ])
        assert rc == 2

    def test_unknown_primary_override_returns_two(self, tmp_path: Path) -> None:
        pt, cand, yml = _write_minimal_artifacts(tmp_path)
        rc = rpf.main([
            "--results", str(pt),
            "--candidates-json", str(cand),
            "--prompt-pairs-yaml", str(yml),
            "--final-writers", str(tmp_path / "absent.json"),
            "--fig-dir", str(tmp_path / "figures"),
            "--primary", "C99=foo",
        ])
        assert rc == 2

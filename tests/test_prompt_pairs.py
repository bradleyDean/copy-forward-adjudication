"""Unit tests for :mod:`reamp.prompt_pairs`.

CPU-only; no model load. Mocks ``decode_fn`` and ``activation_fn`` to
exercise :func:`apply_correctness_filter` and
:func:`score_contrast_category` deterministically.
"""

from __future__ import annotations

import dataclasses

import pytest

from reamp.prompt_pairs import (
    CandidateFeatureSpec,
    ContrastCategory,
    ContrastQualityReport,
    FilterReport,
    PromptPair,
    apply_correctness_filter,
    expand_to_pairs,
    score_contrast_category,
    spec_to_dict,
)


def _toy_spec(
    *,
    n_clean: int = 3,
    n_corrupted: int | None = None,
    extra_categories: tuple[ContrastCategory, ...] = (),
) -> CandidateFeatureSpec:
    """Build a small CandidateFeatureSpec for unit-test use."""
    n_corrupted = n_corrupted if n_corrupted is not None else n_clean
    return CandidateFeatureSpec(
        candidate_id="C0",
        source_layer=0,
        feature_idx=42,
        label="toy",
        clean_prompts=tuple(f"clean_{i}" for i in range(n_clean)),
        clean_source="unit_test_fixture",
        contrast_categories=(
            ContrastCategory(
                category_id="cat_a",
                description="toy contrast",
                corrupted_prompts=tuple(f"corrupt_{i}" for i in range(n_corrupted)),
            ),
            *extra_categories,
        ),
    )


# ---------------------------------------------------------------------------
# 1. expand_to_pairs parallel-length contract
# ---------------------------------------------------------------------------


class TestExpandToPairs:
    def test_pairs_by_index(self) -> None:
        spec = _toy_spec(n_clean=3)
        pairs = expand_to_pairs(spec, "cat_a")
        assert [p.clean_prompt for p in pairs] == ["clean_0", "clean_1", "clean_2"]
        assert [p.corrupted_prompt for p in pairs] == [
            "corrupt_0",
            "corrupt_1",
            "corrupt_2",
        ]
        assert [p.pair_idx for p in pairs] == [0, 1, 2]

    def test_mismatched_lengths_raises(self) -> None:
        spec = _toy_spec(n_clean=3, n_corrupted=2)
        with pytest.raises(ValueError, match="parallel by index"):
            expand_to_pairs(spec, "cat_a")

    def test_unknown_category_raises(self) -> None:
        spec = _toy_spec(n_clean=2)
        with pytest.raises(KeyError, match="cat_missing"):
            expand_to_pairs(spec, "cat_missing")

    def test_metadata_carried_through(self) -> None:
        spec = CandidateFeatureSpec(
            candidate_id="C0",
            source_layer=0,
            feature_idx=42,
            label="toy",
            clean_prompts=("a", "b"),
            clean_source="fixture",
            contrast_categories=(
                ContrastCategory(
                    category_id="cat_a",
                    description="d",
                    corrupted_prompts=("ca", "cb"),
                    pair_metadata=({"carry": True}, {"carry": False}),
                ),
            ),
        )
        pairs = expand_to_pairs(spec, "cat_a")
        assert pairs[0].metadata_dict() == {"carry": True}
        assert pairs[1].metadata_dict() == {"carry": False}


# ---------------------------------------------------------------------------
# 2. correctness filter — token-collision and answer-mismatch behavior
# ---------------------------------------------------------------------------


class TestCorrectnessFilter:
    def _decode_fn_factory(self, table: dict[str, tuple[int, str, bool]]):
        return lambda prompt: table[prompt]

    def test_rejects_token_collision(self) -> None:
        pairs = [
            PromptPair(
                candidate_id="C0",
                category_id="cat",
                pair_idx=0,
                clean_prompt="clean",
                corrupted_prompt="corrupted",
            ),
        ]
        decode_fn = self._decode_fn_factory(
            {"clean": (5, " foo", True), "corrupted": (5, " foo", True)}
        )
        survivors, report = apply_correctness_filter(pairs, decode_fn=decode_fn)
        assert survivors == []
        assert report.killed_token_collision == 1
        assert report.killed_clean_mismatch == 0
        assert report.n_in == 1
        assert report.n_out == 0

    def test_rejects_clean_answer_mismatch(self) -> None:
        pairs = [
            PromptPair(
                candidate_id="C0",
                category_id="cat",
                pair_idx=0,
                clean_prompt="clean",
                corrupted_prompt="corrupted",
                clean_answer_tok_str=" Paris",
                corrupted_answer_tok_str=None,
            ),
        ]
        decode_fn = self._decode_fn_factory(
            {"clean": (1, " London", True), "corrupted": (2, " ?", True)}
        )
        survivors, report = apply_correctness_filter(pairs, decode_fn=decode_fn)
        assert survivors == []
        assert report.killed_clean_mismatch == 1

    def test_accepts_correct_pair(self) -> None:
        pairs = [
            PromptPair(
                candidate_id="C0",
                category_id="cat",
                pair_idx=0,
                clean_prompt="clean",
                corrupted_prompt="corrupted",
                clean_answer_tok_str=" Paris",
                corrupted_answer_tok_str=None,
            ),
        ]
        decode_fn = self._decode_fn_factory(
            {"clean": (1, " Paris", True), "corrupted": (2, " London", True)}
        )
        survivors, report = apply_correctness_filter(pairs, decode_fn=decode_fn)
        assert len(survivors) == 1
        assert survivors[0] is pairs[0]
        assert report.n_out == 1

    def test_rejects_multi_token_answer(self) -> None:
        pairs = [
            PromptPair(
                candidate_id="C0",
                category_id="cat",
                pair_idx=0,
                clean_prompt="clean",
                corrupted_prompt="corrupted",
            ),
        ]
        decode_fn = self._decode_fn_factory(
            {"clean": (1, " 1", False), "corrupted": (2, " 2", True)}
        )
        survivors, report = apply_correctness_filter(pairs, decode_fn=decode_fn)
        assert survivors == []
        assert report.killed_multi_token_answer == 1


# ---------------------------------------------------------------------------
# 3. quality score extremes
# ---------------------------------------------------------------------------


class TestQualityScore:
    def _make_pairs(self, n: int) -> list[PromptPair]:
        return [
            PromptPair(
                candidate_id="C0",
                category_id="cat",
                pair_idx=i,
                clean_prompt=f"c{i}",
                corrupted_prompt=f"x{i}",
            )
            for i in range(n)
        ]

    def test_all_passing_yields_score_one(self) -> None:
        pairs = self._make_pairs(4)
        # Strong clean, near-zero corrupted, large ratio.
        # median_active = 1.0 -> clean threshold 0.5, corrupted threshold 0.1.
        activations = {
            "c0": (2.0, 1),
            "c1": (3.0, 2),
            "c2": (1.5, 3),
            "c3": (4.0, 4),
            "x0": (0.001, 9_000),
            "x1": (0.002, 9_500),
            "x2": (0.001, 10_000),
            "x3": (0.0, 19_999),
        }
        report = score_contrast_category(
            pairs,
            candidate_id="C0",
            category_id="cat",
            activation_fn=lambda p: activations[p],
            median_active_activation=1.0,
        )
        assert report.quality_score == pytest.approx(1.0, abs=1e-6)
        assert report.n_good_pairs == 4
        assert all(report.passes_clean_active)
        assert all(report.passes_corrupted_inactive)
        assert all(report.passes_ratio)

    def test_all_failing_yields_score_zero(self) -> None:
        pairs = self._make_pairs(3)
        # Weak clean, strong corrupted -> all three checks fail.
        activations = {
            "c0": (0.01, 5_000),
            "c1": (0.01, 6_000),
            "c2": (0.01, 7_000),
            "x0": (5.0, 10),
            "x1": (5.0, 15),
            "x2": (5.0, 20),
        }
        report = score_contrast_category(
            pairs,
            candidate_id="C0",
            category_id="cat",
            activation_fn=lambda p: activations[p],
            median_active_activation=1.0,
        )
        assert report.quality_score == 0.0
        assert report.n_good_pairs == 0

    def test_partial_pass_yields_intermediate_score(self) -> None:
        pairs = self._make_pairs(2)
        # Pair 0: passes everything; pair 1: passes only ratio (clean below
        # threshold AND rank_active too high).
        activations = {
            "c0": (2.0, 1),
            "c1": (0.3, 100),  # below 0.5*median=0.5 AND rank>50 -> fails clean_active
            "x0": (0.0, 19_999),  # passes corrupted_inactive
            "x1": (0.05, 800),  # below 0.1*median=0.1 AND rank>500 -> passes inactive
        }
        report = score_contrast_category(
            pairs,
            candidate_id="C0",
            category_id="cat",
            activation_fn=lambda p: activations[p],
            median_active_activation=1.0,
        )
        # Clean-active pass-rate = 1/2; the other two = 1/2 (pair 1 ratio
        # 0.3/0.05=6>5 passes; pair 0 also passes ratio).
        # Actually pair 0 passes all three; pair 1 passes inactive + ratio.
        # So rates are: clean_active=1/2, corrupted_inactive=2/2, ratio=2/2.
        # geometric_mean = (0.5*1.0*1.0)**(1/3) ~ 0.7937
        assert 0.7 < report.quality_score < 0.85
        assert report.n_good_pairs == 1


# ---------------------------------------------------------------------------
# 4. dataclass immutability + __post_init__ validation
# ---------------------------------------------------------------------------


class TestDataclassContracts:
    def test_prompt_pair_is_frozen(self) -> None:
        p = PromptPair(
            candidate_id="C0",
            category_id="cat",
            pair_idx=0,
            clean_prompt="a",
            corrupted_prompt="b",
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            p.clean_prompt = "c"  # type: ignore[misc]

    def test_filter_report_is_frozen(self) -> None:
        r = FilterReport(0, 0, 0, 0, 0, 0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            r.n_out = 5  # type: ignore[misc]

    def test_contrast_category_validates_parallel_lengths(self) -> None:
        with pytest.raises(ValueError, match="length"):
            ContrastCategory(
                category_id="x",
                description="d",
                corrupted_prompts=("a", "b", "c"),
                pair_metadata=({"k": 1}, {"k": 2}),  # length mismatch
            )

    def test_candidate_spec_validates_unique_category_ids(self) -> None:
        cat = ContrastCategory("cat_a", "d", corrupted_prompts=("x",))
        with pytest.raises(ValueError, match="duplicate"):
            CandidateFeatureSpec(
                candidate_id="C0",
                source_layer=0,
                feature_idx=1,
                label="t",
                clean_prompts=("a",),
                clean_source="fix",
                contrast_categories=(cat, cat),
            )

    def test_candidate_spec_validates_primary_category_membership(self) -> None:
        with pytest.raises(ValueError, match="primary_category"):
            CandidateFeatureSpec(
                candidate_id="C0",
                source_layer=0,
                feature_idx=1,
                label="t",
                clean_prompts=("a",),
                clean_source="fix",
                contrast_categories=(
                    ContrastCategory("cat_a", "d", corrupted_prompts=("x",)),
                ),
                primary_category="not_a_real_category",
            )


# ---------------------------------------------------------------------------
# 5. spec_to_dict round-trip shape (sanity check on YAML output)
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_spec_to_dict_has_expected_keys(self) -> None:
        spec = _toy_spec(n_clean=2)
        d = spec_to_dict(spec)
        assert d["candidate_id"] == "C0"
        assert d["clean_prompts"] == ["clean_0", "clean_1"]
        assert d["contrast_categories"][0]["category_id"] == "cat_a"
        assert "corrupted_prompts" in d["contrast_categories"][0]

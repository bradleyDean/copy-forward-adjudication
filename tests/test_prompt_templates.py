"""Unit tests for :mod:`reamp.prompt_templates`.

CPU-only; no model load. Verifies the candidate spec builders are
deterministic, register the right contrast categories, and (for C2/C3)
emit pre-`=` token classes that the feature description claims they
should.
"""

from __future__ import annotations

import re

import pytest

from reamp.prompt_pairs import expand_to_pairs
from reamp.prompt_templates import (
    C1_FEATURE_IDX,
    C1_SOURCE_LAYER,
    C2_FEATURE_IDX,
    C2_SOURCE_LAYER,
    C3_FEATURE_IDX,
    C3_SOURCE_LAYER,
    build_all_specs,
    build_c1_spec,
    build_c2_spec,
    build_c3_spec,
)


# ---------------------------------------------------------------------------
# 1. C1 registers three categories with the expected IDs
# ---------------------------------------------------------------------------


class TestC1Spec:
    def test_three_contrast_categories_registered(self) -> None:
        spec = build_c1_spec()
        ids = [c.category_id for c in spec.contrast_categories]
        assert ids == ["no_is_present", "past_tense_was", "literal_is_to_abstract_is"]

    def test_clean_prompts_all_contain_is(self) -> None:
        spec = build_c1_spec()
        for prompt in spec.clean_prompts:
            assert " is" in prompt, (
                f"C1 clean prompt missing the literal 'is' surface trigger: {prompt!r}"
            )

    def test_no_is_corrupted_prompts_drop_is(self) -> None:
        spec = build_c1_spec()
        cat = spec.get_category("no_is_present")
        for clean, corrupted in zip(spec.clean_prompts, cat.corrupted_prompts):
            # 'is' word boundary check (allow the word 'this', 'his', etc.)
            tokens_corrupted = re.findall(r"\bis\b", corrupted)
            assert tokens_corrupted == [], (
                f"no_is_present corrupted prompt still contains 'is' as a "
                f"word: {corrupted!r} (paired with clean: {clean!r})"
            )

    def test_past_tense_was_swap_is_minimal(self) -> None:
        spec = build_c1_spec()
        cat = spec.get_category("past_tense_was")
        for clean, corrupted in zip(spec.clean_prompts, cat.corrupted_prompts):
            assert re.search(r"\bwas\b", corrupted), (
                f"past_tense_was corrupted missing 'was': {corrupted!r}"
            )
            # Only the 'is' token should have changed; the surrounding
            # noun phrase (everything before " is" in the clean prompt)
            # should appear verbatim in the corrupted prompt.
            stem = clean.split(" is")[0]
            assert stem in corrupted, (
                f"past_tense_was changed more than just is->was: "
                f"clean={clean!r} corrupted={corrupted!r}"
            )

    def test_clean_answer_overrides_match_clean_prompts_length(self) -> None:
        spec = build_c1_spec()
        for cat in spec.contrast_categories:
            assert cat.clean_answer_overrides is not None
            assert len(cat.clean_answer_overrides) == len(spec.clean_prompts)

    def test_feature_identifiers_locked(self) -> None:
        spec = build_c1_spec()
        assert spec.source_layer == C1_SOURCE_LAYER == 0
        assert spec.feature_idx == C1_FEATURE_IDX == 20001


# ---------------------------------------------------------------------------
# 2. C2 / C3 equals pools have disjoint pre-`=` token classes
# ---------------------------------------------------------------------------


def _last_char_before_equals(prompt: str) -> str:
    """Return the last non-space character before the `=` in ``prompt``.

    The candidate features distinguish "= after a number" (digit) vs
    "= after a variable / non-numeric" (letter), so the surface
    discriminator each template must satisfy is narrow: the single
    character immediately preceding the trailing whitespace+`=` should
    fall into one of those two classes. Punctuation (``)``, ``,``,
    ``.``, etc.) is ambiguous and disallowed by these tests.
    """
    idx = prompt.rfind("=")
    if idx <= 0:
        raise ValueError(f"prompt has no '=' to inspect: {prompt!r}")
    j = idx - 1
    while j >= 0 and prompt[j] == " ":
        j -= 1
    if j < 0:
        raise ValueError(f"prompt has no non-space content before '=': {prompt!r}")
    return prompt[j]


class TestEqualsTemplates:
    def test_c2_clean_pool_pre_equals_is_digit(self) -> None:
        spec = build_c2_spec()
        for prompt in spec.clean_prompts:
            ch = _last_char_before_equals(prompt)
            assert ch.isdigit(), (
                f"C2 clean prompt's last char before '=' must be a digit; "
                f"got {ch!r} in prompt {prompt!r}"
            )

    def test_c3_clean_pool_pre_equals_is_ascii_letter(self) -> None:
        spec = build_c3_spec()
        for prompt in spec.clean_prompts:
            ch = _last_char_before_equals(prompt)
            assert ch.isalpha() and ch.isascii(), (
                f"C3 clean prompt's last char before '=' must be an ASCII "
                f"letter; got {ch!r} in prompt {prompt!r}"
            )

    def test_c2_and_c3_pair_lists_are_role_swapped(self) -> None:
        c2 = build_c2_spec()
        c3 = build_c3_spec()
        cat_c2 = c2.get_category("variable_equals")
        cat_c3 = c3.get_category("number_equals")
        # C2's clean = C3's corrupted
        assert tuple(c2.clean_prompts) == tuple(cat_c3.corrupted_prompts)
        # C3's clean = C2's corrupted
        assert tuple(c3.clean_prompts) == tuple(cat_c2.corrupted_prompts)

    def test_feature_identifiers_locked(self) -> None:
        c2 = build_c2_spec()
        c3 = build_c3_spec()
        assert (c2.source_layer, c2.feature_idx) == (C2_SOURCE_LAYER, C2_FEATURE_IDX)
        assert (c3.source_layer, c3.feature_idx) == (C3_SOURCE_LAYER, C3_FEATURE_IDX)


# ---------------------------------------------------------------------------
# 3. Carry-flag matches the actual arithmetic
# ---------------------------------------------------------------------------


class TestCarryFlag:
    def test_carry_flag_matches_two_digit_units_sum(self) -> None:
        # C2 (or equivalently C3 — same metadata source) carries the flag.
        spec = build_c2_spec()
        cat = spec.get_category("variable_equals")
        assert cat.pair_metadata is not None
        for prompt, meta in zip(spec.clean_prompts, cat.pair_metadata):
            m = re.search(r"(\d+)\s*\+\s*(\d+)", prompt)
            if m is None:
                assert meta.get("carry") is None, (
                    f"prompt without 'a+b' arithmetic should have carry=None: "
                    f"{prompt!r} got {meta}"
                )
            else:
                a, b = int(m.group(1)), int(m.group(2))
                expected = ((a % 10) + (b % 10)) >= 10
                assert meta.get("carry") is expected, (
                    f"carry-flag mismatch for {prompt!r}: "
                    f"a={a} b={b} expected={expected} got={meta.get('carry')}"
                )

    def test_carry_split_has_both_classes_present(self) -> None:
        """Sanity: the equals templates contain at least one carry=True
        and one carry=False pair, so the C3 carry-vs-no-carry sub-plot is
        not vacuous."""
        spec = build_c2_spec()
        cat = spec.get_category("variable_equals")
        assert cat.pair_metadata is not None
        carries = [m.get("carry") for m in cat.pair_metadata]
        assert True in carries, "no carry=True pairs in equals templates"
        assert False in carries, "no carry=False pairs in equals templates"


# ---------------------------------------------------------------------------
# 4. Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_build_all_specs_idempotent(self) -> None:
        first = build_all_specs()
        second = build_all_specs()
        for cid in ("C1", "C2", "C3"):
            assert first[cid].clean_prompts == second[cid].clean_prompts
            assert len(first[cid].contrast_categories) == len(
                second[cid].contrast_categories
            )
            for fc, sc in zip(
                first[cid].contrast_categories, second[cid].contrast_categories
            ):
                assert fc.corrupted_prompts == sc.corrupted_prompts
                assert fc.pair_metadata == sc.pair_metadata

    def test_expand_to_pairs_is_deterministic(self) -> None:
        spec = build_c1_spec()
        a = expand_to_pairs(spec, "no_is_present")
        b = expand_to_pairs(spec, "no_is_present")
        assert a == b


# ---------------------------------------------------------------------------
# 5. Pair-pool size meets the planning lower bound
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cid", ["C1", "C2", "C3"])
def test_each_candidate_has_at_least_30_template_pairs(cid: str) -> None:
    """Templates must generate ≥30 candidate pairs upstream of filtering
    (the plan targets ≥15 surviving pairs after correctness +
    verification, with 30–60 generated upstream).
    """
    spec = build_all_specs()[cid]
    for cat in spec.contrast_categories:
        assert len(cat.corrupted_prompts) >= 30, (
            f"{cid}/{cat.category_id}: only {len(cat.corrupted_prompts)} pairs"
        )

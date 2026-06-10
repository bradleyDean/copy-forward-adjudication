"""Tests for ``reamp.inputs`` — Phase 0a curated input pipeline.

Covers: generator counts and structure; ``CuratedPrompt.__iter__`` shape;
the ``assert_last_token_is_equals`` helper and the broader
``tokenize_sanity_check``; ``filter_correct`` on a lightweight stub model;
JSON save/load round-trip.

The tokenization-level tests use GPT-2's tokenizer (small, cached by
``transformers``) as a stand-in for Qwen3's BPE; both produce a bare
``"="`` token at the end of ``"{a}+{b}="``. Model-level tests avoid any
real LM to keep the pytest suite fast and CPU-only.
"""

from __future__ import annotations

import pytest
import torch

from reamp.inputs import (
    CuratedPrompt,
    _is_correct_continuation,
    assert_last_token_is_equals,
    filter_correct,
    generate_arith_1d_prompts,
    generate_arith_2d_prompts,
    generate_arith_mixed_prompts,
    generate_nonarith_prompts,
    generate_phase_0a_prompts,
    load_curated_set,
    save_curated_set,
    target_position,
    tokenize_sanity_check,
)


@pytest.fixture(scope="module")
def gpt2_tokenizer():
    """Lightweight BPE tokenizer for generator-level tests."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("gpt2")


# ---------------------------------------------------------------------------
# Generator counts and structure
# ---------------------------------------------------------------------------


def test_generate_arith_2d_count_default():
    assert len(generate_arith_2d_prompts()) == 40


def test_generate_arith_2d_count_custom():
    assert len(generate_arith_2d_prompts(n=5)) == 5


def test_generate_arith_1d_count():
    assert len(generate_arith_1d_prompts(n=10)) == 10


def test_generate_arith_mixed_count():
    assert len(generate_arith_mixed_prompts(n=10)) == 10


def test_generate_nonarith_nonempty():
    prompts = generate_nonarith_prompts()
    assert 10 <= len(prompts) <= 40


def test_generate_phase_0a_prompts_size_in_range():
    prompts = generate_phase_0a_prompts()
    assert 50 <= len(prompts) <= 120


def test_arith_prompts_have_plus_and_equals():
    for p in generate_arith_2d_prompts(n=10):
        assert "+" in p.text
        assert p.text.endswith("=")
        assert p.category == "arith_2d"
        assert p.answer is not None


def test_arith_answer_equals_sum():
    for p in generate_arith_2d_prompts(n=20):
        a_str, b_str = p.text[:-1].split("+")
        assert p.answer == str(int(a_str) + int(b_str))


def test_arith_2d_operands_are_two_digit():
    for p in generate_arith_2d_prompts(n=20):
        a_str, b_str = p.text[:-1].split("+")
        assert 10 <= int(a_str) <= 99
        assert 10 <= int(b_str) <= 99


def test_arith_mixed_has_one_single_digit_operand():
    for p in generate_arith_mixed_prompts(n=20):
        a_str, b_str = p.text[:-1].split("+")
        a, b = int(a_str), int(b_str)
        assert (a < 10) != (b < 10), f"expected exactly one single-digit operand in {p.text!r}"


def test_nonarith_prompts_have_answers():
    for p in generate_nonarith_prompts():
        assert p.category == "nonarith"
        assert p.answer is not None and p.answer.strip() != ""


def test_generators_are_deterministic_given_seed():
    a = generate_arith_2d_prompts(n=10, seed=42)
    b = generate_arith_2d_prompts(n=10, seed=42)
    assert a == b


# ---------------------------------------------------------------------------
# CuratedPrompt iterator compatibility
# ---------------------------------------------------------------------------


def test_curated_prompt_iter_yields_text_then_answer():
    p = CuratedPrompt(text="13+26=", category="arith_2d", answer="39")
    assert list(p) == ["13+26=", "39"]


def test_curated_prompt_iter_unpacking():
    p = CuratedPrompt(text="13+26=", category="arith_2d", answer="39")
    text, answer = p
    assert text == "13+26="
    assert answer == "39"


def test_curated_prompt_iter_handles_none_answer():
    p = CuratedPrompt(text="some contrast prompt", category="nonarith", answer=None)
    assert list(p) == ["some contrast prompt", None]


# ---------------------------------------------------------------------------
# Tokenization sanity
# ---------------------------------------------------------------------------


def test_assert_last_token_is_equals_accepts_clean_prompt(gpt2_tokenizer):
    assert_last_token_is_equals(gpt2_tokenizer, "13+26=")


def test_assert_last_token_is_equals_rejects_trailing_space(gpt2_tokenizer):
    with pytest.raises(AssertionError):
        assert_last_token_is_equals(gpt2_tokenizer, "13+26= ")


def test_assert_last_token_is_equals_rejects_missing_equals(gpt2_tokenizer):
    with pytest.raises(AssertionError):
        assert_last_token_is_equals(gpt2_tokenizer, "13+26")


def test_tokenize_sanity_check_passes_for_all_arith(gpt2_tokenizer):
    prompts = (
        generate_arith_2d_prompts(n=20)
        + generate_arith_1d_prompts(n=10)
        + generate_arith_mixed_prompts(n=10)
    )
    assert tokenize_sanity_check(gpt2_tokenizer, prompts) == []


def test_tokenize_sanity_check_ignores_nonarith(gpt2_tokenizer):
    prompts = generate_nonarith_prompts()
    assert tokenize_sanity_check(gpt2_tokenizer, prompts) == []


def test_target_position_is_last_token_index(gpt2_tokenizer):
    text = "13+26="
    ids = gpt2_tokenizer.encode(text, add_special_tokens=False)
    assert target_position(gpt2_tokenizer, text) == len(ids) - 1


# ---------------------------------------------------------------------------
# Correctness predicate
# ---------------------------------------------------------------------------


def test_is_correct_continuation_exact_match():
    assert _is_correct_continuation("3", "3")


def test_is_correct_continuation_first_digit_of_multi_digit_answer():
    assert _is_correct_continuation("3", "39")


def test_is_correct_continuation_split_token_prefix():
    assert _is_correct_continuation(" P", " Paris")


def test_is_correct_continuation_full_answer():
    assert _is_correct_continuation(" Paris", " Paris")


def test_is_correct_continuation_leading_space_stripped():
    assert _is_correct_continuation(" 3", "39")


def test_is_correct_continuation_mismatch():
    assert not _is_correct_continuation("4", "39")


def test_is_correct_continuation_empty_rejected():
    assert not _is_correct_continuation("", "39")
    assert not _is_correct_continuation("   ", "39")


# ---------------------------------------------------------------------------
# filter_correct on a stub model
# ---------------------------------------------------------------------------


class _StubTokenizer:
    """Deterministic one-token-per-text stub tokenizer."""

    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab
        self.inv_vocab = {v: k for k, v in vocab.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.vocab.get(text, 0)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.inv_vocab.get(int(i), "?") for i in ids)


class _StubModel:
    """Stub model: ``model(tokens)[0, -1].argmax()`` decodes to ``predictions[text]``.

    ``to_tokens`` encodes the text as a single index into the ordered list of
    known prompts, which ``__call__`` then uses to look up the expected pred.
    """

    def __init__(self, predictions: dict[str, str]):
        self.predictions = dict(predictions)
        self._prompt_order = list(predictions.keys())
        vocab = {"<pad>": 0}
        for text, pred in predictions.items():
            vocab.setdefault(pred, len(vocab))
        self._vocab = vocab
        self.tokenizer = _StubTokenizer(vocab)

    def to_tokens(self, text: str, prepend_bos: bool = False) -> torch.Tensor:
        idx = self._prompt_order.index(text)
        return torch.tensor([[idx]], dtype=torch.long)

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        idx = int(tokens[0, -1].item())
        text = self._prompt_order[idx]
        pred_str = self.predictions[text]
        pred_id = self._vocab[pred_str]
        logits = torch.full((1, 1, len(self._vocab)), -1e9)
        logits[0, 0, pred_id] = 10.0
        return logits


def test_filter_correct_keeps_correct_and_drops_wrong():
    prompts = [
        CuratedPrompt("13+26=", "arith_2d", "39"),
        CuratedPrompt("1+2=",   "arith_1d", "3"),
        CuratedPrompt("10+1=",  "arith_mixed", "11"),
    ]
    model = _StubModel(
        {
            "13+26=": "3",
            "1+2=":   "3",
            "10+1=":  "4",  # wrong: expected "1" (first digit of "11")
        }
    )
    kept, dropped = filter_correct(model, prompts)
    kept_text = {p.text for p in kept}
    dropped_text = {p.text for p in dropped}
    assert "13+26=" in kept_text
    assert "1+2=" in kept_text
    assert "10+1=" in dropped_text
    assert len(kept) + len(dropped) == len(prompts)


def test_filter_correct_keeps_none_answer_prompts():
    prompts = [
        CuratedPrompt("free-form contrast", "nonarith", None),
        CuratedPrompt("13+26=", "arith_2d", "39"),
    ]
    model = _StubModel({"13+26=": "3", "free-form contrast": "x"})
    kept, dropped = filter_correct(model, prompts)
    kept_text = {p.text for p in kept}
    assert "free-form contrast" in kept_text
    assert "13+26=" in kept_text
    assert dropped == []


def test_filter_correct_accepts_prefix_match():
    prompts = [CuratedPrompt("The capital of France is", "nonarith", " Paris")]
    model = _StubModel({"The capital of France is": " P"})
    kept, _dropped = filter_correct(model, prompts)
    assert kept == prompts


# ---------------------------------------------------------------------------
# Save / load round-trip
# ---------------------------------------------------------------------------


def test_save_load_roundtrip(tmp_path):
    original = generate_phase_0a_prompts()
    out = tmp_path / "sub" / "inputs.json"
    save_curated_set(original, out)
    assert out.is_file()
    restored = load_curated_set(out)
    assert restored == original


def test_save_creates_parent_directory(tmp_path):
    out = tmp_path / "a" / "b" / "c" / "inputs.json"
    save_curated_set([CuratedPrompt("x", "nonarith", None)], out)
    assert out.is_file()

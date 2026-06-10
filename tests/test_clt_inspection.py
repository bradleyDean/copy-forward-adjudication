"""Unit tests for :mod:`reamp.clt_inspection`.

Exercises the sparse-tensor scan and context formatting in
:func:`reamp.clt_inspection.top_activating_examples` on small hand-
crafted ``PromptFeatureActivations`` — no model load required.
"""

from __future__ import annotations

import pytest
import torch

from reamp.clt import PromptFeatureActivations
from reamp.clt_inspection import (
    ActivatingExample,
    format_example_row,
    top_activating_examples,
)


def _make_sparse(
    n_layers: int,
    seq_len: int,
    n_features: int,
    entries: list[tuple[int, int, int, float]],
) -> torch.Tensor:
    """Build a sparse COO tensor (n_layers, seq_len, n_features)."""
    if not entries:
        indices = torch.zeros((3, 0), dtype=torch.long)
        values = torch.zeros(0, dtype=torch.float32)
    else:
        idx = torch.tensor([[e[0], e[1], e[2]] for e in entries], dtype=torch.long).T
        indices = idx
        values = torch.tensor([e[3] for e in entries], dtype=torch.float32)
    return torch.sparse_coo_tensor(
        indices, values, size=(n_layers, seq_len, n_features)
    ).coalesce()


def _pfa(prompt: str, seq_len: int, n_layers: int, n_features: int,
         entries: list[tuple[int, int, int, float]]) -> PromptFeatureActivations:
    return PromptFeatureActivations(
        prompt=prompt,
        target_pos=seq_len - 1,
        activations=_make_sparse(n_layers, seq_len, n_features, entries),
    )


# ---------------------------------------------------------------------------
# Ranking correctness
# ---------------------------------------------------------------------------


class TestTopActivatingExamplesRanking:
    def test_single_prompt_single_hit(self) -> None:
        pfa = _pfa("abc=", seq_len=4, n_layers=2, n_features=5,
                   entries=[(1, 3, 4, 2.5)])
        out = top_activating_examples([pfa], source_layer=1, feature_idx=4)
        assert len(out) == 1
        assert out[0].prompt_idx == 0
        assert out[0].prompt == "abc="
        assert out[0].position == 3
        assert out[0].activation == pytest.approx(2.5)

    def test_top_k_orders_by_activation_desc(self) -> None:
        pfas = [
            _pfa("p0", 5, 2, 4, [(0, 1, 3, 0.7), (0, 4, 3, 0.2)]),
            _pfa("p1", 5, 2, 4, [(0, 3, 3, 1.5)]),
            _pfa("p2", 5, 2, 4, [(0, 2, 3, 0.9)]),
        ]
        out = top_activating_examples(pfas, source_layer=0, feature_idx=3, k=3)
        assert [r.activation for r in out] == pytest.approx([1.5, 0.9, 0.7])
        assert [r.prompt_idx for r in out] == [1, 2, 0]
        assert [r.position for r in out] == [3, 2, 1]

    def test_respects_source_layer_and_feature_idx(self) -> None:
        pfa = _pfa("p", 4, 3, 5, [
            (0, 1, 2, 10.0),  # different layer
            (2, 1, 2, 20.0),  # different layer
            (1, 1, 3, 30.0),  # different feature
            (1, 1, 2, 5.0),   # the one we want
        ])
        out = top_activating_examples([pfa], source_layer=1, feature_idx=2)
        assert len(out) == 1
        assert out[0].activation == pytest.approx(5.0)

    def test_k_truncates(self) -> None:
        pfas = [
            _pfa(f"p{i}", 4, 1, 4, [(0, 1 + (i % 3), 2, float(i + 1))])
            for i in range(5)
        ]
        out = top_activating_examples(pfas, source_layer=0, feature_idx=2, k=3)
        assert len(out) == 3
        assert [r.activation for r in out] == pytest.approx([5.0, 4.0, 3.0])

    def test_returns_empty_if_feature_never_fires(self) -> None:
        pfas = [_pfa("p", 3, 2, 4, [(0, 1, 0, 1.0)])]
        out = top_activating_examples(pfas, source_layer=0, feature_idx=2)
        assert out == []

    def test_min_activation_filter(self) -> None:
        pfas = [_pfa("p", 4, 1, 4, [(0, 1, 0, 0.1), (0, 2, 0, 2.0)])]
        out = top_activating_examples(
            pfas, source_layer=0, feature_idx=0, min_activation=0.5,
        )
        assert len(out) == 1
        assert out[0].activation == pytest.approx(2.0)

    def test_ignores_zero_valued_sparse_entries(self) -> None:
        """The CLT zero-masks position 0; those entries should not appear.

        The sparse tensor stores them with value 0 and they're filtered
        by the ``val <= min_activation`` check (``min_activation`` default
        is 0).
        """
        pfa = _pfa("p", 4, 1, 4, [(0, 0, 0, 0.0), (0, 2, 0, 1.0)])
        out = top_activating_examples([pfa], source_layer=0, feature_idx=0)
        assert len(out) == 1
        assert out[0].position == 2

    def test_empty_per_prompt(self) -> None:
        assert top_activating_examples([], source_layer=0, feature_idx=0) == []


# ---------------------------------------------------------------------------
# Tokenization + context
# ---------------------------------------------------------------------------


class TestTopActivatingExamplesContext:
    def test_context_fields_populated_with_tokenize_fn(self) -> None:
        pfa = _pfa("prompt-text", 6, 1, 4, [(0, 2, 0, 1.0)])

        def fake_tokens(_: str) -> list[str]:
            return ["t0", "t1", "t2", "t3", "t4", "t5"]

        out = top_activating_examples(
            [pfa], source_layer=0, feature_idx=0,
            tokenize_fn=fake_tokens, context=2,
        )
        assert len(out) == 1
        rec = out[0]
        assert rec.tokens == ["t0", "t1", "t2", "t3", "t4", "t5"]
        assert rec.target_token == "t2"
        assert rec.left_ctx == "t0t1"
        assert rec.right_ctx == "t3t4"

    def test_context_truncates_at_edges(self) -> None:
        pfa = _pfa("p", 4, 1, 4, [(0, 0, 0, 1.0)])
        out = top_activating_examples(
            [pfa], source_layer=0, feature_idx=0,
            tokenize_fn=lambda _: ["a", "b", "c", "d"], context=5,
        )
        assert out[0].left_ctx == ""
        assert out[0].target_token == "a"
        assert out[0].right_ctx == "bcd"

    def test_tokenize_fn_cached_per_prompt(self) -> None:
        """A prompt that shows up twice in the top-k is tokenized only once."""
        pfa = _pfa("p", 6, 1, 4, [(0, 1, 0, 2.0), (0, 4, 0, 1.0)])
        calls: list[str] = []

        def counting(text: str) -> list[str]:
            calls.append(text)
            return [f"t{i}" for i in range(6)]

        out = top_activating_examples(
            [pfa], source_layer=0, feature_idx=0, k=2,
            tokenize_fn=counting, context=1,
        )
        assert len(out) == 2
        assert calls == ["p"], "expected a single tokenization call per unique prompt"

    def test_without_tokenize_fn_no_context(self) -> None:
        pfa = _pfa("p", 4, 1, 4, [(0, 2, 0, 1.0)])
        out = top_activating_examples([pfa], source_layer=0, feature_idx=0)
        assert out[0].tokens is None
        assert out[0].target_token is None
        assert out[0].left_ctx is None
        assert out[0].right_ctx is None

    def test_to_dict_is_json_safe(self) -> None:
        """``ActivatingExample.to_dict()`` must not carry tensors."""
        import json

        pfa = _pfa("prompt", 4, 1, 4, [(0, 1, 0, 1.5)])
        out = top_activating_examples(
            [pfa], source_layer=0, feature_idx=0,
            tokenize_fn=lambda _: ["a", "b", "c", "d"], context=1,
        )
        payload = out[0].to_dict()
        json.dumps(payload)  # must not raise
        assert payload["position"] == 1
        assert payload["target_token"] == "b"


# ---------------------------------------------------------------------------
# Formatting helper
# ---------------------------------------------------------------------------


class TestFormatExampleRow:
    def test_with_tokens_shows_context_brackets(self) -> None:
        rec = ActivatingExample(
            prompt_idx=0, prompt="13+26=", position=4,
            activation=3.14, tokens=["1", "3", "+", "2", "6", "="],
            left_ctx="13+2", target_token="6", right_ctx="=",
        )
        line = format_example_row(rec)
        assert "3.140" in line
        assert "pos= 4" in line
        assert "\u27e66\u27e7" in line  # ⟦6⟧
        assert repr("13+26=") in line

    def test_without_tokens_shows_sentinel(self) -> None:
        rec = ActivatingExample(
            prompt_idx=0, prompt="p", position=1, activation=1.0,
        )
        line = format_example_row(rec)
        assert "<no-tokenizer>" in line
        assert "pos= 1" in line

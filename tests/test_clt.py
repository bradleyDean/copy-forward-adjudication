"""Unit tests for ``reamp.clt``.

Tests the pure helpers that do not require loading the ~17 GB CLT:

* :func:`reamp.clt.clt_scoring_positions` — boolean position mask.
* :func:`reamp.clt.target_position_feature_matrix` — sparse → dense
  densification on the target-position slice.

The loader (``load_replacement_model``) and forward-pass helpers
(``encode_prompt``, ``decoder_norms``) require the real
``ReplacementModel`` and are exercised end-to-end by
``scripts/encode_clt_activations.py`` and the Step 3 familiarization
notebook; they are out of scope for ``pytest``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from reamp.clt import (
    PromptFeatureActivations,
    clt_scoring_positions,
    target_position_feature_matrix,
)


# ---------------------------------------------------------------------------
# Minimal model stub (avoids importing circuit_tracer for these pure tests)
# ---------------------------------------------------------------------------


@dataclass
class _StubModel:
    """Attribute-only stub mimicking the part of ReplacementModel we read."""

    zero_positions: object


# ---------------------------------------------------------------------------
# clt_scoring_positions
# ---------------------------------------------------------------------------


class TestCltScoringPositions:
    def test_default_bos_slice_masks_position_zero_only(self) -> None:
        """The live CLT's ``zero_positions = slice(0, 1, None)`` zeros pos 0 only."""
        model = _StubModel(zero_positions=slice(0, 1, None))
        mask = clt_scoring_positions(model, seq_len=6)
        assert mask.dtype == torch.bool
        assert mask.shape == (6,)
        assert mask.tolist() == [False, True, True, True, True, True]

    def test_empty_zero_positions_keeps_all(self) -> None:
        """An empty slice must leave every position active."""
        model = _StubModel(zero_positions=slice(0, 0, None))
        mask = clt_scoring_positions(model, seq_len=4)
        assert mask.tolist() == [True, True, True, True]

    def test_missing_zero_positions_attr_is_safe(self) -> None:
        """Models without ``zero_positions`` (e.g. future CLTs) should keep all positions."""

        class _NoAttr:
            pass

        mask = clt_scoring_positions(_NoAttr(), seq_len=3)
        assert mask.tolist() == [True, True, True]

    def test_multiple_masked_positions(self) -> None:
        """A multi-position slice must zero exactly those positions."""
        model = _StubModel(zero_positions=slice(0, 2, None))
        mask = clt_scoring_positions(model, seq_len=5)
        assert mask.tolist() == [False, False, True, True, True]

    def test_list_zero_positions(self) -> None:
        """Advanced indexing (list of positions) must also work."""
        model = _StubModel(zero_positions=[0, 3])
        mask = clt_scoring_positions(model, seq_len=5)
        assert mask.tolist() == [False, True, True, False, True]


# ---------------------------------------------------------------------------
# target_position_feature_matrix
# ---------------------------------------------------------------------------


def _make_sparse(
    n_layers: int,
    seq_len: int,
    n_features: int,
    entries: list[tuple[int, int, int, float]],
) -> torch.Tensor:
    """Build a sparse COO tensor of shape ``(n_layers, seq_len, n_features)``.

    ``entries`` is a list of ``(layer, pos, feat, value)`` tuples.
    """
    if not entries:
        indices = torch.zeros((3, 0), dtype=torch.long)
        values = torch.zeros(0, dtype=torch.float32)
    else:
        idx = torch.tensor([[e[0], e[1], e[2]] for e in entries], dtype=torch.long).T
        indices = idx
        values = torch.tensor([e[3] for e in entries], dtype=torch.float32)
    return torch.sparse_coo_tensor(
        indices,
        values,
        size=(n_layers, seq_len, n_features),
    ).coalesce()


class TestTargetPositionFeatureMatrix:
    def test_basic_single_prompt(self) -> None:
        """One prompt, two features firing at target layer."""
        n_layers, seq_len, n_features = 3, 4, 8
        entries = [
            (1, seq_len - 1, 2, 0.5),  # layer 1, target pos, feat 2 = 0.5
            (2, seq_len - 1, 7, 1.25),  # layer 2, target pos, feat 7 = 1.25
            (0, 0, 3, 99.0),  # pos 0 (not target) should be ignored
        ]
        pfa = PromptFeatureActivations(
            prompt="p",
            target_pos=seq_len - 1,
            activations=_make_sparse(n_layers, seq_len, n_features, entries),
        )
        matrix = target_position_feature_matrix([pfa])
        assert matrix.shape == (1, n_layers, n_features)
        assert matrix.dtype == torch.float32
        assert matrix[0, 1, 2].item() == pytest.approx(0.5)
        assert matrix[0, 2, 7].item() == pytest.approx(1.25)
        assert matrix[0, 0, 3].item() == 0.0, "non-target-position entries must not leak"
        assert (matrix != 0).sum().item() == 2

    def test_multi_prompt_stacking_preserves_order(self) -> None:
        n_layers, seq_len, n_features = 2, 3, 4
        prompts = [
            PromptFeatureActivations(
                prompt=f"p{i}",
                target_pos=seq_len - 1,
                activations=_make_sparse(
                    n_layers, seq_len, n_features,
                    [(0, seq_len - 1, i % n_features, float(i + 1))],
                ),
            )
            for i in range(4)
        ]
        matrix = target_position_feature_matrix(prompts)
        assert matrix.shape == (4, n_layers, n_features)
        for i, prompt in enumerate(prompts):
            assert matrix[i, 0, i % n_features].item() == pytest.approx(float(i + 1))

    def test_variable_target_positions(self) -> None:
        """Each prompt can have a different target_pos; densification must honor it."""
        n_layers, n_features = 2, 4
        prompts = [
            PromptFeatureActivations(
                prompt="short",
                target_pos=2,
                activations=_make_sparse(n_layers, 3, n_features, [(0, 2, 1, 0.7)]),
            ),
            PromptFeatureActivations(
                prompt="long",
                target_pos=5,
                activations=_make_sparse(n_layers, 6, n_features, [(1, 5, 3, 0.9)]),
            ),
        ]
        matrix = target_position_feature_matrix(prompts)
        assert matrix.shape == (2, n_layers, n_features)
        assert matrix[0, 0, 1].item() == pytest.approx(0.7)
        assert matrix[1, 1, 3].item() == pytest.approx(0.9)

    def test_empty_prompt_list_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            target_position_feature_matrix([])

    def test_inconsistent_n_layers_raises(self) -> None:
        pfa_a = PromptFeatureActivations(
            prompt="a",
            target_pos=1,
            activations=_make_sparse(2, 2, 4, []),
        )
        pfa_b = PromptFeatureActivations(
            prompt="b",
            target_pos=1,
            activations=_make_sparse(3, 2, 4, []),  # mismatched n_layers
        )
        with pytest.raises(ValueError, match="n_layers"):
            target_position_feature_matrix([pfa_a, pfa_b])

    def test_inconsistent_n_features_raises(self) -> None:
        pfa_a = PromptFeatureActivations(
            prompt="a",
            target_pos=1,
            activations=_make_sparse(2, 2, 4, []),
        )
        pfa_b = PromptFeatureActivations(
            prompt="b",
            target_pos=1,
            activations=_make_sparse(2, 2, 8, []),  # mismatched n_features
        )
        with pytest.raises(ValueError, match="n_features"):
            target_position_feature_matrix([pfa_a, pfa_b])

    def test_no_nonzero_at_target_is_zero_slice(self) -> None:
        """If no feature fires at target_pos, the result slice is all zeros (no crash)."""
        pfa = PromptFeatureActivations(
            prompt="empty",
            target_pos=3,
            activations=_make_sparse(2, 4, 5, [(0, 0, 1, 0.5)]),  # only pos 0 fires
        )
        matrix = target_position_feature_matrix([pfa])
        assert matrix.shape == (1, 2, 5)
        assert matrix.abs().sum().item() == 0.0

    def test_custom_dtype(self) -> None:
        pfa = PromptFeatureActivations(
            prompt="a",
            target_pos=1,
            activations=_make_sparse(1, 2, 2, [(0, 1, 0, 1.0)]),
        )
        matrix = target_position_feature_matrix([pfa], dtype=torch.bfloat16)
        assert matrix.dtype == torch.bfloat16
        assert matrix[0, 0, 0].item() == pytest.approx(1.0)

    def test_explicit_n_features_override(self) -> None:
        """Passing ``n_features`` larger than the tensor's should raise (shape mismatch)."""
        pfa = PromptFeatureActivations(
            prompt="a",
            target_pos=1,
            activations=_make_sparse(1, 2, 4, [(0, 1, 2, 0.5)]),
        )
        with pytest.raises(ValueError, match="n_features"):
            target_position_feature_matrix([pfa], n_features=8)

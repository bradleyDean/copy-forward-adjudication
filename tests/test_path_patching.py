"""Unit tests for :mod:`reamp.path_patching`.

CPU-only. Reuses the same toy ``HookedTransformer`` (3 layers, 8-dim,
20-vocab) and the same fake-tokenizer pattern as
:file:`tests/test_patching.py` so the contracts being tested here are
directly comparable to the Phase 1 patching tests next to them.

The tests verify the path-patching infrastructure's *contract* — what
shape and dtype the (n_sources, n_writers) result tensors have, what
guarantees hold across the freeze-attn flag, and a few invariants that
fall out of the two-stage formulation (e.g. patching the source with
its own corrupted value is a no-op; baselines agree with Phase 1's
:class:`reamp.patching.PatchingResult`). The *technique-level* claim
that path patching faithfully isolates the i→j edge depends on
attention reflow on real models and is empirically validated in the
Step 8 notebook on Qwen3.
"""

from __future__ import annotations

import math

import pytest
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from reamp.patching import compute_patching_results
from reamp.path_patching import (
    PathPatchingResult,
    _capture_writer_under_path_freeze,
    compute_path_patching_results,
)
from reamp.prompt_pairs import PromptPair


# ---------------------------------------------------------------------------
# Toy model fixture (same fingerprint as test_patching.py)
# ---------------------------------------------------------------------------


_PROMPT_TO_TOKENS: dict[str, torch.Tensor] = {
    # Trial 2 of seed=0 init: distinct greedy outputs (clean→2, corrupted→4).
    "clean_distinct": torch.tensor([[6, 19, 11, 14, 4]]),
    "corrupted_distinct": torch.tensor([[1, 9, 9, 9, 0]]),
    # Both prompts greedy-decode to the same token (4) on the seed=0 model;
    # used to exercise the clean_tok == corrupted_tok guard.
    "clean_collision": torch.tensor([[1, 2, 3, 4]]),
    "corrupted_collision": torch.tensor([[1, 2, 3, 5]]),
}


def _attach_fake_tokenizer(model: HookedTransformer) -> None:
    table = _PROMPT_TO_TOKENS

    def fake_to_tokens(text: str, prepend_bos: bool = False) -> torch.Tensor:
        if isinstance(text, str) and text in table:
            return table[text]
        raise KeyError(f"toy fixture has no token mapping for prompt {text!r}")

    model.to_tokens = fake_to_tokens  # type: ignore[method-assign]


@pytest.fixture(scope="module")
def toy_model() -> HookedTransformer:
    cfg = HookedTransformerConfig(
        n_layers=3,
        d_model=8,
        n_heads=2,
        d_head=4,
        d_mlp=16,
        d_vocab=20,
        n_ctx=8,
        act_fn="relu",
        normalization_type="LN",
        attn_only=False,
        seed=0,
    )
    model = HookedTransformer(cfg)
    model.eval()
    _attach_fake_tokenizer(model)
    return model


def _distinct_pair() -> PromptPair:
    return PromptPair(
        clean_prompt="clean_distinct",
        corrupted_prompt="corrupted_distinct",
        candidate_id="C0_test",
        category_id="distinct",
        pair_idx=0,
        metadata={},
    )


def _collision_pair() -> PromptPair:
    return PromptPair(
        clean_prompt="clean_collision",
        corrupted_prompt="corrupted_collision",
        candidate_id="C0_test",
        category_id="collision",
        pair_idx=1,
        metadata={},
    )


# ---------------------------------------------------------------------------
# Contract tests
# ---------------------------------------------------------------------------


def test_result_shapes_and_dtypes(toy_model: HookedTransformer) -> None:
    """``D_patched``, ``direct_effect``, ``recovery_fraction`` are
    ``(n_sources, n_writers)`` fp32 tensors; scalars are Python floats;
    layer tuples echo the ints we asked for.
    """
    result = compute_path_patching_results(
        toy_model,
        _distinct_pair(),
        source_layers=[0],
        writer_layers=[1, 2],
    )
    assert isinstance(result, PathPatchingResult)
    assert result.D_patched.shape == (1, 2)
    assert result.direct_effect.shape == (1, 2)
    assert result.recovery_fraction.shape == (1, 2)
    assert result.D_patched.dtype == torch.float32
    assert result.direct_effect.dtype == torch.float32
    assert result.recovery_fraction.dtype == torch.float32

    assert result.source_layers == (0,)
    assert result.writer_layers == (1, 2)
    assert isinstance(result.D_clean, float)
    assert isinstance(result.D_corrupted, float)
    assert isinstance(result.swing, float)
    assert isinstance(result.clean_tok, int)
    assert isinstance(result.corrupted_tok, int)
    assert result.freeze_downstream_attn_used is False


def test_pair_identity_fields_propagate_to_result(
    toy_model: HookedTransformer,
) -> None:
    """The result dataclass echoes the pair's identity fields so
    downstream aggregators can attribute each result back to its
    source pair without bookkeeping. Mirrors the Phase 1 contract.
    """
    pair = _distinct_pair()
    result = compute_path_patching_results(
        toy_model, pair, source_layers=[0], writer_layers=[2]
    )
    assert result.candidate_id == pair.candidate_id
    assert result.category_id == pair.category_id
    assert result.pair_idx == pair.pair_idx
    assert result.clean_prompt == pair.clean_prompt
    assert result.corrupted_prompt == pair.corrupted_prompt


def test_baselines_match_phase_1(toy_model: HookedTransformer) -> None:
    """``D_clean``, ``D_corrupted``, ``swing``, ``clean_tok``, and
    ``corrupted_tok`` are computed the same way in both modules; on
    the same pair and toy model the values must agree exactly.
    """
    pair = _distinct_pair()
    p1 = compute_patching_results(toy_model, pair)
    p2 = compute_path_patching_results(
        toy_model, pair, source_layers=[0], writer_layers=[1, 2]
    )
    assert math.isclose(p1.D_clean, p2.D_clean, rel_tol=0, abs_tol=1e-6)
    assert math.isclose(p1.D_corrupted, p2.D_corrupted, rel_tol=0, abs_tol=1e-6)
    assert math.isclose(p1.swing, p2.swing, rel_tol=0, abs_tol=1e-6)
    assert p1.clean_tok == p2.clean_tok
    assert p1.corrupted_tok == p2.corrupted_tok


def test_token_collision_raises_value_error(toy_model: HookedTransformer) -> None:
    """When the model greedy-decodes to the same token on both prompts
    the metric is undefined; the function must raise ``ValueError``
    rather than silently produce NaN nonsense. Mirrors Phase 1.
    """
    with pytest.raises(ValueError, match="clean_tok == corrupted_tok"):
        compute_path_patching_results(
            toy_model,
            _collision_pair(),
            source_layers=[0],
            writer_layers=[1],
        )


def test_empty_layer_lists_raise(toy_model: HookedTransformer) -> None:
    """``source_layers`` and ``writer_layers`` must be non-empty;
    silently allowing a zero-axis result tensor would mask a caller
    bug.
    """
    pair = _distinct_pair()
    with pytest.raises(ValueError, match="must be non-empty"):
        compute_path_patching_results(
            toy_model, pair, source_layers=[], writer_layers=[1]
        )
    with pytest.raises(ValueError, match="must be non-empty"):
        compute_path_patching_results(
            toy_model, pair, source_layers=[0], writer_layers=[]
        )


def test_out_of_range_layers_raise(toy_model: HookedTransformer) -> None:
    """A layer index outside ``[0, n_layers)`` must raise
    ``ValueError`` with a diagnostic naming the offending index.
    """
    pair = _distinct_pair()
    n_layers = toy_model.cfg.n_layers
    with pytest.raises(ValueError, match="out of range"):
        compute_path_patching_results(
            toy_model, pair, source_layers=[0], writer_layers=[n_layers]
        )
    with pytest.raises(ValueError, match="out of range"):
        compute_path_patching_results(
            toy_model, pair, source_layers=[-1], writer_layers=[1]
        )


def test_source_at_or_after_writer_yields_nan(
    toy_model: HookedTransformer,
) -> None:
    """Cells with ``i >= j`` must be NaN in all three result tensors.
    Path patching only measures forward edges; the diagonal and
    upper-triangle have no defined meaning.
    """
    pair = _distinct_pair()
    result = compute_path_patching_results(
        toy_model, pair, source_layers=[0, 1, 2], writer_layers=[0, 1, 2]
    )
    assert torch.isnan(result.D_patched[0, 0]).item()
    assert torch.isnan(result.D_patched[1, 1]).item()
    assert torch.isnan(result.D_patched[2, 2]).item()
    assert torch.isnan(result.D_patched[1, 0]).item()
    assert torch.isnan(result.D_patched[2, 0]).item()
    assert torch.isnan(result.D_patched[2, 1]).item()
    assert torch.isnan(result.recovery_fraction[2, 1]).item()
    assert torch.isnan(result.direct_effect[2, 1]).item()
    assert not torch.isnan(result.D_patched[0, 1]).item()
    assert not torch.isnan(result.D_patched[0, 2]).item()
    assert not torch.isnan(result.D_patched[1, 2]).item()


def test_recovery_formula_consistent_with_direct_effect_and_swing(
    toy_model: HookedTransformer,
) -> None:
    """``recovery_fraction == direct_effect / swing`` exactly on the
    forward (``i < j``) cells; ``direct_effect == D_patched -
    D_corrupted`` everywhere it is finite. NaN cells stay NaN.
    """
    result = compute_path_patching_results(
        toy_model, _distinct_pair(), source_layers=[0, 1], writer_layers=[1, 2]
    )
    finite = ~torch.isnan(result.D_patched)
    expected_de = result.D_patched - result.D_corrupted
    assert torch.allclose(
        result.direct_effect[finite], expected_de[finite], atol=1e-6
    )
    expected_rf = result.direct_effect / result.swing
    assert torch.allclose(
        result.recovery_fraction[finite], expected_rf[finite], atol=1e-6
    )
    assert torch.isnan(result.D_patched[1, 0]).item()
    assert torch.isnan(result.recovery_fraction[1, 0]).item()
    assert torch.isnan(result.direct_effect[1, 0]).item()


def test_capture_writer_returns_corrupted_value_when_source_patch_is_corrupted(
    toy_model: HookedTransformer,
) -> None:
    """Whitebox test of the Stage 1 helper: substituting MLP_i with
    its *corrupted* cached value (an explicit no-op since the
    corrupted forward already has that value there) must yield
    exactly the corrupted MLP_j cached value at the target.

    This pins down that the path-freeze + capture machinery is
    position-correct and free-running (no off-by-one).
    """
    from reamp.patching import _cache_mlp_at_target

    pair = _distinct_pair()
    corrupted_mlp, corrupted_attn, _ = _cache_mlp_at_target(
        toy_model, pair.corrupted_prompt
    )

    captured = _capture_writer_under_path_freeze(
        toy_model,
        pair.corrupted_prompt,
        source_layer=0,
        writer_layer=2,
        clean_mlp_at_source=corrupted_mlp[0],
        corrupted_mlp=corrupted_mlp,
        corrupted_attn=corrupted_attn,
        target_position=-1,
        freeze_downstream_attn=False,
    )
    assert torch.allclose(captured, corrupted_mlp[2], atol=1e-5)


def test_no_op_source_patch_yields_zero_recovery(
    toy_model: HookedTransformer,
) -> None:
    """End-to-end no-op invariant: when we "patch" MLP_i with the
    corrupted value (so Stage 1 is functionally a corrupted forward)
    and the path freeze does no work, Stage 2 substitutes a value
    equal to corrupted_mlp[j] back into a corrupted forward. The
    result must be ``D_corrupted`` (within fp32 tolerance), so
    recovery_fraction must be ~0.

    Direct test that Stage 2 is correctly a single-MLP-substitution
    receiver forward and that the algebra ``recovery = (D_patched −
    D_corrupted) / swing`` holds for the no-op case.
    """
    from reamp.patching import _cache_mlp_at_target

    pair = _distinct_pair()
    corrupted_mlp, corrupted_attn, _ = _cache_mlp_at_target(
        toy_model, pair.corrupted_prompt
    )

    monkeypatched_clean = corrupted_mlp.clone()

    import reamp.path_patching as pp_mod

    real_cache = pp_mod._cache_mlp_at_target

    def fake_cache(model, prompt):
        if prompt == pair.clean_prompt:
            _, _, clean_logits = real_cache(model, prompt)
            return monkeypatched_clean, corrupted_attn, clean_logits
        return real_cache(model, prompt)

    pp_mod._cache_mlp_at_target = fake_cache
    try:
        result = pp_mod.compute_path_patching_results(
            toy_model, pair, source_layers=[0], writer_layers=[2]
        )
    finally:
        pp_mod._cache_mlp_at_target = real_cache

    assert math.isclose(
        result.D_patched[0, 0].item(), result.D_corrupted, abs_tol=1e-3
    )
    assert abs(result.recovery_fraction[0, 0].item()) < 1e-3


def test_freeze_downstream_attn_changes_results(
    toy_model: HookedTransformer,
) -> None:
    """Toggling the freeze-downstream-attn flag changes the Stage 1
    forward (intermediate attention is now frozen at corrupted), so
    the captured MLP_j value differs and propagates through Stage 2.
    Same swing (the baselines do not depend on the flag).

    Requires at least one intermediate layer in (i, j) for the flag to
    matter, hence ``i=0, j=2`` on the 3-layer toy model.
    """
    pair = _distinct_pair()
    no_freeze = compute_path_patching_results(
        toy_model,
        pair,
        source_layers=[0],
        writer_layers=[2],
        freeze_downstream_attn=False,
    )
    with_freeze = compute_path_patching_results(
        toy_model,
        pair,
        source_layers=[0],
        writer_layers=[2],
        freeze_downstream_attn=True,
    )

    assert no_freeze.freeze_downstream_attn_used is False
    assert with_freeze.freeze_downstream_attn_used is True

    assert math.isclose(no_freeze.D_clean, with_freeze.D_clean, abs_tol=1e-6)
    assert math.isclose(
        no_freeze.D_corrupted, with_freeze.D_corrupted, abs_tol=1e-6
    )

    assert not torch.allclose(
        no_freeze.D_patched, with_freeze.D_patched, atol=1e-4
    ), (
        "freeze-downstream-attn should change D_patched on a model with non-"
        "trivial attention and a non-empty intermediate layer window"
    )


def test_path_patching_does_something(toy_model: HookedTransformer) -> None:
    """Sanity check: at least one (i, j) cell's ``D_patched`` differs
    from ``D_corrupted`` by more than a tight tolerance. If this
    fails, the Stage 1 capture or Stage 2 substitution may not be
    actually mutating activations at the target position.
    """
    result = compute_path_patching_results(
        toy_model,
        _distinct_pair(),
        source_layers=[0, 1],
        writer_layers=[1, 2],
    )
    finite = ~torch.isnan(result.D_patched)
    diffs = (result.D_patched[finite] - result.D_corrupted).abs()
    assert diffs.max().item() > 1e-3, (
        "no (i, j) cell produced any change in D_patched — hooks may not be "
        f"wired up; D_patched={result.D_patched.tolist()}, "
        f"D_corrupted={result.D_corrupted}"
    )

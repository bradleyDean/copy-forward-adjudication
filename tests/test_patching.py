"""Unit tests for :mod:`reamp.patching`.

CPU-only. Builds a tiny ``HookedTransformer`` from a
``HookedTransformerConfig`` (no Qwen3 load) and monkey-patches
``model.to_tokens`` so the patching code can map our string prompts to
fixed integer-token tensors. The toy model is intentionally small
(n_layers=3, d_model=8) so every test runs in well under a second.

These tests verify the patching infrastructure's *contract* — what
gets cached, what gets substituted at the target position, what shape
and dtype the result tensors have, and what guarantees hold across
the freeze-attn flag — rather than the technique-level claim that
patching faithfully reconstructs the clean run (which depends on
attention reflow on real models and is checked in Step 3's notebook
on Qwen3).
"""

from __future__ import annotations

import math

import pytest
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from reamp.patching import PatchingResult, _run_patched_forward, compute_patching_results
from reamp.prompt_pairs import PromptPair


# ---------------------------------------------------------------------------
# Toy model fixture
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
    """Override ``model.to_tokens`` with a fixed string→token-tensor lookup.

    Production :func:`reamp.patching._to_tokens` calls
    ``model.to_tokens(prompt, prepend_bos=False)``; the toy
    ``HookedTransformer`` we build from a raw config has no HF
    tokenizer, so we install a one-line replacement that the
    patching code can call without modification.
    """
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
    ``(n_layers,)`` fp32 tensors; scalars are Python floats.
    """
    result = compute_patching_results(toy_model, _distinct_pair())
    n_layers = toy_model.cfg.n_layers

    assert isinstance(result, PatchingResult)
    assert result.D_patched.shape == (n_layers,)
    assert result.direct_effect.shape == (n_layers,)
    assert result.recovery_fraction.shape == (n_layers,)
    assert result.D_patched.dtype == torch.float32
    assert result.direct_effect.dtype == torch.float32
    assert result.recovery_fraction.dtype == torch.float32

    assert isinstance(result.D_clean, float)
    assert isinstance(result.D_corrupted, float)
    assert isinstance(result.swing, float)
    assert isinstance(result.patch_all_recovery, float)
    assert isinstance(result.clean_tok, int)
    assert isinstance(result.corrupted_tok, int)
    assert result.freeze_downstream_attn_used is False


def test_clean_tok_and_corrupted_tok_match_greedy_decode(
    toy_model: HookedTransformer,
) -> None:
    """``clean_tok`` and ``corrupted_tok`` must equal the model's argmax
    at the target position on each prompt, computed independently.
    """
    pair = _distinct_pair()
    result = compute_patching_results(toy_model, pair)

    with torch.no_grad():
        clean_argmax = int(
            toy_model(_PROMPT_TO_TOKENS[pair.clean_prompt])[0, -1].argmax().item()
        )
        corrupted_argmax = int(
            toy_model(_PROMPT_TO_TOKENS[pair.corrupted_prompt])[0, -1].argmax().item()
        )
    assert result.clean_tok == clean_argmax
    assert result.corrupted_tok == corrupted_argmax
    assert result.clean_tok != result.corrupted_tok


def test_baseline_logit_diffs_match_independent_recompute(
    toy_model: HookedTransformer,
) -> None:
    """``D_clean`` and ``D_corrupted`` recomputed by hand from raw
    forwards must agree with the values stored in
    :class:`PatchingResult`.
    """
    pair = _distinct_pair()
    result = compute_patching_results(toy_model, pair)

    with torch.no_grad():
        clean_logits = toy_model(_PROMPT_TO_TOKENS[pair.clean_prompt])[0, -1].to(
            torch.float32
        )
        corrupted_logits = toy_model(
            _PROMPT_TO_TOKENS[pair.corrupted_prompt]
        )[0, -1].to(torch.float32)

    expected_D_clean = float(
        clean_logits[result.clean_tok].item()
        - clean_logits[result.corrupted_tok].item()
    )
    expected_D_corrupted = float(
        corrupted_logits[result.clean_tok].item()
        - corrupted_logits[result.corrupted_tok].item()
    )
    assert math.isclose(result.D_clean, expected_D_clean, rel_tol=0, abs_tol=1e-5)
    assert math.isclose(
        result.D_corrupted, expected_D_corrupted, rel_tol=0, abs_tol=1e-5
    )
    assert math.isclose(
        result.swing, result.D_clean - result.D_corrupted, rel_tol=0, abs_tol=1e-6
    )


def test_token_collision_raises_value_error(toy_model: HookedTransformer) -> None:
    """When the model greedy-decodes to the same token on both prompts
    the metric is undefined; the function must raise ValueError rather
    than silently produce NaN nonsense.
    """
    with pytest.raises(ValueError, match="clean_tok == corrupted_tok"):
        compute_patching_results(toy_model, _collision_pair())


def test_recovery_fraction_consistent_with_direct_effect_and_swing(
    toy_model: HookedTransformer,
) -> None:
    """``recovery_fraction == direct_effect / swing`` exactly (when
    ``swing != 0``); ``direct_effect == D_patched - D_corrupted``.
    """
    result = compute_patching_results(toy_model, _distinct_pair())
    expected_de = result.D_patched - result.D_corrupted
    assert torch.allclose(result.direct_effect, expected_de, atol=1e-6)

    expected_rf = result.direct_effect / result.swing
    assert torch.allclose(result.recovery_fraction, expected_rf, atol=1e-6)


def test_freeze_downstream_attn_changes_results(
    toy_model: HookedTransformer,
) -> None:
    """Toggling the freeze-downstream-attn flag must produce numerically
    distinct ``D_patched`` tensors on a model with non-trivial
    attention. Same swing (the baselines don't depend on the flag).
    """
    pair = _distinct_pair()
    no_freeze = compute_patching_results(toy_model, pair, freeze_downstream_attn=False)
    with_freeze = compute_patching_results(
        toy_model, pair, freeze_downstream_attn=True
    )

    assert no_freeze.freeze_downstream_attn_used is False
    assert with_freeze.freeze_downstream_attn_used is True

    assert math.isclose(no_freeze.D_clean, with_freeze.D_clean, abs_tol=1e-6)
    assert math.isclose(no_freeze.D_corrupted, with_freeze.D_corrupted, abs_tol=1e-6)

    assert not torch.allclose(
        no_freeze.D_patched, with_freeze.D_patched, atol=1e-4
    ), "freeze-downstream-attn should change D_patched on a model with non-trivial attention"


def test_patch_all_recovery_is_finite_and_distinct_from_corrupted(
    toy_model: HookedTransformer,
) -> None:
    """``patch_all_recovery`` is finite and differs from ``D_corrupted``
    (the patch-all run is a non-trivial intervention).
    """
    result = compute_patching_results(toy_model, _distinct_pair())
    assert math.isfinite(result.patch_all_recovery)
    assert not math.isclose(
        result.patch_all_recovery, result.D_corrupted, abs_tol=1e-6
    )


def test_patching_corrupted_values_into_corrupted_run_is_a_noop(
    toy_model: HookedTransformer,
) -> None:
    """If we replace each layer's MLP output at the target position
    with the *corrupted* cached value (i.e. the same value the
    corrupted forward already produces there), the resulting logit
    difference must equal ``D_corrupted`` to fp32 tolerance.

    This pins down that the hook substitution mechanism is
    position-correct: substituting at the target position with the
    pre-existing value really is an identity operation.
    """
    pair = _distinct_pair()
    n_layers = toy_model.cfg.n_layers

    from reamp.patching import _cache_mlp_at_target, _logit_diff

    corrupted_mlp, _attn, corrupted_logits = _cache_mlp_at_target(
        toy_model, pair.corrupted_prompt
    )
    clean_tok = int(
        _cache_mlp_at_target(toy_model, pair.clean_prompt)[2].argmax().item()
    )
    corrupted_tok = int(corrupted_logits.argmax().item())
    D_corrupted = _logit_diff(corrupted_logits, clean_tok, corrupted_tok)

    patched = _run_patched_forward(
        toy_model,
        pair.corrupted_prompt,
        patch_layers={ell: corrupted_mlp[ell] for ell in range(n_layers)},
        freeze_mlp_layers={},
        freeze_attn_layers=None,
    )
    D_patched = _logit_diff(patched, clean_tok, corrupted_tok)
    assert math.isclose(D_patched, D_corrupted, rel_tol=0, abs_tol=1e-3)


def test_run_patched_forward_rejects_overlapping_layers(
    toy_model: HookedTransformer,
) -> None:
    """A single layer cannot be both patched (clean) and frozen
    (corrupted) — the two roles are conceptually exclusive. The
    helper must raise ValueError rather than silently let one hook
    overwrite the other.
    """
    n_layers = toy_model.cfg.n_layers
    d_model = toy_model.cfg.d_model
    dummy = torch.zeros(d_model)
    with pytest.raises(ValueError, match="appear in both"):
        _run_patched_forward(
            toy_model,
            "clean_distinct",
            patch_layers={1: dummy},
            freeze_mlp_layers={1: dummy, 2: dummy},
            freeze_attn_layers=None,
        )


def test_per_layer_patching_changes_results_at_some_layer(
    toy_model: HookedTransformer,
) -> None:
    """Sanity check that patching is *doing something*: at least one
    layer's ``D_patched`` value differs from ``D_corrupted`` by more
    than a tight tolerance. If this fails, the hooks are likely not
    actually mutating the activation.
    """
    result = compute_patching_results(toy_model, _distinct_pair())
    diffs = (result.D_patched - result.D_corrupted).abs()
    assert diffs.max().item() > 1e-3, (
        "no per-layer patch produced any change in D — hooks may not be wired up; "
        f"D_patched={result.D_patched.tolist()}, D_corrupted={result.D_corrupted}"
    )


def test_pair_identity_fields_propagate_to_result(
    toy_model: HookedTransformer,
) -> None:
    """The result dataclass echoes the pair's identity fields so
    downstream aggregators (Step 3 notebook) can attribute each
    result back to its source pair without bookkeeping.
    """
    pair = _distinct_pair()
    result = compute_patching_results(toy_model, pair)
    assert result.candidate_id == pair.candidate_id
    assert result.category_id == pair.category_id
    assert result.pair_idx == pair.pair_idx
    assert result.clean_prompt == pair.clean_prompt
    assert result.corrupted_prompt == pair.corrupted_prompt

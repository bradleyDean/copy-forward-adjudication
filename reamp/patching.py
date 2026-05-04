"""Phase 1 direct-effect activation patching (denoising direction).

Per-layer MLP patching on a single ``(clean, corrupted)``
:class:`~reamp.prompt_pairs.PromptPair`: for each MLP layer,
:func:`compute_patching_results` patches that layer's MLP output at
the target token position from the clean run into a corrupted forward
pass (with downstream MLPs pinned at corrupted) and returns the
per-layer recovery fraction.

Denoising procedure, downstream-MLP freeze scope, target-position choice, 
and recovery-fraction metric are documented in the writeup, Sections 4.2  and 5.3.
``freeze_downstream_attn=True`` is the strict path approach (future work).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
from transformer_lens import HookedTransformer

from reamp.prompt_pairs import PromptPair

__all__ = [
    "PatchingResult",
    "compute_patching_results",
]



# Result dataclass



@dataclass(frozen=True)
class PatchingResult:
    """Per-layer direct-effect activation-patching result for one pair. """

    candidate_id: str
    pair_idx: int
    category_id: str
    clean_prompt: str
    corrupted_prompt: str
    clean_tok: int
    corrupted_tok: int

    D_clean: float # logit(clean_tok | clean) - logit(corrupted_tok | clean)
    D_corrupted: float # logit(clean_tok | corrupted) - logit(corrupted_tok | corrupted)

    D_patched: torch.Tensor # logit(clean_tok | patched) - logit(corrupted_tok | patched)
    direct_effect: torch.Tensor # D_patched - D_corrupted
    recovery_fraction: torch.Tensor # direct_effect / (D_clean - D_corrupted)

    swing: float # D_clean - D_corrupted
    patch_all_recovery: float # logit(clean_tok | patched) - logit(corrupted_tok | patched)

    freeze_downstream_attn_used: bool 



# Helpers



def _to_tokens(model: HookedTransformer, prompt: str) -> torch.Tensor:
    """Tokenize ``prompt`` matching the project-wide ``prepend_bos=False``
    convention.
    """
    return model.to_tokens(prompt, prepend_bos=False)


def _logits_at_target(logits: torch.Tensor) -> torch.Tensor:
    """Pull the logits at the next-token position from ``(batch, seq, V)``.

    Phase 1 always uses single-prompt batches and ``target_position=-1``;"""
    return logits[0, -1, :]


@torch.no_grad()
def _cache_mlp_at_target(
    model: HookedTransformer, prompt: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single forward; cache MLP + attention outputs at the target position.

    Returns
    -------
    mlp_at_target
        Shape ``(n_layers, d_model)`` fp32. Detached.
    attn_at_target
        Shape ``(n_layers, d_model)`` fp32. Detached. 
    target_logits
        Shape ``(d_vocab,)`` fp32. The model's next-token logits at the
        target position on this prompt.
    """
    tokens = _to_tokens(model, prompt)
    n_layers = model.cfg.n_layers
    mlp_names = [f"blocks.{i}.hook_mlp_out" for i in range(n_layers)]
    attn_names = [f"blocks.{i}.hook_attn_out" for i in range(n_layers)]

    logits, cache = model.run_with_cache(
        tokens,
        names_filter=lambda n: n in mlp_names or n in attn_names,
        remove_batch_dim=False,
    )

    mlp_stack = torch.stack(
        [cache[name][0, -1, :].detach().to(torch.float32) for name in mlp_names],
        dim=0,
    )
    attn_stack = torch.stack(
        [cache[name][0, -1, :].detach().to(torch.float32) for name in attn_names],
        dim=0,
    )
    target_logits = _logits_at_target(logits).to(torch.float32)
    return mlp_stack, attn_stack, target_logits


def _make_substitute_hook(
    target_position: int,
    replacement_at_target: torch.Tensor,
) -> Callable[[torch.Tensor, Any], torch.Tensor]:
    """Build a TL forward hook that overwrrites ``[batch, target_position, :]``.

    Returns a ``(tensor, hook) -> tensor`` callable. The hook mutates
    the activation tensor in place at the single target position and
    returns it; positions other than the target are untouched.

    Replacement tensor's dtype is coerced to match activation
    so it works under bf16 / fp16 forward passes too.
    """

    def hook_fn(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        activation[:, target_position, :] = replacement_at_target.to(
            activation.dtype
        ).to(activation.device)
        return activation

    return hook_fn


@torch.no_grad()
def _run_patched_forward(
    model: HookedTransformer,
    prompt: str,
    *,
    patch_layers: dict[int, torch.Tensor],
    freeze_mlp_layers: dict[int, torch.Tensor],
    freeze_attn_layers: Optional[dict[int, torch.Tensor]] = None,
    target_position: int = -1,
) -> torch.Tensor:
    """Run a single forward with hook substitutions; return target logits.

    Parameters
    ----------
    model
        ``HookedTransformer`` to forward through.
    prompt
        Input prompt string.
    patch_layers
        ``{layer_idx: replacement_at_target}`` mapping for layers whose
        ``hook_mlp_out`` should be replaced with the clean cached
        value at the target position.
    freeze_mlp_layers
        Same shape, but for layers whose MLP output should be replaced
        with the corrupted cached value (the freeze that isolates
        direct effect).
    freeze_attn_layers
        Optional same-shape mapping for ``hook_attn_out``. When
        ``None``, attention runs naturally (the default).
    target_position
        Position along the seq axis where we want to do the substitution.
        ``-1`` means "last position".

    Returns
    -------
    target_logits
        Shape ``(d_vocab,)`` fp32. The forward's logits at the target
        position.

    """
    overlap = set(patch_layers) & set(freeze_mlp_layers)
    if overlap:
        raise ValueError(
            f"layer(s) {sorted(overlap)} appear in both patch_layers and "
            "freeze_mlp_layers; a layer is either being patched (clean) "
            "or frozen (corrupted), not both"
        )

    fwd_hooks: list[tuple[str, Callable]] = []
    for layer_idx, val in patch_layers.items():
        fwd_hooks.append(
            (
                f"blocks.{layer_idx}.hook_mlp_out",
                _make_substitute_hook(target_position, val),
            )
        )
    for layer_idx, val in freeze_mlp_layers.items():
        fwd_hooks.append(
            (
                f"blocks.{layer_idx}.hook_mlp_out",
                _make_substitute_hook(target_position, val),
            )
        )
    if freeze_attn_layers is not None:
        for layer_idx, val in freeze_attn_layers.items():
            fwd_hooks.append(
                (
                    f"blocks.{layer_idx}.hook_attn_out",
                    _make_substitute_hook(target_position, val),
                )
            )

    tokens = _to_tokens(model, prompt)
    logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
    return _logits_at_target(logits).to(torch.float32)


def _logit_diff(
    target_logits: torch.Tensor, clean_tok: int, corrupted_tok: int
) -> float:
    """``logit(clean_tok) - logit(corrupted_tok)`` from a (d_vocab,) tensor."""
    return float(target_logits[clean_tok].item() - target_logits[corrupted_tok].item())



# Public entry point



@torch.no_grad()
def compute_patching_results(
    model: HookedTransformer,
    pair: PromptPair,
    *,
    target_position: int = -1,
    freeze_downstream_attn: bool = False,
) -> PatchingResult:
    """Run direct-effect activation patching across all MLP layers.

    See the writeup, Section 5.3 ("Phase 1 direct-effect activation
    patching"), for the methodology and the recovery-fraction
    definition. .

    Parameters
    ----------
    model
        ``HookedTransformer`` to forward through. Phase 1 uses the
        ``ReplacementModel``'s underlying base model; the CLT is not
        touched here.
    pair
        :class:`PromptPair` to score. ``candidate_id``, ``category_id``,
        ``pair_idx``
    target_position
        Seq-axis position to read logits and apply patches at. Default
        ``-1`` (last position, the predicted-next-token slot).
    freeze_downstream_attn
        If ``True``, additionally substitute ``attn_out[l' > l]`` at
        the target position with the corrupted cached value during
        each per-layer patch run. Default ``False`` --> attention reflows
        naturally.

    Returns
    -------
    PatchingResult

    Raises
    ------
    ValueError
        If ``clean_tok == corrupted_tok`` 
    """
    n_layers = model.cfg.n_layers

    # Two cache forwards (clean, corrupted) reused by every per-layer patch below.
    clean_mlp, _clean_attn, clean_logits = _cache_mlp_at_target(
        model, pair.clean_prompt
    )
    corrupted_mlp, corrupted_attn, corrupted_logits = _cache_mlp_at_target(
        model, pair.corrupted_prompt
    )

    clean_tok = int(clean_logits.argmax().item())
    corrupted_tok = int(corrupted_logits.argmax().item())
    # Apply_correctness_filter should have rejected this upstream.
    if clean_tok == corrupted_tok:
        raise ValueError(
            f"compute_patching_results: clean_tok == corrupted_tok "
            f"(both {clean_tok}); apply_correctness_filter should have "
            "rejected this pair upstream"
        )

    D_clean = _logit_diff(clean_logits, clean_tok, corrupted_tok)
    D_corrupted = _logit_diff(corrupted_logits, clean_tok, corrupted_tok)
    swing = D_clean - D_corrupted

    # Per-layer single-MLP patch: clean at ell, freeze downstream MLPs (and
    # optionally downstream attention) at corrupted to isolate the direct effect.
    D_patched_list: list[float] = []
    for ell in range(n_layers):
        patch_layers = {ell: clean_mlp[ell]}
        freeze_mlp = {
            ellp: corrupted_mlp[ellp] for ellp in range(ell + 1, n_layers)
        }
        freeze_attn = None
        if freeze_downstream_attn:
            freeze_attn = {
                ellp: corrupted_attn[ellp] for ellp in range(ell + 1, n_layers)
            }
        patched_logits = _run_patched_forward(
            model,
            pair.corrupted_prompt,
            patch_layers=patch_layers,
            freeze_mlp_layers=freeze_mlp,
            freeze_attn_layers=freeze_attn,
            target_position=target_position,
        )
        D_patched_list.append(_logit_diff(patched_logits, clean_tok, corrupted_tok))

    D_patched = torch.tensor(D_patched_list, dtype=torch.float32)
    direct_effect = D_patched - D_corrupted
    # Zero-swing pairs (D_clean ~= D_corrupted) get NaN recovery so callers
    # can drop them. 
    if abs(swing) < 1e-9:
        recovery_fraction = torch.full_like(direct_effect, float("nan"))
    else:
        recovery_fraction = direct_effect / swing

    # Diagnostic: patching every MLP at target simultaneously should reproduce
    # D_clean to within small epsilon (residual-decomposition sanity check).
    patch_all_layers = {ell: clean_mlp[ell] for ell in range(n_layers)}
    patch_all_logits = _run_patched_forward(
        model,
        pair.corrupted_prompt,
        patch_layers=patch_all_layers,
        freeze_mlp_layers={},
        freeze_attn_layers=None,
        target_position=target_position,
    )
    patch_all_recovery = _logit_diff(patch_all_logits, clean_tok, corrupted_tok)

    return PatchingResult(
        candidate_id=pair.candidate_id,
        pair_idx=pair.pair_idx,
        category_id=pair.category_id,
        clean_prompt=pair.clean_prompt,
        corrupted_prompt=pair.corrupted_prompt,
        clean_tok=clean_tok,
        corrupted_tok=corrupted_tok,
        D_clean=D_clean,
        D_corrupted=D_corrupted,
        D_patched=D_patched,
        direct_effect=direct_effect,
        recovery_fraction=recovery_fraction,
        swing=swing,
        patch_all_recovery=patch_all_recovery,
        freeze_downstream_attn_used=freeze_downstream_attn,
    )

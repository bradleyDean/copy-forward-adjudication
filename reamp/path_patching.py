"""Phase 2 MLP-only path patching (denoising direction).

Two-stage MLP-only edge measurement on a single ``(clean, corrupted)``
:class:`reamp.prompt_pairs.PromptPair`: for each
``(source layer i, writer layer j)`` cell with ``i < j``,
:func:`compute_path_patching_results` returns the per-cell recovery
fraction of the direct ``MLP_i -> MLP_j`` edge.

The two-stage path-patching procedure is documented in the writeup, Sections 4.2 
("Interpretability techniques") and 5.4 ("Phase 2 MLP-only Path Patching").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import torch
from transformer_lens import HookedTransformer

from reamp.patching import (
    _cache_mlp_at_target,
    _logit_diff,
    _make_substitute_hook,
    _run_patched_forward,
    _to_tokens,
)
from reamp.prompt_pairs import PromptPair

__all__ = [
    "PathPatchingResult",
    "compute_path_patching_results",
]



# Result dataclass



@dataclass(frozen=True)
class PathPatchingResult:
    """Per-pair path-patching result over a (source * writer) grid.

    Attributes
    ----------
    candidate_id, pair_idx, category_id
        Echoed from the input :class:`PromptPair` for downstream
        aggregation, mirrors :class:`reamp.patching.PatchingResult`.
    clean_prompt, corrupted_prompt
        Echoed prompt strings.
    clean_tok, corrupted_tok
        Vocab ids of the model's greedy next-token prediction on each
        side, ``clean_tok != corrupted_tok`` is enforced.
    source_layers, writer_layers
        Lists of layer indices probed. ``source_layers`` is the set of
        ``i`` axes, ``writer_layers`` is the set of ``j`` axes. Cells
        with ``i >= j`` are filled with NaN (path patching the i->j
        edge requires ``i < j``).
    D_clean, D_corrupted
        End-to-end baselines computed on the same forwards as
        :class:`reamp.patching.PatchingResult`.
    D_patched
        Shape ``(n_sources, n_writers)`` fp32. ``D_patched[s, w]`` is
        the Stage 2 logit-diff after substituting the captured
        ``MLP_j``-modulated output (with ``j = writer_layers[w]``) on
        the corrupted forward, where ``j`` was modulated by patching
        ``MLP_i`` (with ``i = source_layers[s]``) clean and freezing
        ``MLP_(i, j)`` at corrupted in Stage 1.

    direct_effect
        Shape ``(n_sources, n_writers)`` fp32.
        ``D_patched - D_corrupted``. Raw logit-diff units, signed.
    recovery_fraction
        Shape ``(n_sources, n_writers)`` fp32.
        ``direct_effect / (D_clean - D_corrupted)``. Cells where
        ``i >= j`` are NaN.
    swing
        Scalar ``D_clean - D_corrupted`` (denominator for the recovery
        fraction).
    freeze_downstream_attn_used
        Echoed configuration so the saved artifact records the run-
        time variant. When ``True``, the Stage 1 sender forward also
        freezes ``attn_out[l in (i, j)]`` at corrupted alongside the
        MLP-only path freeze.

    """

    candidate_id: str
    pair_idx: int
    category_id: str
    clean_prompt: str
    corrupted_prompt: str
    clean_tok: int
    corrupted_tok: int

    source_layers: tuple[int, ...]
    writer_layers: tuple[int, ...]

    D_clean: float
    D_corrupted: float

    D_patched: torch.Tensor
    direct_effect: torch.Tensor
    recovery_fraction: torch.Tensor

    swing: float

    freeze_downstream_attn_used: bool



# Internal helpers



def _make_capture_hook(
    target_position: int,
    out_holder: list[torch.Tensor],
) -> Callable[[torch.Tensor, Any], torch.Tensor]:
    """Build a non-mutating TL forward hook that records the activation
    at ``[batch, target_position, :]`` into ``out_holder`` as fp32.

    The hook returns the activation unchanged, so it is composable with
    upstream substitute hooks on the same tensor.
    """

    def hook_fn(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        out_holder.append(activation[0, target_position, :].detach().to(torch.float32))
        return activation

    return hook_fn


@torch.no_grad()
def _capture_writer_under_path_freeze(
    model: HookedTransformer,
    prompt: str,
    *,
    source_layer: int,
    writer_layer: int,
    clean_mlp_at_source: torch.Tensor,
    corrupted_mlp: torch.Tensor,
    corrupted_attn: torch.Tensor,
    target_position: int,
    freeze_downstream_attn: bool,
) -> torch.Tensor:
    """Stage 1 - run the sender forward, return the writer's output.

    Hooks installed at the target position:

    - ``blocks.{source_layer}.hook_mlp_out`` <- ``clean_mlp_at_source``
      (the source patch).
    - ``blocks.{l}.hook_mlp_out`` <- ``corrupted_mlp[l]`` for
      ``l in (source_layer, writer_layer)`` (the path freeze over
      intermediate MLPs).
    - When ``freeze_downstream_attn`` is True, additionally
      ``blocks.{l}.hook_attn_out`` <- ``corrupted_attn[l]`` for the
      same intermediate range - strict-path appendix variant.
    - A non-mutating capture hook on ``blocks.{writer_layer}.hook_mlp_out``
      that records the writer's recomputed output.

    Returns
    -------
    writer_at_target
        Shape ``(d_model,)`` fp32. The writer's MLP output at
        ``target_position`` after MLP_{source_layer} has been replaced
        with its clean cached value and intermediate MLPs frozen at
        corrupted.
    """
    fwd_hooks: list[tuple[str, Callable]] = [
        (
            f"blocks.{source_layer}.hook_mlp_out",
            _make_substitute_hook(target_position, clean_mlp_at_source),
        ),
    ]
    for ell in range(source_layer + 1, writer_layer):
        fwd_hooks.append(
            (
                f"blocks.{ell}.hook_mlp_out",
                _make_substitute_hook(target_position, corrupted_mlp[ell]),
            )
        )
        if freeze_downstream_attn:
            fwd_hooks.append(
                (
                    f"blocks.{ell}.hook_attn_out",
                    _make_substitute_hook(target_position, corrupted_attn[ell]),
                )
            )

    capture_holder: list[torch.Tensor] = []
    fwd_hooks.append(
        (
            f"blocks.{writer_layer}.hook_mlp_out",
            _make_capture_hook(target_position, capture_holder),
        )
    )

    tokens = _to_tokens(model, prompt)
    model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)

    if not capture_holder:
        raise RuntimeError(
            f"capture hook at blocks.{writer_layer}.hook_mlp_out fired zero "
            "times; check that the writer layer index is in range and that "
            "the toy fixture exposes mlp_out at every layer"
        )
    return capture_holder[0]



# Public entry point



@torch.no_grad()
def compute_path_patching_results(
    model: HookedTransformer,
    pair: PromptPair,
    *,
    source_layers: Sequence[int],
    writer_layers: Sequence[int],
    target_position: int = -1,
    freeze_downstream_attn: bool = False,
) -> PathPatchingResult:
    """Run two-stage MLP-only path patching for every ``(i, j)`` cell in
    ``source_layers * writer_layers``.

    Cells with
    ``i >= j`` (source layer at or after writer layer) are filled with
    NaN - only measure forward edges.

    Parameters
    ----------
    model
        ``HookedTransformer`` to forward through. 
    pair
        :class:`PromptPair` to score.
    source_layers, writer_layers
        Layer indices to probe. Both must be non-empty and in
        ``[0, n_layers)``. Order is preserved in the result tensors.
    target_position
        Seq-axis position to read logits + apply patches at. Default
        ``-1`` (last position).
    freeze_downstream_attn
        If ``True``, the Stage 1 sender forward additionally
        substitutes ``attn_out[l in (i, j)]`` at the target position
        with corrupted cached values. Default ``False``.

    Returns
    -------
    PathPatchingResult

    Raises
    ------
    ValueError
        If ``clean_tok == corrupted_tok``, or 
        if ``source_layers`` / ``writer_layers`` are empty or
        contain out-of-range indices.
    """
    n_layers = model.cfg.n_layers
    src = tuple(int(i) for i in source_layers)
    wri = tuple(int(j) for j in writer_layers)

    if not src or not wri:
        raise ValueError(
            "compute_path_patching_results: source_layers and writer_layers "
            "must be non-empty"
        )
    for layer_idx in src + wri:
        if not (0 <= layer_idx < n_layers):
            raise ValueError(
                f"layer index {layer_idx} out of range [0, {n_layers}); "
                f"sources={src}, writers={wri}"
            )

    # Stage 1 - cache the MLPs
    clean_mlp, _clean_attn, clean_logits = _cache_mlp_at_target(
        model, pair.clean_prompt
    )
    corrupted_mlp, corrupted_attn, corrupted_logits = _cache_mlp_at_target(
        model, pair.corrupted_prompt
    )

    clean_tok = int(clean_logits.argmax().item())
    corrupted_tok = int(corrupted_logits.argmax().item())
    if clean_tok == corrupted_tok:
        raise ValueError(
            f"compute_path_patching_results: clean_tok == corrupted_tok "
            f"(both {clean_tok}); apply_correctness_filter should have "
            "rejected this pair upstream"
        )
    # Compute the baselines
    D_clean = _logit_diff(clean_logits, clean_tok, corrupted_tok)
    D_corrupted = _logit_diff(corrupted_logits, clean_tok, corrupted_tok)
    swing = D_clean - D_corrupted

    # Stage 2 - patch the writer's output
    n_s, n_w = len(src), len(wri)
    D_patched = torch.full((n_s, n_w), float("nan"), dtype=torch.float32)
    for s_idx, i in enumerate(src):
        for w_idx, j in enumerate(wri):
            if i >= j:
                continue
            writer_modulated = _capture_writer_under_path_freeze(
                model,
                pair.corrupted_prompt,
                source_layer=i,
                writer_layer=j,
                clean_mlp_at_source=clean_mlp[i],
                corrupted_mlp=corrupted_mlp,
                corrupted_attn=corrupted_attn,
                target_position=target_position,
                freeze_downstream_attn=freeze_downstream_attn,
            )
            stage2_logits = _run_patched_forward(
                model,
                pair.corrupted_prompt,
                patch_layers={j: writer_modulated},
                freeze_mlp_layers={},
                freeze_attn_layers=None,
                target_position=target_position,
            )
            D_patched[s_idx, w_idx] = _logit_diff(
                stage2_logits, clean_tok, corrupted_tok
            )

    direct_effect = D_patched - D_corrupted
    if abs(swing) < 1e-9:
        recovery_fraction = torch.full_like(direct_effect, float("nan"))
    else:
        recovery_fraction = direct_effect / swing
    nan_mask = torch.isnan(D_patched)
    direct_effect = torch.where(nan_mask, torch.tensor(float("nan")), direct_effect)
    recovery_fraction = torch.where(
        nan_mask, torch.tensor(float("nan")), recovery_fraction
    )

    return PathPatchingResult(
        candidate_id=pair.candidate_id,
        pair_idx=pair.pair_idx,
        category_id=pair.category_id,
        clean_prompt=pair.clean_prompt,
        corrupted_prompt=pair.corrupted_prompt,
        clean_tok=clean_tok,
        corrupted_tok=corrupted_tok,
        source_layers=src,
        writer_layers=wri,
        D_clean=D_clean,
        D_corrupted=D_corrupted,
        D_patched=D_patched,
        direct_effect=direct_effect,
        recovery_fraction=recovery_fraction,
        swing=swing,
        freeze_downstream_attn_used=freeze_downstream_attn,
    )

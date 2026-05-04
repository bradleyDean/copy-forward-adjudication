"""TransformerLens hook wrappers + pre-flight residual-decomposition check.

Pin the five per-layer hook names we rely on,
bundle their tensors into a :class:`LayerActivations` container, and
expose a single sanity check that validates

    h_{ell} + a_{ell} + m_{ell} == h_{ell+1}

for a given layer. 

Hook-name mapping (Csordas et al. notation -> TransformerLens keys)::

    h_{ell}       blocks.{ell}.hook_resid_pre
    a_{ell}       blocks.{ell}.hook_attn_out
    h_hat_{ell}   blocks.{ell}.hook_resid_mid      (== h + a)
    m_{ell}       blocks.{ell}.hook_mlp_out
    h_{ell+1}     blocks.{ell}.hook_resid_post     (== h + a + m)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformer_lens import HookedTransformer


def hook_names(layer: int) -> dict[str, str]:
    """Return the five TransformerLens hook names for ``layer``.

    Keys are short Csordas-style names (``resid_pre``, ``attn_out``,
    ``resid_mid``, ``mlp_out``, ``resid_post``); values are the full
    ``blocks.{layer}.hook_*`` strings used to index into an
    ``ActivationCache``.
    """
    return {
        "resid_pre":  f"blocks.{layer}.hook_resid_pre",
        "attn_out":   f"blocks.{layer}.hook_attn_out",
        "resid_mid":  f"blocks.{layer}.hook_resid_mid",
        "mlp_out":    f"blocks.{layer}.hook_mlp_out",
        "resid_post": f"blocks.{layer}.hook_resid_post",
    }


@dataclass
class LayerActivations:
    """Bundle of the five per-layer tensors used by every Phase 0a metric.

    All tensors share shape ``(seq, d_model)`` - the batch dimension is
    stripped by :func:`extract_layer`. The invariants
    ``h_hat == h + a`` and ``h_post == h + a + m`` hold exactly on
    well-behaved architectures and are validated (to tolerance) by
    :func:`sanity_check_residual_decomposition`.
    """

    h: torch.Tensor        # hook_resid_pre   - residual stream entering the block
    a: torch.Tensor        # hook_attn_out    - attention sublayer write
    h_hat: torch.Tensor    # hook_resid_mid   - h + a
    m: torch.Tensor        # hook_mlp_out     - MLP sublayer write
    h_post: torch.Tensor   # hook_resid_post  - h + a + m (residual entering next block)


def extract_layer(
    cache: Any,
    layer: int,
    batch_idx: int = 0,
) -> LayerActivations:
    """Pull the five hooked tensors for ``layer`` out of a TL ``ActivationCache``."""

    names = hook_names(layer)
    return LayerActivations(
        h=cache[names["resid_pre"]][batch_idx],
        a=cache[names["attn_out"]][batch_idx],
        h_hat=cache[names["resid_mid"]][batch_idx],
        m=cache[names["mlp_out"]][batch_idx],
        h_post=cache[names["resid_post"]][batch_idx],
    )


def run_with_cache(
    model: HookedTransformer,
    prompt_text: str,
) -> tuple[torch.Tensor, Any]:
    """Tokenize ``prompt_text`` and forward-pass it with all hooks cached.

    ``prepend_bos=False`` because Qwen3-Base has no explicit BOS we want
    to prepend at the metric target position."""

    tokens = model.to_tokens(prompt_text, prepend_bos=False)
    logits, cache = model.run_with_cache(tokens, remove_batch_dim=False)
    return logits, cache


@torch.no_grad()
def sanity_check_residual_decomposition(
    model: HookedTransformer,
    prompt_text: str,
    layer: int,
    atol: float = 1e-3,
    rtol: float = 1e-3,
    verbose: bool = False,
) -> bool:
    """Verify ``h + a + m == h_post`` at ``layer`` on ``prompt_text``.

    Returns ``True`` iff the identity holds to the given tolerances; on
    failure (or when ``verbose=True``) prints a one-line diagnostic with
    max- and mean- absolute error.

    Mandatory Phase 0a pre-flight check!!!"""

    _logits, cache = run_with_cache(model, prompt_text)
    act = extract_layer(cache, layer=layer)
    reconstructed = act.h + act.a + act.m
    ok = torch.allclose(reconstructed, act.h_post, atol=atol, rtol=rtol)

    if verbose or not ok:
        diff = (reconstructed - act.h_post).abs()
        h_post_norm = act.h_post.abs().max().clamp(min=1e-12)
        tag = "PASS" if ok else "FAIL"
        print(
            f"[residual-decomp {tag}] layer={layer:>2}  "
            f"max|diff|={diff.max().item():.3e}  "
            f"mean|diff|={diff.mean().item():.3e}  "
            f"rel={(diff.max() / h_post_norm).item():.3e}  "
            f"(atol={atol}, rtol={rtol})"
        )
    return ok

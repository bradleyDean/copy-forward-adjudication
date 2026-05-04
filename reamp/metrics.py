"""The six Csordas et al. per-layer metrics and their aggregation.

For metric definitions (all taken at a single target token position,
per prompt, per layer), see the writeup, Section 4.3."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformer_lens import HookedTransformer

from reamp.hooks import LayerActivations, extract_layer, run_with_cache

METRIC_NAMES: tuple[str, ...] = ("SCR", "MCR", "ACR", "SRC", "MRC", "ARC")


@dataclass
class PerPromptMetrics:
    """All six metric curves for a single prompt."""

    prompt: str
    target_pos: int
    values: dict[str, torch.Tensor]  # name -> shape (n_layers,) float32 on CPU


@dataclass
class AggregatedMetrics:
    """Prompt-stack plus per-layer mean/std for each of the six metrics."""

    per_prompt: list[PerPromptMetrics]
    mean: dict[str, torch.Tensor]  # name -> shape (n_layers,)
    std: dict[str, torch.Tensor]   # name -> shape (n_layers,)


def compute_layer_metrics(
    act: LayerActivations,
    target_pos: int,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Compute all six metrics at ``target_pos`` of a single layer's activations.

    Returns a dict keyed by :data:`METRIC_NAMES` with 0-d tensor values
    (kept on the same device / dtype as ``act``; the caller is
    responsible for moving to CPU). Norms are divided through
    ``clamp(min=eps)`` so a zero residual never produces NaN /
    +/-Inf; ``F.cosine_similarity`` carries its own small eps in the
    denominator for the same reason.
    """
    h = act.h[target_pos].float()
    a = act.a[target_pos].float()
    h_hat = act.h_hat[target_pos].float()
    m = act.m[target_pos].float()

    return {
        "SCR": (a + m).norm() / h.norm().clamp(min=eps),
        "MCR": m.norm() / h_hat.norm().clamp(min=eps),
        "ACR": a.norm() / h.norm().clamp(min=eps),
        "SRC": F.cosine_similarity(a + m, h, dim=-1),
        "MRC": F.cosine_similarity(m, h_hat, dim=-1),
        "ARC": F.cosine_similarity(a, h, dim=-1),
    }


@torch.no_grad()
def compute_prompt_metrics(
    model: HookedTransformer,
    prompt_text: str,
    target_pos: int | None = None,
) -> PerPromptMetrics:
    """Forward-pass ``prompt_text`` and return all six metrics for every layer.

    Single-prompt path (no batching). ``target_pos`` defaults to the
    final token of ``prompt_text`` (which is what Phase 0a measures at
    for every curated prompt - the ``=`` token for arithmetic, the last
    content token for non-arithmetic). The returned tensors are CPU
    float32 to keep saved artifacts device-agnostic.
    """
    _logits, cache = run_with_cache(model, prompt_text)
    n_layers = model.cfg.n_layers
    if target_pos is None:
        tokens = model.to_tokens(prompt_text, prepend_bos=False)
        target_pos = int(tokens.shape[-1] - 1)

    per_layer: list[dict[str, torch.Tensor]] = []
    for L in range(n_layers):
        act = extract_layer(cache, layer=L)
        per_layer.append(compute_layer_metrics(act, target_pos=target_pos))

    values = {
        name: torch.stack([d[name] for d in per_layer]).cpu().float()
        for name in METRIC_NAMES
    }
    return PerPromptMetrics(
        prompt=prompt_text,
        target_pos=target_pos,
        values=values,
    )


def aggregate(per_prompt_list: list[PerPromptMetrics]) -> AggregatedMetrics:
    """Stack per-prompt metrics and compute per-layer mean and std.

    ``std`` uses PyTorch's default (unbiased, N-1 denominator)."""
    
    assert len(per_prompt_list) > 0, "cannot aggregate an empty list of PerPromptMetrics"
    stacked = {
        name: torch.stack([p.values[name] for p in per_prompt_list])
        for name in METRIC_NAMES
    }
    mean = {name: stacked[name].mean(dim=0) for name in METRIC_NAMES}
    std = {name: stacked[name].std(dim=0) for name in METRIC_NAMES}
    return AggregatedMetrics(per_prompt=per_prompt_list, mean=mean, std=std)

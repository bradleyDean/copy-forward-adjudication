"""Interpretive helpers for CLT features - max-activating examples.

Separate from :mod:`reamp.feature_scores` because the logic here is
string-formatting + sparse-tensor scanning, not scoring math. Consumed
by the Phase 0b feature-sweep and candidate-inspection notebooks under
``notebooks/experiments/phase_0b/``.

A *feature* is the pair ``(source_layer, feature_idx)``. The CLT's ``zero_positions`` (typically position 0) is forcibly zeroed
by the wrapper, so entries there are always 0 and filtered out
automatically. No additional masking is required from callers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

from reamp.clt import PromptFeatureActivations

__all__ = [
    "ActivatingExample",
    "top_activating_examples",
    "format_example_row",
]


@dataclass
class ActivatingExample:
    """One ``(prompt, position)`` record where a feature fired strongly."""

    prompt_idx: int # Index into the ``per_prompt`` list.
    prompt: str
    position: int # Token-position index on the ``seq_len`` axis.
    activation: float # The feature's activation value at this ``(prompt, position)``.
    tokens: list[str] | None = None 
    left_ctx: str | None = None # Context strings for display - ``context`` tokens before the firing position.
    target_token: str | None = None # The firing token itself.
    right_ctx: str | None = None # Context strings for display - ``context`` tokens after the firing position.

    def to_dict(self) -> dict:
        """Return a JSON-serializable snapshot (no tensors, no callables)."""
        return {
            "prompt_idx": self.prompt_idx,
            "prompt": self.prompt,
            "position": self.position,
            "activation": self.activation,
            "tokens": list(self.tokens) if self.tokens is not None else None,
            "left_ctx": self.left_ctx,
            "target_token": self.target_token,
            "right_ctx": self.right_ctx,
        }


def _feature_activations_at(
    pfa: PromptFeatureActivations,
    source_layer: int,
    feature_idx: int,
) -> list[tuple[int, float]]:
    """Return ``(position, activation)`` pairs for one feature in one prompt.

    Reads the sparse COO tensor at layer index ``source_layer``,
    feature index ``feature_idx``, keeping only *nonzero* entries.
    Positions where the CLT zero-masks (typically position 0) appear
    as zero entries in the sparse tensor and are therefore excluded by
    construction.
    """
    feats = pfa.activations
    indices = feats.indices()
    values = feats.values()
    if indices.shape[0] != 3: 
        raise ValueError(
            f"expected 3-D sparse activations (n_layers, seq_len, d_transcoder); "
            f"got indices with shape {tuple(indices.shape)}"
        )
    mask = (indices[0] == source_layer) & (indices[2] == feature_idx)
    if not mask.any(): 
        return []
    positions = indices[1][mask].tolist()
    vals = values[mask].to(torch.float32).tolist()
    return list(zip(positions, vals))


def _context_strings(
    tokens: list[str],
    position: int,
    context: int,
) -> tuple[str, str, str] | tuple[None, None, None]:
    """Return ``(left_ctx, target_token, right_ctx)`` as joined strings.

    ``left_ctx`` is the ``context`` tokens immediately before
    ``position``; ``right_ctx`` is the ``context`` tokens immediately
    after. Out-of-range slices are truncated to the available tokens.
    Returns ``(None, None, None)`` if ``position`` is outside
    ``[0, len(tokens))``.
    """
    if position < 0 or position >= len(tokens):
        return None, None, None
    lo = max(0, position - context)
    hi = min(len(tokens), position + context + 1)
    left = "".join(tokens[lo:position])
    right = "".join(tokens[position + 1 : hi])
    target = tokens[position]
    return left, target, right


def top_activating_examples(
    per_prompt: Sequence[PromptFeatureActivations], # Output of :func:`reamp.clt.encode_prompt` applied to each curated prompt.
    source_layer: int, # CLT source layer of the feature to inspect.
    feature_idx: int, # Feature-axis index (``[0, d_transcoder)``).
    k: int = 5, # How many examples to return (default 5).
    context: int = 3, # Number of tokens of context to show on each side of the firing position, if ``tokenize_fn`` is provided. Ignored otherwise.
    tokenize_fn: Callable[[str], list[str]] | None = None,
    min_activation: float = 0.0, # Drop entries with activation below this threshold before ranking. 
) -> list[ActivatingExample]:
    """Return the top-``k`` ``(prompt, position)`` examples for one feature.

    Scans every prompt's sparse activations and records the positions
    where the feature ``(source_layer, feature_idx)`` fires. Ranks by
    activation value descending and returns the top-``k`` across the
    whole pool.
    """
    records: list[ActivatingExample] = []
    for prompt_idx, pfa in enumerate(per_prompt):
        hits = _feature_activations_at(pfa, source_layer, feature_idx)
        for pos, val in hits:
            if val <= min_activation:
                continue
            records.append(
                ActivatingExample(
                    prompt_idx=prompt_idx,
                    prompt=pfa.prompt,
                    position=int(pos),
                    activation=float(val),
                )
            )

    records.sort(key=lambda r: r.activation, reverse=True)
    top = records[:k]

    if tokenize_fn is not None:
        tokens_cache: dict[str, list[str]] = {}
        for rec in top:
            toks = tokens_cache.get(rec.prompt)
            if toks is None:
                toks = list(tokenize_fn(rec.prompt))
                tokens_cache[rec.prompt] = toks
            rec.tokens = toks
            left, target, right = _context_strings(toks, rec.position, context)
            rec.left_ctx = left
            rec.target_token = target
            rec.right_ctx = right
    return top


def format_example_row(
    rec: ActivatingExample,
    max_width: int = 80,
) -> str:
    """One-line formatted summary of an :class:`ActivatingExample`.  """
    if rec.tokens is None:
        ctx = "<no-tokenizer>"
    else:
        left = rec.left_ctx if rec.left_ctx is not None else ""
        target = rec.target_token if rec.target_token is not None else ""
        right = rec.right_ctx if rec.right_ctx is not None else ""
        # U+27E6 / U+27E7 brackets chosen so they never appear in Qwen3 tokenizer output.
        ctx = f"{left}\u27e6{target}\u27e7{right}"
    line = (
        f"act={rec.activation:>7.3f}  "
        f"pos={rec.position:>2d}  | "
        f"{ctx}   "
        f"(prompt: {rec.prompt!r})"
    )
    if len(line) > max_width + 40:  # allow some overhang for prompt repr
        line = line[: max_width + 37] + "..."
    return line

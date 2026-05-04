"""CLT loading + per-prompt feature-activation extraction.

Wrapper over ``circuit_tracer.ReplacementModel`` pinning the API
used by the rest of ``reamp``. Downstream modules
(``reamp.feature_scores`` and the Phase 0b notebook) target only the
names exported here - if a future ``circuit-tracer`` version changes, 
the patch lives in this file.

Typical usage::

    from reamp.clt import (
        load_replacement_model,
        encode_prompt,
        clt_scoring_positions,
        decoder_norms,
        target_position_feature_matrix,
    )
    model = load_replacement_model()
    pfa = encode_prompt(model, "13+26=")
    mask = clt_scoring_positions(model, pfa.activations.shape[1])
    dec = decoder_norms(model, source_layer=14, feature_idx=10027) """

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from circuit_tracer import ReplacementModel

from reamp.model import MODEL_NAME

CLT_NAME = "bluelightai/clt-qwen3-0.6b-base-20k"
DTypeStr = Literal["bfloat16", "float32"]

__all__ = [
    "CLT_NAME",
    "PromptFeatureActivations",
    "load_replacement_model",
    "encode_prompt",
    "clt_scoring_positions",
    "decoder_norms",
    "target_position_feature_matrix",
]



# Loader



def load_replacement_model(
    device: str | None = None,
    dtype: DTypeStr = "bfloat16",
) -> ReplacementModel:
    """Load Qwen3-0.6B-Base wrapped by the BluelightAI 20k CLT. """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]

    model = ReplacementModel.from_pretrained(
        MODEL_NAME,
        CLT_NAME,
        backend="transformerlens",
        dtype=torch_dtype,
        device=device,
    )
    model.eval()
    return model



# Per-prompt encoding



@dataclass
class PromptFeatureActivations:
    """Feature activations for one prompt, stored sparsely. """

    prompt: str
    target_pos: int
    activations: torch.Tensor # (n_layers, seq_len, d_transcoder) on CPU.


@torch.no_grad()
def encode_prompt(model: ReplacementModel, prompt_text: str) -> PromptFeatureActivations:
    """Encode ``prompt_text`` and return a :class:`PromptFeatureActivations`."""
    _, feats = model.get_activations(prompt_text, sparse=True)
    feats = feats.detach().coalesce().cpu()
    target_pos = feats.shape[1] - 1
    return PromptFeatureActivations(
        prompt=prompt_text,
        target_pos=target_pos,
        activations=feats,
    )



# Position masking



def clt_scoring_positions(model: ReplacementModel, seq_len: int) -> torch.Tensor:
    """Boolean mask of shape ``(seq_len,)``: ``True`` at content positions.  """
    mask = torch.ones(seq_len, dtype=torch.bool)
    zero_positions = getattr(model, "zero_positions", None)
    if zero_positions is None:
        return mask
    mask[zero_positions] = False
    return mask # (seq_len,) torch.bool tensor on CPU.



# Decoder-vector inspection



@torch.no_grad()
def decoder_norms(
    model: ReplacementModel,
    source_layer: int,
    feature_idx: int,
) -> torch.Tensor:
    """Per-destination-layer L2 norms of one feature's decoder vectors.  Returns fp32 ."""
    clt = model.transcoders
    idx = torch.tensor([feature_idx], device=clt.threshold.device if hasattr(clt, "threshold") else None)
    dec = clt._get_decoder_vectors(source_layer, idx)  # [1, n_layers - source_layer, d_model]
    return dec.squeeze(0).to(torch.float32).norm(dim=-1).cpu() # (n_layers - source_layer,) 


# Dense slice for feature scoring



def target_position_feature_matrix(
    per_prompt: list[PromptFeatureActivations],
    n_features: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Stack target-position activations into ``(n_prompts, n_layers, n_features)``.

    Sparse representation is retained for the *full* per-(prompt, layer,
    position, feature) tensor (see :class:`PromptFeatureActivations`);
    this helper only applies to the target-position slice.

    Parameters
    ----------
    per_prompt
        Output of :func:`encode_prompt` applied to each curated prompt.
    n_features
        Size of the feature axis (``d_transcoder``). Inferred from the
        first entry's sparse tensor when not provided.
    dtype
        Output dtype. Default ``float32`` because downstream scoring
        math is numerically sensitive; pass ``torch.bfloat16`` to save
        memory (untested).

    Returns
    -------
    matrix
        Dense CPU tensor of shape ``(n_prompts, n_layers, n_features)``.
    """
    if not per_prompt:
        raise ValueError("per_prompt is empty; nothing to stack.")

    first = per_prompt[0].activations
    n_layers = first.shape[0]
    if n_features is None:
        n_features = first.shape[-1]

    matrix = torch.zeros(len(per_prompt), n_layers, n_features, dtype=dtype)

    for i, pfa in enumerate(per_prompt):
        feats = pfa.activations
        if feats.shape[0] != n_layers:
            raise ValueError(
                f"prompt {i} has n_layers={feats.shape[0]} but expected {n_layers}"
            )
        if feats.shape[-1] != n_features:
            raise ValueError(
                f"prompt {i} has n_features={feats.shape[-1]} but expected {n_features}"
            )
        target = pfa.target_pos
        # Select the target-position slice from the sparse tensor. The
        # sparse tensor has shape (n_layers, seq_len, n_features); we
        # index position axis at `target` and densify on the (very
        # sparse, max ~200 entries out of 20480) feature axis.
        indices = feats.indices()  # [3, nnz]
        values = feats.values()
        mask = indices[1] == target
        if not mask.any():
            continue
        layer_ids = indices[0][mask]
        feat_ids = indices[2][mask]
        sel_values = values[mask].to(dtype)
        matrix[i].index_put_((layer_ids, feat_ids), sel_values, accumulate=False)

    return matrix

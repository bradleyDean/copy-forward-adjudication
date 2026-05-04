"""Qwen3-0.6B-Base loading via TransformerLens with the BluelightAI patch.

The BluelightAI-patched TransformerLens fork is pinned in ``requirements.txt``
as a ``git+`` direct reference on branch ``qwen3-base-support``; a vanilla
TransformerLens install does not support ``Qwen/Qwen3-0.6B-Base``.

Typical usage::

    from reamp.model import load_qwen3_base
    model = load_qwen3_base()
    assert model.cfg.n_layers == 28 and model.cfg.d_model == 1024

"""

from __future__ import annotations

from typing import Literal

import torch
from transformer_lens import HookedTransformer

MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
DTypeStr = Literal["bfloat16", "float32"]


def load_qwen3_base(
    device: str | None = None,
    dtype: DTypeStr = "bfloat16",
) -> HookedTransformer:
    """Load Qwen3-0.6B-Base as a TransformerLens ``HookedTransformer``.

    Parameters
    ----------
    device
        Torch device string (e.g. ``"cuda"`` or ``"cpu"``). If ``None``,
        auto-selects CUDA when available, else CPU.
    dtype
        ``"bfloat16"`` (default; ~1.2 GB) or ``"float32"`` (~2.4 GB,
        in case the pre-flight residual sanity check
        fails at bf16 tolerance).
    """
    torch_dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = HookedTransformer.from_pretrained(
        MODEL_NAME,
        device=device,
        torch_dtype=torch_dtype,
    )
    model.eval()
    return model

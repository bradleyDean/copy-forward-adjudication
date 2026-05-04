#!/usr/bin/env python3
"""Encode the curated Phase 0a prompt pool through the CLT and cache to disk.

Loads ``Qwen/Qwen3-0.6B-Base + bluelightai/clt-qwen3-0.6b-base-20k`` once,
iterates the curated prompt set, and saves a
``list[reamp.clt.PromptFeatureActivations]`` 
to ``artifacts/phase_0b/clt_activations.pt``.

The cache is the input to the feature scorer
(``scripts/score_features.py``). .

Examples

    $ python scripts/encode_clt_activations.py
    $ python scripts/encode_clt_activations.py --inputs data/phase_0a/inputs.json
    $ python scripts/encode_clt_activations.py --out artifacts/phase_0b/clt_activations.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reamp.clt import (  # noqa: E402
    CLT_NAME,
    PromptFeatureActivations,
    clt_scoring_positions,
    encode_prompt,
    load_replacement_model,
)
from reamp.inputs import load_curated_set  # noqa: E402
from reamp.model import MODEL_NAME  # noqa: E402

from _shared import format_bytes  # noqa: E402

DEFAULT_INPUTS = REPO_ROOT / "data" / "phase_0a" / "inputs.json"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "phase_0b" / "clt_activations.pt"


def _l0_stats(pfas: list[PromptFeatureActivations]) -> tuple[float, float, float]:
    """Return (mean L0 across-layers at target, min, max) across all prompts.
    """
    totals: list[int] = []
    for pfa in pfas:
        feats = pfa.activations  #  shape (n_layers, seq_len, n_features)
        indices = feats.indices()
        values = feats.values()
        # Count (layer, feature) pairs that fire at target_pos.
        target = pfa.target_pos
        mask = (indices[1] == target) & (values != 0)
        totals.append(int(mask.sum().item()))
    if not totals:
        return 0.0, 0.0, 0.0
    t = torch.tensor(totals, dtype=torch.float32)
    return float(t.mean()), float(t.min()), float(t.max())


@torch.no_grad()
def _spot_check_fvu(
    model,
    prompt: str,
    layer: int,
) -> float:
    """Reconstruct MLP output at ``layer`` for ``prompt`` via the CLT and return FVU at target."""
    from reamp.hooks import run_with_cache as reamp_run

    clt = model.transcoders
    n_layers = model.cfg.n_layers

    _, feats = model.get_activations(prompt, sparse=True)
    _, true_cache = reamp_run(model, prompt)

    pos_ids, layer_ids, _, dec_vecs, _ = clt.select_decoder_vectors(feats)
    input_acts = None
    if clt.W_skip is not None:
        input_acts = torch.stack(
            [true_cache[f"blocks.{ell}.{model.feature_input_hook}"][0] for ell in range(n_layers)]
        )
    recon = clt.compute_reconstruction(pos_ids, layer_ids, dec_vecs, input_acts=input_acts)

    true_mlp = torch.stack(
        [true_cache[f"blocks.{ell}.hook_mlp_out"][0] for ell in range(n_layers)]
    ).to(recon.device).to(recon.dtype)

    target = recon.shape[1] - 1
    diff_sq = (true_mlp[layer, target] - recon[layer, target]).to(torch.float32).pow(2).sum()
    true_sq = true_mlp[layer, target].to(torch.float32).pow(2).sum().clamp(min=1e-12)
    return float((diff_sq / true_sq).item())


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--inputs",
        type=Path,
        default=DEFAULT_INPUTS,
        help=f"Curated prompt set JSON (default: {DEFAULT_INPUTS.relative_to(REPO_ROOT)}).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output cache path (default: {DEFAULT_OUT.relative_to(REPO_ROOT)}).",
    )
    p.add_argument(
        "--device",
        default=None,
        help="Torch device override (default: cuda if available, else cpu).",
    )
    p.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="CLT load dtype (default: bfloat16).",
    )
    p.add_argument(
        "--spot-check-layer",
        type=int,
        default=27,
        help=(
            "Layer to print reconstruction FVU for the first prompt as a sanity "
            "check."
        ),
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only encode the first N prompts (for quick smoke runs; default: all).",
    )
    args = p.parse_args(argv)

    if not args.inputs.is_absolute():
        args.inputs = REPO_ROOT / args.inputs
    if not args.out.is_absolute():
        args.out = REPO_ROOT / args.out

    if not args.inputs.exists():
        p.error(f"Prompt set not found at {args.inputs}")

    args.out.parent.mkdir(parents=True, exist_ok=True)

    prompts = load_curated_set(args.inputs)
    if args.limit is not None:
        prompts = prompts[: args.limit]
    print(f"[encode] loaded {len(prompts)} curated prompts from {args.inputs.relative_to(REPO_ROOT)}")
    print(f"[encode] loading {MODEL_NAME} + {CLT_NAME} (dtype={args.dtype}, device={args.device or 'auto'})")

    t0 = time.perf_counter()
    model = load_replacement_model(device=args.device, dtype=args.dtype)
    print(f"[encode] model loaded in {time.perf_counter() - t0:.1f} s; encoding begins.")

    activations: list[PromptFeatureActivations] = []
    per_prompt_nnz: list[int] = []
    t0 = time.perf_counter()
    for i, prompt in enumerate(prompts):
        pfa = encode_prompt(model, prompt.text)
        activations.append(pfa)
        per_prompt_nnz.append(int(pfa.activations.values().numel()))
        if (i + 1) % 10 == 0 or i == len(prompts) - 1:
            print(
                f"  [{i + 1:>3}/{len(prompts)}] {prompt.text!r:<40} "
                f"seq_len={pfa.activations.shape[1]} nnz={per_prompt_nnz[-1]}"
            )
    enc_t = time.perf_counter() - t0
    print(f"[encode] {len(prompts)} prompts encoded in {enc_t:.1f} s "
          f"({enc_t / max(1, len(prompts)):.2f} s/prompt).")

    # Sanity print - matches the model card's "L0 ~= 115 across layers" benchmark.
    mean_l0, min_l0, max_l0 = _l0_stats(activations)
    print(
        f"[stats] L0 across layers at target position: "
        f"mean={mean_l0:.1f}  min={min_l0:.0f}  max={max_l0:.0f}  "
        f"(model card nominal: ~115)"
    )

    # FVU spot check on the first prompt.
    if activations:
        fvu = _spot_check_fvu(model, activations[0].prompt, args.spot_check_layer)
        print(
            f"[stats] FVU at layer {args.spot_check_layer}, target position on "
            f"{activations[0].prompt!r}: {fvu:.3f}  "
            f"(last-layer nominal ~0.05; middle-layer nominal ~0.5-0.7)"
        )

    # Position-mask advisory: confirm zero_positions shape is what the scorer expects.
    first = activations[0]
    mask = clt_scoring_positions(model, first.activations.shape[1])
    n_masked = int((~mask).sum().item())
    print(
        f"[stats] clt_scoring_positions on the first prompt ({first.prompt!r}): "
        f"{n_masked} of {len(mask)} positions zeroed by the CLT "
        f"(model.zero_positions={model.zero_positions})."
    )

    payload = {
        "model_name": MODEL_NAME,
        "clt_name": CLT_NAME,
        "dtype": args.dtype,
        "n_prompts": len(activations),
        "n_layers": activations[0].activations.shape[0] if activations else None,
        "d_transcoder": activations[0].activations.shape[-1] if activations else None,
        "zero_positions": model.zero_positions,
        "activations": activations,
    }
    torch.save(payload, args.out)
    size_b = args.out.stat().st_size
    print(f"[save] wrote {args.out.relative_to(REPO_ROOT)} ({format_bytes(size_b)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

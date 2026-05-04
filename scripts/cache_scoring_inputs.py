#!/usr/bin/env python3
"""Cache the prompt- and CLT-derived quantities the feature scorer needs.

``reamp.feature_scores`` operates on:

1. A``(n_prompts, n_layers, d_transcoder)`` target-position
   feature-activation matrix already produced by
   ``scripts/encode_clt_activations.py`` into
   ``artifacts/phase_0b/clt_activations.pt``.
2. Per-prompt target-position MLP-write norms ``||m_l(p)||`` (shape
   ``(n_prompts, n_layers)``) and residual-stream norms
   ``||h_post_l(p)||`` (same shape).
3. A per-source-layer decoder-norm table: for each source layer
   ``s in [0, n_layers)``, a ``(d_transcoder, n_layers - s)`` tensor of
   L2 norms ``||w_dec(s -> l, f)||``.

Run after ``scripts/encode_clt_activations.py`` and before
``scripts/score_features.py``. 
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

from reamp.clt import CLT_NAME, load_replacement_model  # noqa: E402
from reamp.hooks import run_with_cache  # noqa: E402
from reamp.inputs import load_curated_set  # noqa: E402
from reamp.model import MODEL_NAME, load_qwen3_base  # noqa: E402

from _shared import format_bytes  # noqa: E402

DEFAULT_INPUTS = REPO_ROOT / "data" / "phase_0a" / "inputs.json"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "phase_0b" / "scoring_inputs.pt"


@torch.no_grad()
def compute_base_norms(model, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Per-prompt target-position ``||m_l||`` and ``||h_post_l||``.

    Returns:
      mlp_out_norms: (n_prompts, n_layers) fp32 CPU
      resid_post_norms: (n_prompts, n_layers) fp32 CPU
      target_positions: list[int] of target positions (last token) per prompt
    """
    n_layers = model.cfg.n_layers
    mlp_out = torch.zeros(len(prompts), n_layers, dtype=torch.float32)
    resid = torch.zeros(len(prompts), n_layers, dtype=torch.float32)
    target_positions: list[int] = []

    for i, prompt in enumerate(prompts):
        _, cache = run_with_cache(model, prompt)
        target = int(cache[f"blocks.0.hook_resid_post"].shape[1] - 1)
        target_positions.append(target)
        for ell in range(n_layers):
            m = cache[f"blocks.{ell}.hook_mlp_out"][0, target].to(torch.float32)
            h_post = cache[f"blocks.{ell}.hook_resid_post"][0, target].to(torch.float32)
            mlp_out[i, ell] = m.norm().cpu()
            resid[i, ell] = h_post.norm().cpu()

    return mlp_out, resid, target_positions


@torch.no_grad()
def compute_decoder_norms(
    model,
    chunk_size: int = 4096,
    verbose: bool = True,
) -> list[torch.Tensor]:
    """Per-source-layer decoder-norm tables.

    Returns a list of length ``n_layers``; entry ``s`` has shape
    ``(d_transcoder, n_layers - s)`` and contains
    ``||w_dec(s -> s+k, f)||`` for ``k = 0, 1, ..., n_layers - s - 1``.
    Chunked along the feature axis to keep peak GPU memory manageable.
    """
    clt = model.transcoders
    n_layers = clt.n_layers
    d_trans = clt.d_transcoder
    all_idx = torch.arange(d_trans, device=next(model.parameters()).device)

    out: list[torch.Tensor] = []
    for s in range(n_layers):
        chunks: list[torch.Tensor] = []
        for start in range(0, d_trans, chunk_size):
            end = min(start + chunk_size, d_trans)
            idx = all_idx[start:end]
            dec = clt._get_decoder_vectors(s, idx)  # (chunk, n_layers - s, d_model)
            norms = dec.to(torch.float32).norm(dim=-1).cpu()
            chunks.append(norms)
            del dec
        table = torch.cat(chunks, dim=0)  # (d_transcoder, n_layers - s)
        assert table.shape == (d_trans, n_layers - s), (
            f"source {s}: expected ({d_trans}, {n_layers - s}), got {tuple(table.shape)}"
        )
        out.append(table)
        if verbose:
            print(
                f"  [decoder norms] source_layer={s:>2d}  "
                f"shape={tuple(table.shape)}  "
                f"mean={table.mean().item():.3f}  max={table.max().item():.3f}"
            )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS,
                   help=f"Curated prompt set (default: {DEFAULT_INPUTS.relative_to(REPO_ROOT)}).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help=f"Output path (default: {DEFAULT_OUT.relative_to(REPO_ROOT)}).")
    p.add_argument("--device", default=None, help="Torch device override.")
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16",
                   help="CLT load dtype (default: bfloat16).")
    p.add_argument("--chunk-size", type=int, default=4096,
                   help="Feature-axis chunk size for decoder-norm computation.")
    p.add_argument("--limit", type=int, default=None,
                   help="Only process the first N prompts (for smoke runs).")
    p.add_argument("--skip-decoder-norms", action="store_true",
                   help="Debug: cache base norms only; skip the per-source-layer sweep.")
    args = p.parse_args(argv)

    if not args.inputs.is_absolute():
        args.inputs = REPO_ROOT / args.inputs
    if not args.out.is_absolute():
        args.out = REPO_ROOT / args.out
    if not args.inputs.exists():
        p.error(f"Prompt set not found at {args.inputs}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    curated = load_curated_set(args.inputs)
    if args.limit is not None:
        curated = curated[: args.limit]
    prompt_texts = [c.text for c in curated]
    print(f"[cache] loaded {len(curated)} prompts from {args.inputs.relative_to(REPO_ROOT)}")

    # Base norms: load the plain HookedTransformer (no CLT hooks running during forward)  
    print(f"[cache] loading plain {MODEL_NAME} (dtype={args.dtype}) for base norms...")
    t0 = time.perf_counter()
    base_model = load_qwen3_base(device=args.device, dtype=args.dtype)  # type: ignore[arg-type]
    print(f"[cache] base model loaded in {time.perf_counter() - t0:.1f} s.")

    print(f"[cache] computing base norms (||m||, ||h_post|| at target position)...")
    t0 = time.perf_counter()
    mlp_out_norms, resid_post_norms, target_positions = compute_base_norms(base_model, prompt_texts)
    print(f"[cache] base norms done in {time.perf_counter() - t0:.1f} s "
          f"({(time.perf_counter() - t0) / max(1, len(prompt_texts)):.2f} s/prompt). "
          f"mlp_out shape={tuple(mlp_out_norms.shape)}  "
          f"resid_post shape={tuple(resid_post_norms.shape)}")
    print(f"  ||m_l||   median={mlp_out_norms.median().item():.3f}  "
          f"max={mlp_out_norms.max().item():.3f}")
    print(f"  ||h_l||   median={resid_post_norms.median().item():.3f}  "
          f"max={resid_post_norms.max().item():.3f}")

    n_layers_base = base_model.cfg.n_layers
    d_model = base_model.cfg.d_model
    # Free VRAM before loading the ReplacementModel for decoder sweeps.
    del base_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    decoder_norms: list[torch.Tensor] | None = None
    d_transcoder: int | None = None
    if not args.skip_decoder_norms:
        print(f"[cache] loading {CLT_NAME} wrapper for decoder-norm sweep (dtype={args.dtype})...")
        t0 = time.perf_counter()
        model = load_replacement_model(device=args.device, dtype=args.dtype)
        print(f"[cache] ReplacementModel loaded in {time.perf_counter() - t0:.1f} s.")
        d_transcoder = model.transcoders.d_transcoder

        print(f"[cache] computing decoder norms (chunk_size={args.chunk_size})...")
        t0 = time.perf_counter()
        decoder_norms = compute_decoder_norms(model, chunk_size=args.chunk_size, verbose=True)
        dec_t = time.perf_counter() - t0
        total_entries = sum(t.numel() for t in decoder_norms)
        print(f"[cache] decoder norms done in {dec_t:.1f} s. "
              f"n_source_layers={len(decoder_norms)}, total_entries={total_entries}")

    payload = {
        "model_name": MODEL_NAME,
        "clt_name": CLT_NAME,
        "dtype": args.dtype,
        "n_prompts": len(curated),
        "n_layers": n_layers_base,
        "d_transcoder": d_transcoder,
        "d_model": d_model,
        "prompts": prompt_texts,
        "target_positions": target_positions,
        "mlp_out_norms": mlp_out_norms,
        "resid_post_norms": resid_post_norms,
        "decoder_norms": decoder_norms,
    }
    torch.save(payload, args.out)
    size_b = args.out.stat().st_size
    print(f"[save] wrote {args.out.relative_to(REPO_ROOT)} ({format_bytes(size_b)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate, sanity-check, filter, and persist the Phase 0a curated input set.

Runs the expensive model-load-plus-correctness-filter step once (on
the local conda env by default; re-runnable on Colab) and writes the
kept prompts to a JSON file that downstream metric notebooks load
cheaply via :func:`reamp.inputs.load_curated_set`.

Usage::

    # default: writes data/phase_0a/inputs.json using Qwen3-0.6B-Base on CUDA if available
    python scripts/dump_inputs.py

    # custom output path
    python scripts/dump_inputs.py --out data/phase_0a/inputs_fp32.json

    # force CPU + fp32
    python scripts/dump_inputs.py --device cpu --dtype float32
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from reamp.inputs import (
    filter_correct,
    generate_phase_0a_prompts,
    save_curated_set,
    tokenize_sanity_check,
)
from reamp.model import load_qwen3_base


def _print_category_table(
    by_cat_kept: Counter, by_cat_drop: Counter
) -> None:
    cats = sorted(set(by_cat_kept) | set(by_cat_drop))
    print("\nCategory      |  kept / total  (pass rate)")
    print("-" * 48)
    for cat in cats:
        k = by_cat_kept.get(cat, 0)
        d = by_cat_drop.get(cat, 0)
        tot = k + d
        rate = f"{(k / tot):.0%}" if tot else "n/a"
        print(f"  {cat:<12}  {k:>3} / {tot:>3}     ({rate})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="data/phase_0a/inputs.json",
        help="Output JSON path (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="torch device string; None selects CUDA when available",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float32"],
        help="Model dtype (default: %(default)s)",
    )
    parser.add_argument(
        "--show-dropped",
        type=int,
        default=20,
        help="Number of dropped prompts to print for inspection (default: %(default)s)",
    )
    args = parser.parse_args()

    out_path = Path(args.out)

    print(f"Loading Qwen3-0.6B-Base (device={args.device or 'auto'}, dtype={args.dtype})...")
    model = load_qwen3_base(device=args.device, dtype=args.dtype)

    prompts = generate_phase_0a_prompts()
    by_cat_total = Counter(p.category for p in prompts)
    print(f"Generated {len(prompts)} candidate prompts: "
          + ", ".join(f"{k}={v}" for k, v in sorted(by_cat_total.items())))

    issues = tokenize_sanity_check(model.tokenizer, prompts)
    if issues:
        print("\nTOKENIZATION ISSUES:")
        for text, msg in issues:
            print(f"  {text!r}: {msg}")
        raise SystemExit(
            "Refusing to continue: fix tokenization issues above (adjust "
            "prompt template or generator) before running the correctness filter."
        )
    print("Tokenization sanity check passed.")

    print("\nRunning correctness filter (greedy-decode one token per prompt)...")
    kept, dropped = filter_correct(model, prompts)

    by_cat_kept = Counter(p.category for p in kept)
    by_cat_drop = Counter(p.category for p in dropped)
    _print_category_table(by_cat_kept, by_cat_drop)

    if dropped and args.show_dropped > 0:
        print(f"\nDropped prompts (up to {args.show_dropped}):")
        for p in dropped[: args.show_dropped]:
            print(f"  {p.text!r:<55}  (expected {p.answer!r})")

    save_curated_set(kept, out_path)
    print(f"\nWrote {len(kept)} kept prompts to {out_path}")


if __name__ == "__main__":
    main()

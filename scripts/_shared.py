"""Helpers shared across the ``scripts/*.py`` driver scripts.

Each script in this directory is run directly as ``python scripts/<name>.py``,
so Python prepends ``scripts/`` to ``sys.path`` automatically and imports of
the form ``from _shared import ...`` resolve without any path manipulation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence


def format_bytes(n: int) -> str:
    """Nicely formated byte count, e.g. ``1536`` -> ``"1.5 KB"``.
    """
    f = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if f < 1024:
            return f"{f:.1f} {unit}"
        f /= 1024
    return f"{f:.1f} TB"


def make_decode_fn(model: Any) -> Any:
    """Build the ``decode_fn`` callable expected by
    :func:`reamp.prompt_pairs.apply_correctness_filter` for a live model.

    Greedy-decodes the prompt's next token at the target position and
    returns ``(tok_id, tok_str, is_single_token=True)``."""

    import torch

    @torch.no_grad()
    def decode_fn(prompt: str) -> tuple[int, str, bool]:
        tokens = model.to_tokens(prompt, prepend_bos=False)
        logits = model(tokens)[0, -1]
        tok_id = int(logits.argmax().item())
        tok_str = model.tokenizer.decode([tok_id])
        return tok_id, tok_str, True

    return decode_fn


def write_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write ``rows`` to ``path`` as CSV using the first row's keys as the header.
    """

    import csv

    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_candidate_filter(
    arg: str | None,
    *,
    default: Sequence[str],
    allowed: Sequence[str],
) -> tuple[str, ...]:
    """Parse a comma-separated ``--candidate(s)`` CLI value."""

    if not arg:
        return tuple(default)
    requested = tuple(s.strip() for s in arg.split(",") if s.strip())
    unknown = [c for c in requested if c not in allowed]
    if unknown:
        raise ValueError(
            f"unknown candidate id(s) {unknown}; not in {tuple(allowed)}"
        )
    return requested

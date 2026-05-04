"""Curated input set for Phase 0a: a flat ``list[CuratedPrompt]``.  
Mostly addition-style prompts of the form ``"{a}+{b}="`` plus a small hand-curated 
non-arithmetic contrast set. No clean/corrupted pair infrastructure here; 

Iterator compatibility:

``CuratedPrompt.__iter__`` yields ``(text, answer)`` - the same ``(prompt, response)`` 
shape that ``llm_effective_depth/analysis/lib/datasets`` classes (Csordas's analysis-lib)
(``GSM8K``, ``Math``, ``HoppingTooLate``) produce. This lets later
phases swap benchmarks into the same metric loops without rewriting.

Usage:


    from reamp.inputs import (
        generate_phase_0a_prompts,
        filter_correct,
        save_curated_set,
    )

    prompts = generate_phase_0a_prompts()             # ~100 candidates
    kept, dropped = filter_correct(model, prompts)    # keep what Qwen3 gets right
    save_curated_set(kept, "data/phase_0a/inputs.json")
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Literal, Protocol

import torch

PromptCategory = Literal["arith_2d", "arith_1d", "arith_mixed", "nonarith"]


@dataclass(frozen=True)
class CuratedPrompt:
    """A single prompt plus the metadata used by the correctness filter.

    Attributes
    ----------
    text
        The prompt string fed to the model (e.g. ``"13+26="``).
    category
        One of ``"arith_2d"``, ``"arith_1d"``, ``"arith_mixed"``, ``"nonarith"``.
    answer
        The expected full continuation (e.g. ``"39"`` or ``" Paris"``), or
        ``None`` for contrast prompts with no ground truth. The correctness
        filter uses prefix matching, not strict equality, so this can be a
        multi-token target and still pass when the model emits only the
        first BPE token.
    """

    text: str
    category: PromptCategory
    answer: str | None

    def __iter__(self) -> Iterator[str | None]:
        """Yield ``(text, answer)`` - matches Csordas's analysis-lib shape."""
        yield self.text
        yield self.answer

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CuratedPrompt":
        return cls(text=d["text"], category=d["category"], answer=d["answer"])


def _arithmetic_answer(a: int, b: int) -> str:
    """Full sum as a decimal string - the expected continuation of ``"{a}+{b}="``."""
    return str(a + b)


def generate_arith_2d_prompts(
    n: int = 40,
    a_range: tuple[int, int] = (10, 99),
    b_range: tuple[int, int] = (10, 99),
    seed: int = 0,
) -> list[CuratedPrompt]:
    """Return ``n`` unique ``"{a}+{b}="`` prompts with both operands two-digit."""
    rng = random.Random(seed)
    out: list[CuratedPrompt] = []
    seen: set[tuple[int, int]] = set()
    while len(out) < n:
        a = rng.randint(*a_range)
        b = rng.randint(*b_range)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        out.append(
            CuratedPrompt(
                text=f"{a}+{b}=",
                category="arith_2d",
                answer=_arithmetic_answer(a, b),
            )
        )
    return out


def generate_arith_1d_prompts(n: int = 10, seed: int = 1) -> list[CuratedPrompt]:
    """Return ``n`` unique ``"{a}+{b}="`` prompts with both operands single-digit."""
    rng = random.Random(seed)
    out: list[CuratedPrompt] = []
    seen: set[tuple[int, int]] = set()
    while len(out) < n and len(seen) < 100:
        a = rng.randint(0, 9)
        b = rng.randint(0, 9)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        out.append(
            CuratedPrompt(
                text=f"{a}+{b}=",
                category="arith_1d",
                answer=_arithmetic_answer(a, b),
            )
        )
    return out


def generate_arith_mixed_prompts(n: int = 10, seed: int = 2) -> list[CuratedPrompt]:
    """Return ``n`` ``"{a}+{b}="`` prompts where exactly one operand is single-digit."""
    rng = random.Random(seed)
    out: list[CuratedPrompt] = []
    seen: set[tuple[int, int]] = set()
    while len(out) < n:
        if rng.random() < 0.5:
            a = rng.randint(0, 9)
            b = rng.randint(10, 99)
        else:
            a = rng.randint(10, 99)
            b = rng.randint(0, 9)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        out.append(
            CuratedPrompt(
                text=f"{a}+{b}=",
                category="arith_mixed",
                answer=_arithmetic_answer(a, b),
            )
        )
    return out


# Hand-curated short continuation prompts with highly predictable answers.
# Answers include the natural leading space (Qwen3's BPE usually merges it
# into the first content token); the correctness filter does prefix matching
# so tokenizations that split the answer across several tokens still pass
# as long as the model's first token is a prefix of the expected string.
_NONARITH_PROMPTS: list[tuple[str, str]] = [
    ("The capital of France is",                             " Paris"),
    ("The capital of Germany is",                            " Berlin"),
    ("The capital of Japan is",                              " Tokyo"),
    ("The capital of Italy is",                              " Rome"),
    ("The capital of Spain is",                              " Madrid"),
    ("The color of the clear sky is",                        " blue"),
    ("Water freezes at zero degrees",                        " Celsius"),
    ("The largest planet in our solar system is",            " Jupiter"),
    ("The chemical symbol for hydrogen is",                     " H"),
    ("The chemical symbol for gold is",                      " Au"),
    ("The first president of the United States was George",  " Washington"),
    ("The author of the play Hamlet is William",             " Shakespeare"),
    ("Shakespeare wrote Romeo and",                          " Juliet"),
    ("The opposite of hot is",                               " cold"),
    ("The opposite of up is",                                " down"),
    ("Two plus two equals",                                  " four"),
    ("A triangle has three",                                 " sides"),
    ("A year has twelve",                                    " months"),
    ("A week has seven",                                     " days"),
    ("The sun rises in the",                                 " east"),
]


def generate_nonarith_prompts() -> list[CuratedPrompt]:
    """Hand-curated short continuation prompts with predictable answers."""
    return [
        CuratedPrompt(text=t, category="nonarith", answer=a)
        for t, a in _NONARITH_PROMPTS
    ]


def generate_phase_0a_prompts() -> list[CuratedPrompt]:
    """Full Phase 0a candidate set."""
    return (
        generate_arith_2d_prompts(n=40)
        + generate_arith_1d_prompts(n=10)
        + generate_arith_mixed_prompts(n=10)
        + generate_nonarith_prompts()
    )



# Tokenization sanity



class _TokenizerLike(Protocol):
    """Minimal duck-typed tokenizer interface used by the sanity helpers."""

    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]:
        ...

    def decode(self, ids: list[int]) -> str:
        ...


def assert_last_token_is_equals(tokenizer: _TokenizerLike, text: str) -> None:
    """Verify the final BPE token of ``text`` decodes exactly to ``'='``.

    If a tokenizer does something unexpected
    here, either the prompt template needs adjusting or the tokenizer is
    wrong. Raises ``AssertionError`` with a diagnostic string.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert len(ids) > 0, f"empty tokenization for {text!r}"
    last = tokenizer.decode([ids[-1]])
    assert last == "=", (
        f"last token of {text!r} decodes to {last!r}, not '='. "
        "Tokenizer might be folding '=' into an adjacent token."
    )


def tokenize_sanity_check(
    tokenizer: _TokenizerLike, prompts: Iterable[CuratedPrompt]
) -> list[tuple[str, str]]:
    """Return ``(text, diagnostic)`` pairs for arithmetic prompts that fail tokenization.

    Non-arithmetic prompts are not checked (they are hand-curated and don't
    have a structural end-token invariant). An empty return list means all
    arithmetic prompts pass.
    """
    issues: list[tuple[str, str]] = []
    for p in prompts:
        if not p.category.startswith("arith"):
            continue
        try:
            assert_last_token_is_equals(tokenizer, p.text)
        except AssertionError as e:
            issues.append((p.text, str(e)))
    return issues



# Target-token position



def target_position(tokenizer: _TokenizerLike, prompt_text: str) -> int:
    """Index of the token whose next-token-prediction we compare against ``answer``."""
    ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    return len(ids) - 1



# Correctness filter



def _is_correct_continuation(pred: str, answer: str) -> bool:
    """True iff ``pred.strip()`` is a non-empty prefix of ``answer.strip()``.

    Prefix-matching (not strict equality) because BPE tokenizers might split
    multi-character answer strings across tokens. For ``" Paris"``, the
    model's greedy top-1 might be ``" P"`` (split) or ``" Paris"`` (merged);
    both should count as correct. Empty predictions are always rejected.

    For short arithmetic answers (``"3"``, ``"39"``, ``"125"``) this
    degenerates to "the first predicted character matches the first digit
    of the sum", which is the right predicate for Phase 0a's correctness
    filter.
    """
    p = pred.strip()
    a = answer.strip()
    return len(p) > 0 and a.startswith(p)


class _ModelLike(Protocol):
    """Minimal surface required by :func:`filter_correct`."""

    tokenizer: _TokenizerLike

    def to_tokens(self, text: str, prepend_bos: bool = ...) -> torch.Tensor:
        ...

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        ...


@torch.no_grad()
def filter_correct(
    model: _ModelLike,
    prompts: Iterable[CuratedPrompt],
) -> tuple[list[CuratedPrompt], list[CuratedPrompt]]:
    """Greedy-decode one token after each prompt; return ``(kept, dropped)``.

    A prompt is kept iff either:

    * ``p.answer is None`` (contrast prompts with no ground truth are always
      kept - they exist to probe what happens on off-distribution input), or
    * The greedy top-1 continuation token decodes to a non-empty prefix of
      ``p.answer`` (see :func:`_is_correct_continuation`).
    """
    kept: list[CuratedPrompt] = []
    dropped: list[CuratedPrompt] = []
    for p in prompts:
        if p.answer is None:
            kept.append(p)
            continue
        tokens = model.to_tokens(p.text, prepend_bos=False)
        logits = model(tokens)[0, -1]
        pred_id = int(logits.argmax().item())
        pred = model.tokenizer.decode([pred_id])
        if _is_correct_continuation(pred, p.answer):
            kept.append(p)
        else:
            dropped.append(p)
    return kept, dropped



# Serialization



def save_curated_set(prompts: Iterable[CuratedPrompt], path: str | Path) -> None:
    """Write ``prompts`` to ``path`` as indented JSON.

    Template::

        {
          "prompts": [
            {"text": "...", "category": "...", "answer": "..." | null},
            ...
          ]
        }

    The parent directory is created if it does not exist.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"prompts": [p.to_dict() for p in prompts]}
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_curated_set(path: str | Path) -> list[CuratedPrompt]:
    """Load a curated set previously written by :func:`save_curated_set`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [CuratedPrompt.from_dict(d) for d in data["prompts"]]

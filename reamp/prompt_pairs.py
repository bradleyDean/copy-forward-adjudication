"""Phase 1 pair-construction and verification helpers.

Dataclasses (:class:`PromptPair`, :class:`ContrastCategory`, :class:`CandidateFeatureSpec`)
plus three operations: assembling clean / corrupted pairs from a
candidate spec, dropping pairs, and running the tri-criterion check. 
For pair-construction rules and the quality-score thresholds , see 
Section 4.4 ("Experimental setup") and Appendix B ("Pair Construction Details").
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

__all__ = [
    "PromptPair",
    "ContrastCategory",
    "CandidateFeatureSpec",
    "ContrastQualityReport",
    "FilterReport",
    "expand_to_pairs",
    "apply_correctness_filter",
    "score_contrast_category",
    "spec_to_dict",
]

@dataclass(frozen=True)
class PromptPair:
    """One clean/corrupted prompt pair belonging to a candidate's category.

    Attributes
    ----------
    candidate_id
        ``"C1"``, ``"C2"``, or ``"C3"`` - which Phase 0b candidate this
        pair targets.
    category_id
        Which :class:`ContrastCategory` the pair came from.
    pair_idx
        Position within the ``(candidate_id, category_id)`` pair list.
    clean_prompt, corrupted_prompt
        Tokenizer-ready strings. 
    clean_answer_tok_str, corrupted_answer_tok_str
        Asserted answer token (with the leading space if the model's
        tokenizer adds one - e.g. ``" Paris"``). ``None`` means the
        correctness filter takes the model's greedy choice as-is and
        only checks that it's a single-token continuation.
    metadata
        Free-form per-pair tags."""

    candidate_id: str
    category_id: str
    pair_idx: int
    clean_prompt: str
    corrupted_prompt: str
    clean_answer_tok_str: str | None = None
    corrupted_answer_tok_str: str | None = None
    metadata: tuple[tuple[str, object], ...] = ()


@dataclass(frozen=True)
class ContrastCategory:
    """
    A category is a proposal: "if we match each of the candidate's
    clean prompts with ``corrupted_prompts[i]``, the candidate feature
    will fire on clean and not on corrupted." Whether the proposal
    holds is validated by :func:`score_contrast_category`.

    Attributes
    ----------
    category_id
        Stable identifier (used in :class:`PromptPair.category_id` and
        in the ``data/phase_1/candidates.json`` cross-reference).
    description
        Rationale.
    corrupted_prompts
        Same length as ``CandidateFeatureSpec.clean_prompts``; index-
        parallel pairing.
    clean_answer_overrides, corrupted_answer_overrides
        Optional parallel lists. ``None`` element => greedy is the
        answer. Whole-field ``None`` => all entries are greedy.
    pair_metadata
        Optional parallel list of dicts; each entry is dropped onto the
        corresponding ``PromptPair.metadata`` field. Whole-field
        ``None`` => no per-pair metadata.
    """

    category_id: str
    description: str
    corrupted_prompts: tuple[str, ...]
    clean_answer_overrides: tuple[str | None, ...] | None = None
    corrupted_answer_overrides: tuple[str | None, ...] | None = None
    pair_metadata: tuple[dict, ...] | None = None

    def __post_init__(self) -> None:
        n = len(self.corrupted_prompts)
        for name, field_val in (
            ("clean_answer_overrides", self.clean_answer_overrides),
            ("corrupted_answer_overrides", self.corrupted_answer_overrides),
            ("pair_metadata", self.pair_metadata),
        ):
            if field_val is not None and len(field_val) != n:
                raise ValueError(
                    f"ContrastCategory {self.category_id!r}: "
                    f"{name} length {len(field_val)} does not match "
                    f"corrupted_prompts length {n}"
                )


@dataclass(frozen=True)
class CandidateFeatureSpec:
    """One Phase 1 candidate, its clean prompts, and all proposed contrasts.

    Attributes
    ----------
    candidate_id
        ``"C1"``, ``"C2"``, ``"C3"``.
    source_layer, feature_idx
        Identifies CLT feature ``F = (source_layer, feature_idx)``
        to verify firing on.
    label
        Short interpretive label (``"literal-is"`` etc.) - used in
        figure subtitles and writeup tables.
    clean_prompts
        Verified-firing clean prompts. Each :class:`ContrastCategory`'s
        ``corrupted_prompts`` is parallel to this list by index.
    clean_source
        String (i.e., ``"phase_0b_active_prompts"``,
        ``"template_literal_is"``, etc.) - useful in the writeup's
        methods note.
    contrast_categories
        ``category_id -> ContrastCategory`` mapping. At least one
        category required.
    primary_category
        ``None`` until picked. Once set, equal to one of
        ``contrast_categories``'s keys.
    """

    candidate_id: str
    source_layer: int
    feature_idx: int
    label: str
    clean_prompts: tuple[str, ...]
    clean_source: str
    contrast_categories: tuple[ContrastCategory, ...]
    primary_category: str | None = None

    def __post_init__(self) -> None:
        if not self.clean_prompts:
            raise ValueError(
                f"CandidateFeatureSpec {self.candidate_id!r}: clean_prompts is empty"
            )
        if not self.contrast_categories:
            raise ValueError(
                f"CandidateFeatureSpec {self.candidate_id!r}: "
                "must register at least one ContrastCategory"
            )
        ids = [c.category_id for c in self.contrast_categories]
        if len(set(ids)) != len(ids):
            raise ValueError(
                f"CandidateFeatureSpec {self.candidate_id!r}: "
                f"duplicate category_ids in {ids}"
            )
        if self.primary_category is not None and self.primary_category not in ids:
            raise ValueError(
                f"CandidateFeatureSpec {self.candidate_id!r}: "
                f"primary_category {self.primary_category!r} not among {ids}"
            )

    def get_category(self, category_id: str) -> ContrastCategory:
        for cat in self.contrast_categories:
            if cat.category_id == category_id:
                return cat
        raise KeyError(
            f"CandidateFeatureSpec {self.candidate_id!r}: "
            f"no category {category_id!r}; "
            f"available: {[c.category_id for c in self.contrast_categories]}"
        )


@dataclass(frozen=True)
class FilterReport:
    """Kill-counts produced by :func:`apply_correctness_filter`.

    Each counter increments at most once per pair.
    """

    n_in: int
    n_out: int
    killed_token_collision: int
    killed_clean_mismatch: int
    killed_corrupted_mismatch: int
    killed_multi_token_answer: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ContrastQualityReport:
    """Per-pair tri-criterion + summary score for one ``(candidate, category)``.

    Per-pair fields are parallel lists of length ``n_pairs``. The
    summary fields aggregate across them.

    Quality rubric
    --------------
    - ``passes_clean_active``: clean activation > ``clean_active_factor
      * median_active`` AND clean rank <= ``rank_active_threshold``.
    - ``passes_corrupted_inactive``: corrupted activation <
      ``corrupted_inactive_factor * median_active`` AND corrupted rank
      > ``rank_inactive_threshold``.
    - ``passes_ratio``: ``clean_activation / (corrupted_activation +
      eps) > ratio_threshold``.

    The ``quality_score`` is the geometric mean of the three
    pass-rates. Categories with ``< 0.6`` should be replaced.
    """

    candidate_id: str
    category_id: str
    n_pairs: int

    clean_activation: tuple[float, ...]
    corrupted_activation: tuple[float, ...]
    clean_rank: tuple[int, ...]
    corrupted_rank: tuple[int, ...]

    passes_clean_active: tuple[bool, ...]
    passes_corrupted_inactive: tuple[bool, ...]
    passes_ratio: tuple[bool, ...]

    n_good_pairs: int
    quality_score: float

    # Threshold record so the writeup can cite exact values
    median_active_activation: float
    clean_active_factor: float
    corrupted_inactive_factor: float
    rank_active_threshold: int
    rank_inactive_threshold: int
    ratio_threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


# Helpers


def expand_to_pairs(
    spec: CandidateFeatureSpec, category_id: str
) -> list[PromptPair]:
    """Convert a ``(candidate, category)`` into a flat ``list[PromptPair]``.

    Pairs by index: ``spec.clean_prompts[i]`` <-> ``cat.corrupted_prompts[i]``. 

    Raises
    ------
    ValueError
        If the parallel lengths disagree.
    """
    cat = spec.get_category(category_id)
    n_clean = len(spec.clean_prompts)
    n_corrupted = len(cat.corrupted_prompts)
    if n_clean != n_corrupted:
        raise ValueError(
            f"expand_to_pairs({spec.candidate_id!r}, {category_id!r}): "
            f"len(clean_prompts)={n_clean} but "
            f"len(corrupted_prompts)={n_corrupted}; "
            "templates must be parallel by index"
        )

    pairs: list[PromptPair] = []
    for i, (clean, corrupted) in enumerate(
        zip(spec.clean_prompts, cat.corrupted_prompts)
    ):
        clean_ans = (
            cat.clean_answer_overrides[i]
            if cat.clean_answer_overrides is not None
            else None
        )
        corrupted_ans = (
            cat.corrupted_answer_overrides[i]
            if cat.corrupted_answer_overrides is not None
            else None
        )
        meta_dict: dict = (
            dict(cat.pair_metadata[i])
            if cat.pair_metadata is not None
            else {}
        )
        meta_tuple = tuple(sorted(meta_dict.items()))
        pairs.append(
            PromptPair(
                candidate_id=spec.candidate_id,
                category_id=category_id,
                pair_idx=i,
                clean_prompt=clean,
                corrupted_prompt=corrupted,
                clean_answer_tok_str=clean_ans,
                corrupted_answer_tok_str=corrupted_ans,
                metadata=meta_tuple,
            )
        )
    return pairs


def apply_correctness_filter(
    pairs: Sequence[PromptPair],
    *,
    decode_fn: Callable[[str], tuple[int, str, bool]],
) -> tuple[list[PromptPair], FilterReport]:
    """Drop pairs that fail one of four correctness sub-checks:

    1. ``clean_tok != corrupted_tok``
    2. If ``pair.clean_answer_tok_str is not None``: the model's greedy
       continuation token-string equals the asserted answer.
    3. If ``pair.corrupted_answer_tok_str is not None``: same for the
       corrupted side.
    4. ``is_single_token`` (the third element of ``decode_fn``'s
       return) is true for both sides - a multi-token continuation
       (e.g. ``" 12"`` decoding as ``[" 1", "2"]``) breaks the
       single-token logit-diff readout.

    Asserted answer check uses string equality after stripping
    surrounding whitespace, allowing templates to write ``"Paris"`` and
    accept either ``" Paris"`` or ``"Paris"`` from tokenizer.

    Parameters
    ----------
    pairs
        Pairs to filter.
    decode_fn
        Callable taking a prompt string, returning
        ``(token_id, token_str, is_single_token)``: the model's greedy
        next-token id, its decoded string form, and whether the asserted
        answer (or, if no assertion, the greedy choice) is a single-
        token continuation.

    Returns
    -------
    survivors, report
        Survivors list (subset of ``pairs``, original order preserved)
        and a :class:`FilterReport` with kill-counts.
    """
    survivors: list[PromptPair] = []
    killed_collision = 0
    killed_clean = 0
    killed_corrupted = 0
    killed_multi = 0

    for pair in pairs:
        clean_id, clean_str, clean_single = decode_fn(pair.clean_prompt)
        corrupted_id, corrupted_str, corrupted_single = decode_fn(pair.corrupted_prompt)

        if clean_id == corrupted_id:
            killed_collision += 1
            continue
        if pair.clean_answer_tok_str is not None and (
            clean_str.strip() != pair.clean_answer_tok_str.strip()
        ):
            killed_clean += 1
            continue
        if pair.corrupted_answer_tok_str is not None and (
            corrupted_str.strip() != pair.corrupted_answer_tok_str.strip()
        ):
            killed_corrupted += 1
            continue
        if not (clean_single and corrupted_single):
            killed_multi += 1
            continue
        survivors.append(pair)

    report = FilterReport(
        n_in=len(pairs),
        n_out=len(survivors),
        killed_token_collision=killed_collision,
        killed_clean_mismatch=killed_clean,
        killed_corrupted_mismatch=killed_corrupted,
        killed_multi_token_answer=killed_multi,
    )
    return survivors, report


def score_contrast_category(
    pairs: Sequence[PromptPair],
    candidate_id: str,
    category_id: str,
    *,
    activation_fn: Callable[[str], tuple[float, int]],
    median_active_activation: float,
    clean_active_factor: float = 0.5,
    corrupted_inactive_factor: float = 0.1,
    rank_active_threshold: int = 50,
    rank_inactive_threshold: int = 500,
    ratio_threshold: float = 5.0,
    eps: float = 1e-6,
) -> ContrastQualityReport:
    """Run the tri-criterion verification on one ``(candidate, category)``.

    Parameters
    ----------
    pairs
        Output of :func:`expand_to_pairs` (or any subset of
        :class:`PromptPair`'s for one ``(candidate, category)``).
    candidate_id, category_id
        For the report, not used for filtering.
    activation_fn
        Callable mapping a prompt string to
        ``(feature_activation_at_target, feature_rank_at_target)`` for
        the candidate's CLT feature ``(source_layer, feature_idx)``.
    median_active_activation
        Median of the candidate feature's activation over Phase 0b's
        active-prompt set (precomputed in
        ``artifacts/phase_0b/feature_scores.pt``).
    clean_active_factor, corrupted_inactive_factor, ratio_threshold,
    rank_active_threshold, rank_inactive_threshold
        Tri-criterion knobs. Defaults match the Phase 1 quality 
        thresholds. 
    eps
        Numerical guard for division.

    Returns
    -------
    ContrastQualityReport
        One per ``(candidate, category)``. The ``quality_score`` field
        is the headline number that drives ``primary_category``
        selection.
    """
    clean_acts: list[float] = []
    corrupted_acts: list[float] = []
    clean_ranks: list[int] = []
    corrupted_ranks: list[int] = []

    for pair in pairs:
        ca, cr = activation_fn(pair.clean_prompt)
        xa, xr = activation_fn(pair.corrupted_prompt)
        clean_acts.append(float(ca))
        clean_ranks.append(int(cr))
        corrupted_acts.append(float(xa))
        corrupted_ranks.append(int(xr))

    clean_active_threshold = clean_active_factor * median_active_activation
    corrupted_inactive_threshold = corrupted_inactive_factor * median_active_activation

    pass_clean_active: list[bool] = []
    pass_corrupted_inactive: list[bool] = []
    pass_ratio: list[bool] = []
    for ca, cr, xa, xr in zip(clean_acts, clean_ranks, corrupted_acts, corrupted_ranks):
        pass_clean_active.append(
            ca > clean_active_threshold and cr <= rank_active_threshold
        )
        pass_corrupted_inactive.append(
            xa < corrupted_inactive_threshold and xr > rank_inactive_threshold
        )
        pass_ratio.append((ca / (xa + eps)) > ratio_threshold)

    n = len(pairs)
    if n == 0:
        quality_score = 0.0
        n_good = 0
    else:
        rate_a = sum(pass_clean_active) / n
        rate_b = sum(pass_corrupted_inactive) / n
        rate_c = sum(pass_ratio) / n
        quality_score = (rate_a * rate_b * rate_c) ** (1 / 3)
        n_good = sum(
            a and b and c
            for a, b, c in zip(pass_clean_active, pass_corrupted_inactive, pass_ratio)
        )

    return ContrastQualityReport(
        candidate_id=candidate_id,
        category_id=category_id,
        n_pairs=n,
        clean_activation=tuple(clean_acts),
        corrupted_activation=tuple(corrupted_acts),
        clean_rank=tuple(clean_ranks),
        corrupted_rank=tuple(corrupted_ranks),
        passes_clean_active=tuple(pass_clean_active),
        passes_corrupted_inactive=tuple(pass_corrupted_inactive),
        passes_ratio=tuple(pass_ratio),
        n_good_pairs=n_good,
        quality_score=quality_score,
        median_active_activation=median_active_activation,
        clean_active_factor=clean_active_factor,
        corrupted_inactive_factor=corrupted_inactive_factor,
        rank_active_threshold=rank_active_threshold,
        rank_inactive_threshold=rank_inactive_threshold,
        ratio_threshold=ratio_threshold,
    )


# Serialization helpers


def spec_to_dict(spec: CandidateFeatureSpec) -> dict:
    """Convert a :class:`CandidateFeatureSpec` to a YAML/JSON-friendly dict.

    Used by ``scripts/render_prompt_pairs.py`` to dump
    ``data/phase_1/prompt_pairs.yaml``. 

    """
    return {
        "candidate_id": spec.candidate_id,
        "source_layer": spec.source_layer,
        "feature_idx": spec.feature_idx,
        "label": spec.label,
        "clean_source": spec.clean_source,
        "primary_category": spec.primary_category,
        "clean_prompts": list(spec.clean_prompts),
        "contrast_categories": [
            {
                "category_id": cat.category_id,
                "description": cat.description,
                "corrupted_prompts": list(cat.corrupted_prompts),
                "clean_answer_overrides": (
                    list(cat.clean_answer_overrides)
                    if cat.clean_answer_overrides is not None
                    else None
                ),
                "corrupted_answer_overrides": (
                    list(cat.corrupted_answer_overrides)
                    if cat.corrupted_answer_overrides is not None
                    else None
                ),
                "pair_metadata": (
                    [dict(m) for m in cat.pair_metadata]
                    if cat.pair_metadata is not None
                    else None
                ),
            }
            for cat in spec.contrast_categories
        ],
    }

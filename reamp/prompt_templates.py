"""Phase 1 candidate-specific prompt template generators.

Each ``build_<candidate>_spec()`` returns a
:class:`reamp.prompt_pairs.CandidateFeatureSpec` for one of the three
Phase 0b candidates: C1 (literal-``is`` feature ``(0, 20001)``) and
the equals-feature pair C2 / C3 (``(0, 15224)`` and ``(0, 16108)``).
The candidate selection, the rationale for each contrast category,
and the C2 / C3 mutual-counterfactual construction are documented in
the writeup, Section 5.2 ("Phase 0b Candidate Selection") and
Appendix B ("Pair Construction Details").
"""

from __future__ import annotations

from reamp.prompt_pairs import (
    CandidateFeatureSpec,
    ContrastCategory,
)

__all__ = [
    "build_c1_spec",
    "build_c2_spec",
    "build_c3_spec",
    "build_all_specs",
    "C1_SOURCE_LAYER",
    "C1_FEATURE_IDX",
    "C2_SOURCE_LAYER",
    "C2_FEATURE_IDX",
    "C3_SOURCE_LAYER",
    "C3_FEATURE_IDX",
]


# Candidate identifiers (locked at phase 1, see candidates.json)

C1_SOURCE_LAYER, C1_FEATURE_IDX = 0, 20001
C2_SOURCE_LAYER, C2_FEATURE_IDX = 0, 15224
C3_SOURCE_LAYER, C3_FEATURE_IDX = 0, 16108


# C1 - literal-`is` feature

# Each entry is a 4-tuple: (clean, no_is_present, past_tense_was, abstract_is).
# Hand-authored parallel-by-index so the no_is / was / abstract variants line
# up cleanly with the literal-is clean prompt at the same row.
_C1_PROMPT_QUADS: tuple[tuple[str, str, str, str], ...] = (
    # The first 10 are Phase 0a's curated literal-is prompts (verified-firing
    # in Phase 0b's active set). These are the most reliable seeds.
    (
        "The capital of France is",
        "The capital of France:",
        "The capital of France was",
        "What's hard to accept is",
    ),
    (
        "The capital of Germany is",
        "The capital of Germany:",
        "The capital of Germany was",
        "Our way of life is",
    ),
    (
        "The capital of Japan is",
        "The capital of Japan:",
        "The capital of Japan was",
        "The fundamental tension is",
    ),
    (
        "The capital of Italy is",
        "The capital of Italy:",
        "The capital of Italy was",
        "What I find most striking is",
    ),
    (
        "The capital of Spain is",
        "The capital of Spain:",
        "The capital of Spain was",
        "The reason this matters is",
    ),
    (
        "The chemical symbol for water is",
        "The chemical symbol for water:",
        "The chemical symbol for water was",
        "Something worth remembering is",
    ),
    (
        "The chemical symbol for gold is",
        "The chemical symbol for gold:",
        "The chemical symbol for gold was",
        "What I want to emphasize is",
    ),
    (
        "The author of the play Hamlet is William",
        "The author of the play Hamlet: William",
        "The author of the play Hamlet was William",
        "What we tend to forget is that William",
    ),
    (
        "The opposite of hot is",
        "The opposite of hot:",
        "The opposite of hot was",
        "Part of what makes this hard is",
    ),
    (
        "The opposite of up is",
        "The opposite of up:",
        "The opposite of up was",
        "What everyone seems to miss is",
    ),
    # Templated extensions - same literal-attribute structure, broader topic.
    (
        "The first letter of the alphabet is",
        "The first letter of the alphabet:",
        "The first letter of the alphabet was",
        "The thing about this whole business is",
    ),
    (
        "The largest planet in our solar system is",
        "The largest planet in our solar system:",
        "The largest planet in our solar system was",
        "The point I keep coming back to is",
    ),
    (
        "The author of Romeo and Juliet is William",
        "The author of Romeo and Juliet: William",
        "The author of Romeo and Juliet was William",
        "What makes this so frustrating is that William",
    ),
    (
        "The smallest prime number is",
        "The smallest prime number:",
        "The smallest prime number was",
        "What we often overlook is",
    ),
    (
        "The color of the sky on a clear day is",
        "The color of the sky on a clear day:",
        "The color of the sky on a clear day was",
        "The deeper truth here is",
    ),
    (
        "The currency of Japan is the",
        "The currency of Japan: the",
        "The currency of Japan was the",
        "What concerns me most is the",
    ),
    (
        "The opposite of black is",
        "The opposite of black:",
        "The opposite of black was",
        "The moral of the story is",
    ),
    (
        "The capital of England is",
        "The capital of England:",
        "The capital of England was",
        "What strikes me most is",
    ),
    (
        "The largest ocean in the world is the",
        "The largest ocean in the world: the",
        "The largest ocean in the world was the",
        "What's truly remarkable is the",
    ),
    (
        "The boiling point of water in Celsius is",
        "The boiling point of water in Celsius:",
        "The boiling point of water in Celsius was",
        "What worries me about this is",
    ),
    (
        "The element with atomic number 1 is",
        "The element with atomic number 1:",
        "The element with atomic number 1 was",
        "What this really comes down to is",
    ),
    (
        "The fastest land animal is the",
        "The fastest land animal: the",
        "The fastest land animal was the",
        "What everyone keeps missing is the",
    ),
    (
        "The author of Pride and Prejudice is Jane",
        "The author of Pride and Prejudice: Jane",
        "The author of Pride and Prejudice was Jane",
        "What people keep forgetting is that Jane",
    ),
    (
        "The opposite of full is",
        "The opposite of full:",
        "The opposite of full was",
        "What I keep noticing is",
    ),
    (
        "The capital of Russia is",
        "The capital of Russia:",
        "The capital of Russia was",
        "The bottom line is",
    ),
    (
        "The largest country by area is",
        "The largest country by area:",
        "The largest country by area was",
        "What I find genuinely surprising is",
    ),
    (
        "The Earth's only natural satellite is the",
        "The Earth's only natural satellite: the",
        "The Earth's only natural satellite was the",
        "The most important thing to remember is the",
    ),
    (
        "The currency of the United Kingdom is the",
        "The currency of the United Kingdom: the",
        "The currency of the United Kingdom was the",
        "What this really hinges on is the",
    ),
    (
        "The opposite of empty is",
        "The opposite of empty:",
        "The opposite of empty was",
        "What's most troubling about this is",
    ),
    (
        "The chemical symbol for sodium is",
        "The chemical symbol for sodium:",
        "The chemical symbol for sodium was",
        "What I find most compelling is",
    ),
)

# Asserted answers for the clean side only (literal-is prompts).
# Corrupted side is left to greedy decoding - we only need
# clean_tok != corrupted_tok, not a specific corrupted answer.
_C1_CLEAN_ANSWERS: tuple[str, ...] = (
    " Paris",
    " Berlin",
    " Tokyo",
    " Rome",
    " Madrid",
    " H",
    " Au",
    " Shakespeare",
    " cold",
    " down",
    " A",
    " Jupiter",
    " Shakespeare",
    " 2",
    " blue",
    " yen",
    " white",
    " London",
    " Pacific",
    " 100",
    " hydrogen",
    " cheetah",
    " Austen",
    " empty",
    " Moscow",
    " Russia",
    " Moon",
    " pound",
    " full",
    " Na",
)


def build_c1_spec() -> CandidateFeatureSpec:
    """C1 - literal-`is` feature spec with three contrast categories.

    Returns a :class:`CandidateFeatureSpec` whose ``clean_prompts`` are
    30 literal-attribute "X is Y" prompts and whose
    ``contrast_categories`` are ``no_is_present``, ``past_tense_was``,
    and ``literal_is_to_abstract_is``. ``primary_category`` is ``None``
    until the notebook's quality-report selects it.
    """
    if len(_C1_PROMPT_QUADS) != len(_C1_CLEAN_ANSWERS):
        raise AssertionError("C1 prompt-quads / clean-answers length mismatch")

    clean_prompts = tuple(q[0] for q in _C1_PROMPT_QUADS)
    no_is = tuple(q[1] for q in _C1_PROMPT_QUADS)
    past_was = tuple(q[2] for q in _C1_PROMPT_QUADS)
    abstract_is = tuple(q[3] for q in _C1_PROMPT_QUADS)

    return CandidateFeatureSpec(
        candidate_id="C1",
        source_layer=C1_SOURCE_LAYER,
        feature_idx=C1_FEATURE_IDX,
        label="literal-is",
        clean_prompts=clean_prompts,
        clean_source="phase_0a_curated_plus_template_extensions",
        contrast_categories=(
            ContrastCategory(
                category_id="no_is_present",
                description=(
                    "Drop 'is' from each clean prompt and substitute a colon "
                    "(or comparable punctuation) so the surface trigger is "
                    "absent entirely. Tests the strongest version of the "
                    "literal-is hypothesis: feature should not fire without "
                    "an 'is' token at all."
                ),
                corrupted_prompts=no_is,
                clean_answer_overrides=_C1_CLEAN_ANSWERS,
                corrupted_answer_overrides=None,
                pair_metadata=None,
            ),
            ContrastCategory(
                category_id="past_tense_was",
                description=(
                    "Swap 'is' -> 'was' so the surface position remains "
                    "occupied by a state-of-being verb but the literal-is feature "
                    "should not fire. Tests tense-specificity."
                ),
                corrupted_prompts=past_was,
                clean_answer_overrides=_C1_CLEAN_ANSWERS,
                corrupted_answer_overrides=None,
                pair_metadata=None,
            ),
            ContrastCategory(
                category_id="literal_is_to_abstract_is",
                description=(
                    "Replace the literal-attribute clean prompt with an "
                    "abstract-discourse 'is' prompt at the same row index. "
                    "Tests whether the feature distinguishes the literal "
                    "(our distribution) from the abstract (BluelightAI's "
                    "auto-interp distribution) usage of 'is'."
                ),
                corrupted_prompts=abstract_is,
                clean_answer_overrides=_C1_CLEAN_ANSWERS,
                corrupted_answer_overrides=None,
                pair_metadata=None,
            ),
        ),
        primary_category=None,
    )


# C2 / C3 - equals-feature family (shared template machinery)


def _carry_required(prompt: str) -> bool | None:
    """Return ``True``/``False`` if ``prompt`` contains an explicit 2-digit
    addition that the model is being asked to evaluate (so a "carry"
    annotation is meaningful), otherwise ``None``.
    """
    import re

    m = re.search(r"(\d+)\s*\+\s*(\d+)", prompt)
    if m is None:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    return ((a % 10) + (b % 10)) >= 10


# Hand-authored equals-template rows. Each row is
#   (number_pre_equals_prompt, variable_pre_equals_prompt)
# parallel-by-index. Discriminator: in every row, the *last non-space
# character before `=`* must be a digit on the number side and an
# ASCII letter on the variable side. Ambiguous surface forms (e.g.
# ``f(2) =`` whose pre-`=` token is ``)`` regardless of inside-paren
# content) are deliberately excluded so neither C2 nor C3 fires
# spuriously across the swap.
#
# IMPORTANT - no trailing space after the final ``=``. The candidate
# features (C2 / C3) fire on the ``=`` token (or `` =`` when the
# tokenizer merges the leading space with ``=``). With a trailing
# space, the prompt's last token is the space, not ``=``, and the
# CLT records zero activation for both features at the target slot -
# verified inline in the experiment notebook before this template was
# revised. Keeping the prompt's last character as ``=`` puts the
# target position on the trigger token, so Part E's tri-criterion
# verification runs against the activations the candidates were
# selected for in Phase 0b.
_EQUALS_PROMPT_PAIRS: tuple[tuple[str, str], ...] = (
    # --- Standalone short forms ---
    ("5 =", "x ="),
    ("7 =", "y ="),
    ("3 =", "z ="),
    ("9 =", "n ="),
    ("12 =", "ab ="),
    ("25 =", "xy ="),
    ("47 =", "pq ="),
    ("99 =", "zz ="),
    ("100 =", "abc ="),
    ("42 =", "qq ="),
    # --- Explicit additions (carry-meaningful when both operands are 2-digit) ---
    ("8 + 9 =", "a + b ="),
    ("3 + 4 =", "p + q ="),
    ("1 + 1 =", "a + a ="),
    ("5 + 5 =", "p + p ="),
    ("16 + 27 =", "n + m ="),
    ("48 + 35 =", "x + y ="),
    ("11 + 22 =", "u + v ="),
    ("60 + 30 =", "a + c ="),
    # --- Compound (Let-Then) forms ---
    ("Let n = 12. Then 5 =", "Let n = 12. Then x ="),
    ("Let a = 7. Then 3 =", "Let a = 7. Then y ="),
    ("Let k = 99. Then 1 =", "Let k = 99. Then z ="),
    ("Let p = 4. Then 8 =", "Let p = 4. Then m ="),
    # --- Inequality / comparison neighborhood ---
    ("if 5 =", "if x ="),
    ("when 10 =", "when n ="),
    ("with 3 =", "with k ="),
    # --- Word-equation framings ---
    ("answer: 7 =", "answer: x ="),
    ("solution: 12 =", "solution: y ="),
    ("compute: 6 =", "compute: w ="),
    ("result: 19 =", "result: r ="),
    ("so 7 =", "so z ="),
)


def _equals_metadata_for(number_prompt: str) -> dict:
    """Per-row metadata derived from the number-side prompt."""
    carry = _carry_required(number_prompt)
    return {"carry": carry}


def build_c2_spec() -> CandidateFeatureSpec:
    """C2 - `=` after a number; variable-equals as the corrupted counterfactual."""
    number_prompts = tuple(p[0] for p in _EQUALS_PROMPT_PAIRS)
    variable_prompts = tuple(p[1] for p in _EQUALS_PROMPT_PAIRS)
    metadata = tuple(_equals_metadata_for(p[0]) for p in _EQUALS_PROMPT_PAIRS)

    return CandidateFeatureSpec(
        candidate_id="C2",
        source_layer=C2_SOURCE_LAYER,
        feature_idx=C2_FEATURE_IDX,
        label="equals-after-number",
        clean_prompts=number_prompts,
        clean_source="template_equals_number_pre",
        contrast_categories=(
            ContrastCategory(
                category_id="variable_equals",
                description=(
                    "Pair each number-pre-`=` prompt with a structurally "
                    "matched variable-pre-`=` prompt. C3 is expected to fire "
                    "on the corrupted side; C2 should not. This makes the "
                    "C2 vs C3 split a direct cross-feature contrast: any "
                    "Phase 1 signal on C2 is specifically about number-equals, "
                    "not about equals-after-anything."
                ),
                corrupted_prompts=variable_prompts,
                clean_answer_overrides=None,
                corrupted_answer_overrides=None,
                pair_metadata=metadata,
            ),
        ),
        primary_category="variable_equals",
    )


def build_c3_spec() -> CandidateFeatureSpec:
    """C3 - `=` after a variable; number-equals as the corrupted counterfactual.

    Roles are role-swapped from :func:`build_c2_spec`: the variable-pre-`=`
    pool becomes the clean side, the number-pre-`=` pool becomes the
    corrupted side. The carry-annotation on each pair's metadata is read
    from the *number-side* prompt (the side where the carry computation
    is meaningful, regardless of which side is currently labeled clean).
    This lets the C3 plot's carry-vs-no-carry sub-split read the same
    flag as C2's plot would.
    """
    number_prompts = tuple(p[0] for p in _EQUALS_PROMPT_PAIRS)
    variable_prompts = tuple(p[1] for p in _EQUALS_PROMPT_PAIRS)
    metadata = tuple(_equals_metadata_for(p[0]) for p in _EQUALS_PROMPT_PAIRS)

    return CandidateFeatureSpec(
        candidate_id="C3",
        source_layer=C3_SOURCE_LAYER,
        feature_idx=C3_FEATURE_IDX,
        label="equals-after-variable",
        clean_prompts=variable_prompts,
        clean_source="template_equals_variable_pre",
        contrast_categories=(
            ContrastCategory(
                category_id="number_equals",
                description=(
                    "Pair each variable-pre-`=` prompt with the structurally "
                    "matched number-pre-`=` prompt. C2 is expected to fire "
                    "on the corrupted side; C3 should not. Mirrors the C2 "
                    "spec; the role of clean/corrupted is swapped so that "
                    "either candidate's recovery-fraction signal is "
                    "validated against the other as the counterfactual."
                ),
                corrupted_prompts=number_prompts,
                clean_answer_overrides=None,
                corrupted_answer_overrides=None,
                pair_metadata=metadata,
            ),
        ),
        primary_category="number_equals",
    )


# Top-level convenience


def build_all_specs() -> dict[str, CandidateFeatureSpec]:
    """Return ``{"C1": ..., "C2": ..., "C3": ...}`` - one entry per candidate.

    Used by ``scripts/render_prompt_pairs.py`` to dump
    ``data/phase_1/prompt_pairs.yaml`` and by the experiment notebook
    to load the spec triple in one call.
    """
    return {
        "C1": build_c1_spec(),
        "C2": build_c2_spec(),
        "C3": build_c3_spec(),
    }

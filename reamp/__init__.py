"""reamp - per-feature re-amplification analysis on Qwen3-0.6B-Base.

Submodules (rough phase ordering):

* ``reamp.model``             Qwen3-0.6B-Base loading via TransformerLens.
* ``reamp.inputs``            Curated prompt set + correctness filter.
* ``reamp.hooks``             ``run_with_cache`` wrapper + residual-decomposition check.
* ``reamp.metrics``           SCR / MCR / ACR / SRC / MRC / ARC per-layer metrics.
* ``reamp.clt``               Replacement-model wrapper around the BluelightAI CLT.
* ``reamp.clt_inspection``    Top-activating-example helpers for CLT features.
* ``reamp.feature_scores``    Feature-scoring pipeline (rising-window, slope, etc.).
* ``reamp.prompt_pairs``      Clean / corrupted ``PromptPair`` dataclasses + filters.
* ``reamp.prompt_templates``  C1 / C2 / C3 candidate-spec builders.
* ``reamp.patching``          Direct-effect activation patching (Phase 1).
* ``reamp.path_patching``     MLP-only path patching (Phase 2 stretch).
* ``reamp.plotting``          Phase 0a / 0b / 1 / 2 figure helpers.
"""

__version__ = "0.1.0"

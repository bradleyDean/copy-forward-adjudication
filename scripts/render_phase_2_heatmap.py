"""Re-run Phase 2 MLP-only path-patching sweep and render Figure 4.

Mirrors notebooks/experiments/phase_1/02_path_patching_extension.ipynb
Parts B-G, without W&B or Colab bootstrap.  Saves:
  - artifacts/phase_1/path_patching_results.pt   (intermediate; skipped if already present)
  - figures/phase_2/fig4_source_writer_heatmap.png

Run from the repo root:
    conda run -n reamp python scripts/render_phase_2_heatmap.py
"""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")

# Ensure we're at repo root
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

PLAN_CANDIDATES = ["C1", "C2"]
FREEZE_DOWNSTREAM_ATTN = False
PATH_PATCHING_PT = Path("artifacts/phase_1/path_patching_results.pt")
FIG_PATH = Path("figures/phase_2/fig4_source_writer_heatmap.png")
FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
PATH_PATCHING_PT.parent.mkdir(parents=True, exist_ok=True)

# Load Phase 1 manifests 
FINAL_WRITERS_JSON = Path("data/phase_1/final_writers.json")
assert FINAL_WRITERS_JSON.exists(), f"Missing {FINAL_WRITERS_JSON}"
with FINAL_WRITERS_JSON.open() as fh:
    final_writers = json.load(fh)

#  Build run plan 
from reamp.prompt_templates import build_all_specs  # noqa: E402

specs_by_id = build_all_specs()
plan: list[dict] = []
for cid in PLAN_CANDIDATES:
    rec = final_writers["candidates"][cid]
    writers = tuple(int(j) for j in rec["top_writer_layers"])
    sources = tuple(range(0, min(writers)))
    plan.append({
        "candidate_id": cid,
        "primary_category": rec["primary_category"],
        "primary_quality_score": float(rec["primary_quality_score"]),
        "writer_layers": writers,
        "source_layers": sources,
        "n_cells_per_pair": len(sources) * len(writers),
        "forwards_per_pair": len(sources) * len(writers) * 2 + 2,
    })
    print(
        f"  [{cid}] primary={rec['primary_category']!r} "
        f"writers={list(writers)} "
        f"sources=L{sources[0]}..L{sources[-1]} (n={len(sources)}) "
        f"cells_per_pair={len(sources)*len(writers)} "
        f"forwards_per_pair={len(sources)*len(writers)*2+2}"
    )

#  Compute (or load) path-patching results 
if PATH_PATCHING_PT.exists():
    print(f"\n[load] {PATH_PATCHING_PT} found, loading ...")
    payload = torch.load(PATH_PATCHING_PT, weights_only=False)
    pp_results = payload["results"]
    print(f"[load] candidates in file: {list(pp_results.keys())}")
else:
    print(f"\n[compute] {PATH_PATCHING_PT} not found - running sweep (needs GPU + model).")
    from reamp.model import MODEL_NAME, load_qwen3_base  # noqa: E402
    from reamp.path_patching import compute_path_patching_results  # noqa: E402
    from reamp.prompt_pairs import apply_correctness_filter, expand_to_pairs  # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[model] loading {MODEL_NAME} on {device} (bf16) ...")
    t0 = time.perf_counter()
    model = load_qwen3_base(device=str(device), dtype="bfloat16")
    print(f"[model] ready in {time.perf_counter()-t0:.1f}s  "
          f"n_layers={model.cfg.n_layers} d_model={model.cfg.d_model}")

    @torch.no_grad()
    def _decode_fn(prompt: str) -> tuple[int, str, bool]:
        tokens = model.to_tokens(prompt, prepend_bos=False)
        logits = model(tokens)[0, -1]
        tok_id = int(logits.argmax().item())
        tok_str = model.tokenizer.decode([tok_id])
        return tok_id, tok_str, True

    pp_results: dict[str, list] = {}
    pp_filter_reports: dict[str, dict] = {}
    pp_in_pool: dict[str, int] = {}
    t_run = time.perf_counter()

    for entry in plan:
        cid = entry["candidate_id"]
        spec = specs_by_id[cid]
        primary_cat = entry["primary_category"]
        srcs = entry["source_layers"]
        wris = entry["writer_layers"]

        pairs = expand_to_pairs(spec, primary_cat)
        survivors, report = apply_correctness_filter(pairs, decode_fn=_decode_fn)
        pp_in_pool[cid] = len(pairs)
        pp_filter_reports[cid] = report.to_dict()
        print(f"  [{cid}/{primary_cat}] pool={len(pairs)}  after_filter={report.n_out}")

        results = []
        for k, pair in enumerate(survivors):
            t_pair = time.perf_counter()
            results.append(
                compute_path_patching_results(
                    model,
                    pair,
                    source_layers=srcs,
                    writer_layers=wris,
                    target_position=-1,
                    freeze_downstream_attn=FREEZE_DOWNSTREAM_ATTN,
                )
            )
            print(f"    pair {k+1}/{len(survivors)} done in {time.perf_counter()-t_pair:.1f}s")
        pp_results[cid] = results

    elapsed = time.perf_counter() - t_run
    print(f"[compute] done in {elapsed:.1f}s")

    payload = {
        "model_name": MODEL_NAME,
        "dtype": "bfloat16",
        "freeze_downstream_attn": FREEZE_DOWNSTREAM_ATTN,
        "candidates_run": PLAN_CANDIDATES,
        "plan": plan,
        "in_pool_counts": pp_in_pool,
        "filter_reports": pp_filter_reports,
        "elapsed_s": elapsed,
        "results": pp_results,
    }
    torch.save(payload, PATH_PATCHING_PT)
    print(f"[save] wrote {PATH_PATCHING_PT}")

#  Render Figure 4 
from reamp.plotting import plot_source_writer_heatmap  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

candidate_meta = {
    cid: {
        "label": specs_by_id[cid].label,
        "primary_category": final_writers["candidates"][cid]["primary_category"],
        "quality_score": float(final_writers["candidates"][cid]["primary_quality_score"]),
    }
    for cid in PLAN_CANDIDATES
}

results_by_candidate = {
    cid: pp_results[cid] for cid in PLAN_CANDIDATES if pp_results.get(cid)
}

fig = plot_source_writer_heatmap(
    results_by_candidate,
    candidate_meta=candidate_meta,
    save_path=FIG_PATH,
)
plt.close(fig)
print(f"\n[fig] saved -> {FIG_PATH}")

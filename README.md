# Copy-Forward Adjudication

Per-feature MLP-to-MLP causal pipeline for adjudicating copy-forward vs. distributed re-amplification on Qwen3-0.6B-Base + the BluelightAI 20k cross-layer transcoder (CLT). Companion code for the writeup *"Does Cross-Layer Re-amplification Imply Copy-Forward? An MLP Output-Level Causal Pipeline for CLTs."*

The repo was developed against Google Colab with an L4 GPU. The four experiment notebooks (`notebooks/experiments/phase_*`) are the entry points. `reamp/` is the importable library and `scripts/` are CLI drivers used to (re)build cached artifacts. Local execution only confirmed end-to-end for Phase 0a. The CLT-using phases (0b, 1, 2) need substantially more VRAM than a typical laptop GPU has.

## Local setup (conda)

 Only validated on Linux + CUDA 12.1, Python 3.11. The `requirements.txt` pins a cu121 torch wheel; replace it if your driver is newer (see the comment at the top of `requirements.txt`).
 

```bash
conda create -n reamp python=3.11 -y
conda activate reamp
pip install -e .

# Phase 0b+ also need the BluelightAI-approved circuit-tracer fork.
# Install with --no-deps so it does not overwrite the TransformerLens fork:
bash scripts/install_circuit_tracer.sh
```

Phase 0a end-to-end runs in ~10 s on a 4060-class laptop GPU (bf16). Open `notebooks/experiments/phase_0a/01_macro_scan.ipynb` and run from Part B downward (Part A is Colab-only).

## Colab setup

**GPU:** pick **L4**, not T4. T4 ran out of memory loading the CLT in our experiments; L4's 22 GB headroom is comfortable for everything in this repo.

**Secrets** (Colab -> key icon in the left sidebar -> "Add new secret", with notebook access turned on):

- `GITHUB_TOKEN`: a fine-grained Personal Access Token with Contents:Read on this repo. Used by Part A's `git clone`.
- `WANDB_API_KEY`: your W&B API key. Each notebook opens a run under the `reamp-qwen3` project in Part B. Without this, `wandb.init` will prompt interactively, which Colab handles poorly.

Each notebook's Part A is two cells:

1. A code cell that clones the repo, runs `pip install -e .`, then force-upgrades numpy to `>=2.0,<3`. Colab's stack auto-installs numpy 1.x as a transitive dep of the cu121 torch wheel, but the BluelightAI TransformerLens fork (and other downstream code) needs numpy 2.x's ABI on Python 3.12. Running the upgrade inside an already-imported kernel does *not* take effect.
2. A markdown cell instructing you to use Runtime -> Restart session** (NOT Disconnect). This wipes the kernel without wiping the VM filesystem or installed packages, so when you skip Part A and start at Part B, the freshly-imported numpy 2.x is what loads.

Then just run Part B downward.

## Notebook order and inter-notebook artifacts

The four notebooks form a chain. Earlier outputs are inputs to later notebooks, and most expensive steps are checkpointed to `artifacts/` so re-runs can skip them.

`*.pt` artifacts are gitignored: they are too large for the repo and are designed to be regenerated. The `.json` / `.yaml` files in `data/` are tracked.

To start partway through the chain on Colab, manually upload the relevant cached artifacts to the cloned repo on the VM (Colab file browser -> right-click on `artifacts/` -> "Upload"

**Outputs.** All four notebooks log figures, tables, and metrics to W&B (durable, project `reamp-qwen3`); they also save the listed `.pt` files locally on the VM. 

## Repo layout

- `reamp/` - importable library: model loading, residual decomposition, metrics, CLT loading and inspection, prompt-pair construction, patching (single-layer + path), plotting.
- `scripts/` - CLI drivers (one per cached artifact + figure renderers).
- `notebooks/experiments/phase_{0a,0b,1}/` - the four experiment notebooks above.
- `data/` - tracked small inputs (`inputs.json`, `candidates.json`, `prompt_pairs.yaml`, `final_writers.json`).
- `write_up/` - the paper.

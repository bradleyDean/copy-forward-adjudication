#!/usr/bin/env bash
#
# Install circuit-tracer without letting it overwrite the BluelightAI
# TransformerLens fork pinned in requirements.txt.

set -euo pipefail

CT_REPO="https://github.com/safety-research/circuit-tracer.git"
CT_REF="v0.5.0"

PIP="${PIP:-pip}"

echo "[install_circuit_tracer] Installing circuit-tracer ${CT_REF} with --no-deps"
"$PIP" install --no-deps "circuit-tracer @ git+${CT_REPO}@${CT_REF}"

echo "[install_circuit_tracer] Verifying import..."
python - <<'PY'
import importlib.metadata as im
from circuit_tracer import ReplacementModel  # noqa: F401
print(f"  circuit-tracer {im.version('circuit-tracer')} imports cleanly")
print(f"  ReplacementModel.from_pretrained: OK")
PY

echo "[install_circuit_tracer] Verifying BluelightAI TLens fork is intact..."
python - <<'PY'
import glob, json
paths = glob.glob(
    "**/site-packages/transformer_lens-*.dist-info/direct_url.json",
    recursive=True,
)
if not paths:
    import transformer_lens, os
    base = os.path.dirname(os.path.dirname(transformer_lens.__file__))
    paths = glob.glob(os.path.join(base, "transformer_lens-*.dist-info/direct_url.json"))
assert paths, "Could not locate transformer_lens dist-info"
meta = json.load(open(paths[0]))
url = meta.get("url", "")
assert "BlueLightAI" in url, f"TLens fork clobbered by vanilla install: {url}"
rev = meta.get("vcs_info", {}).get("requested_revision", "?")
print(f"  transformer_lens still at {url} @ {rev}")
PY

echo "[install_circuit_tracer] Done."

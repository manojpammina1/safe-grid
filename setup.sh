#!/usr/bin/env bash
# Safe-Grid v2 setup (Linux / macOS)
#
#   ./setup.sh
#   PYTHON=/path/to/python3.11 ./setup.sh
#   ./setup.sh --legacy   # also install v1 TensorFlow notebook deps

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
LEGACY=false
if [[ "${1:-}" == "--legacy" ]]; then LEGACY=true; fi

PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
    for cand in python3.11 python3 python; do
        if command -v "$cand" >/dev/null 2>&1; then
            ver=$("$cand" --version 2>&1 | awk '{print $2}')
            if [[ "$ver" == 3.11* ]]; then PY="$cand"; break; fi
        fi
    done
fi
if [[ -z "$PY" ]]; then
    echo "ERROR: Python 3.11 not found."
    exit 1
fi

echo "Python: $(command -v "$PY") ($($PY --version 2>&1))"

if [[ ! -d "$VENV" ]]; then
    echo "Creating venv at $VENV ..."
    "$PY" -m venv "$VENV"
fi

VENV_PY="$VENV/bin/python"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel
"$VENV_PY" -m pip install -e ".[dev,tracking]"

if $LEGACY; then
    echo "Installing v1 notebook dependencies ..."
    "$VENV_PY" -m pip install "tensorflow>=2.15,<2.17" "tensorflow-privacy>=0.9" pyswarms shap python-docx
fi

"$VENV_PY" -m ipykernel install --user --name safe-grid --display-name "Safe-Grid (.venv)" 2>/dev/null || true

if [[ ! -f "$ROOT/.env" ]]; then
    cp "$ROOT/.env.example" "$ROOT/.env"
    echo "Created .env from .env.example — fill in your API keys."
fi

echo ""
echo "Setup complete."
echo "  source .venv/bin/activate"
echo "  make test"
echo "  make reproduce SEED=0"
echo "  make multiseed"

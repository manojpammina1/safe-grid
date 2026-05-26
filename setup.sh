#!/usr/bin/env bash
# One-click setup for Linux / macOS.
#
#   ./setup.sh                           # install + register kernel
#   PYTHON=/path/to/python3.11 ./setup.sh
#
# Creates .venv, installs requirements, registers a Jupyter kernel named
# "Safe-Grid (.venv)".

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"

# ---------------------------------------------------------------------------
# 1. Find Python 3.11
# ---------------------------------------------------------------------------
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
    for cand in python3.11 python3 python; do
        if command -v "$cand" >/dev/null 2>&1; then
            ver=$("$cand" --version 2>&1 | awk '{print $2}')
            if [[ "$ver" == 3.11* ]]; then
                PY="$cand"
                break
            fi
        fi
    done
fi
if [[ -z "$PY" ]]; then
    echo "ERROR: Python 3.11 not found."
    echo "Install it (e.g. 'pyenv install 3.11.9' or your distro package)"
    echo "or run: PYTHON=/path/to/python3.11 ./setup.sh"
    exit 1
fi

echo "Python interpreter: $(command -v $PY)  ($($PY --version 2>&1))"

# ---------------------------------------------------------------------------
# 2. Create / reuse venv
# ---------------------------------------------------------------------------
if [[ ! -d "$VENV" ]]; then
    echo
    echo "Creating venv at $VENV ..."
    "$PY" -m venv "$VENV"
else
    echo
    echo "Reusing existing venv at $VENV"
fi
VENV_PY="$VENV/bin/python"

# ---------------------------------------------------------------------------
# 3. Pip upgrade + main requirements
# ---------------------------------------------------------------------------
echo
echo "Upgrading pip, setuptools, wheel ..."
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

echo
echo "Installing main pipeline requirements ..."
echo "(This pulls in TensorFlow + tensorflow-privacy and may take 5-10 minutes.)"
"$VENV_PY" -m pip install -r "$ROOT/requirements.txt"

# ---------------------------------------------------------------------------
# 4. Register Jupyter kernel
# ---------------------------------------------------------------------------
echo
echo "Registering Jupyter kernel 'Safe-Grid (.venv)' ..."
"$VENV_PY" -m ipykernel install --user --name safe-grid --display-name "Safe-Grid (.venv)" >/dev/null

# ---------------------------------------------------------------------------
# 5. Summary
# ---------------------------------------------------------------------------
cat <<EOF

============================================
 Setup complete.
============================================

Activate the venv:
  source .venv/bin/activate

Launch the notebook:
  jupyter notebook final_update_feder.ipynb
  (or open it in VS Code / JupyterLab and pick the 'Safe-Grid (.venv)' kernel)

Run all cells top-to-bottom (Kernel > Restart Kernel > Restart and Run All Cells).
Total runtime ~60-90 minutes on CPU.

After the notebook finishes, populate the manuscript with real numbers:
  python _post_run_patch.py
  -> writes manuscript_v5_final.docx alongside manuscript_v4.docx

Datasets:
  Pre-aligned daily CSVs are bundled at data/aligned/.
  To regenerate them from raw sources, fetch the three CSVs into
  data/raw/ (see project README) and call:
    python -c "from dataset_alignment import align_all; align_all(overwrite=True)"
EOF

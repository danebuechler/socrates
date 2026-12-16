#!/usr/bin/env bash
# One-time setup on the training PC (Ubuntu, or Ubuntu under WSL2 on Windows).
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found. Install the NVIDIA driver first (on WSL2: install the normal Windows driver)." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

export PATH="$HOME/.local/bin:$PATH"
if command -v uv >/dev/null; then
  # uv brings its own Python, so no sudo or system Python packages are needed.
  # Python 3.13: Unsloth's recommended version (Ubuntu's newer system Python may not be supported).
  uv python install 3.13
  [ -d .venv ] || uv venv --python 3.13 .venv
  source .venv/bin/activate
  if ! uv pip install unsloth --torch-backend=auto; then
    echo "Unsloth failed to install; using plain transformers + peft instead (slower, more memory)."
    uv pip install torch --torch-backend=auto
    uv pip install -r requirements-fallback.txt
  fi
  uv pip install -r requirements.txt
else
  echo "Tip: install uv (https://docs.astral.sh/uv/) to skip the sudo step below."
  missing=()
  for p in python3-venv python3-dev git cmake build-essential; do
    dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p")
  done
  if [ ${#missing[@]} -gt 0 ]; then
    echo "Installing system packages: ${missing[*]}"
    sudo apt-get update && sudo apt-get install -y "${missing[@]}"
  fi
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -U pip wheel
  if ! pip install unsloth; then
    echo "Unsloth failed to install; using plain transformers + peft instead (slower, more memory)."
    pip install torch --index-url https://download.pytorch.org/whl/cu128
    pip install -r requirements-fallback.txt
  fi
  pip install -r requirements.txt
fi

python -m socrates doctor
echo
echo "Setup done. Next:  source .venv/bin/activate && python -m socrates prep"

#!/usr/bin/env bash
# Laptop setup (Ubuntu, CPU only): installs Ollama and loads the newest exported model.
# Usage: ./setup_laptop.sh /path/to/folder/with/gguf/and/Modelfile
set -euo pipefail
dir="${1:-exports}"

if ! command -v ollama >/dev/null; then
  curl -fsSL https://ollama.com/install.sh | sh
fi

cd "$dir"
if [ -f LATEST ]; then
  modelfile=$(sed -n 2p LATEST)
else
  modelfile=$(ls -t Modelfile-r* | head -1)
fi
echo "Creating model 'socrates' from $modelfile"
ollama create socrates -f "$modelfile"
echo
echo "Ready. Try:  ollama run socrates --verbose"
echo "(--verbose prints the speed in tokens per second after each answer)"

#!/bin/bash
# Upload an experiment's best checkpoint to the Hugging Face Hub.
# usage: ./push_to_hub.sh <experiment>   (needs `hf auth login` once)
set -euo pipefail
cd "$(dirname "$0")"
exp=${1:?usage: ./push_to_hub.sh <experiment>}
ckpt="checkpoints/$exp/nanoesm_best.pt"
[ -f "$ckpt" ] || { echo "no checkpoint at $ckpt"; exit 1; }
uvx --from huggingface_hub hf auth whoami >/dev/null 2>&1 || { echo "not logged in to Hugging Face, run: uvx --from huggingface_hub hf auth login"; exit 1; }
uvx --from huggingface_hub hf upload tremgan/nanoESM "$ckpt" "$exp/nanoesm_best.pt"

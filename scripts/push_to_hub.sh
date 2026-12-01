#!/bin/bash
# Upload an experiment's best checkpoint and TensorBoard logs to the Hugging Face Hub
# (the Hub renders tfevents files under the repo's "Training metrics" tab).
# usage: scripts/push_to_hub.sh <experiment> [name on hub, default: same]   (needs `hf auth login` once)
set -euo pipefail
cd "$(dirname "$0")/.."  # repo root
exp=${1:?usage: scripts/push_to_hub.sh <experiment> [name on hub]}
name=${2:-$exp}
ckpt="checkpoints/$exp/nanoesm_best.pt"
[ -f "$ckpt" ] || { echo "no checkpoint at $ckpt"; exit 1; }
uvx --from huggingface_hub hf auth whoami >/dev/null 2>&1 || { echo "not logged in to Hugging Face, run: uvx --from huggingface_hub hf auth login"; exit 1; }
uvx --from huggingface_hub hf upload tremgan/nanoESM "$ckpt" "$name/nanoesm_best.pt"
if [ -d "runs/$exp" ]; then uvx --from huggingface_hub hf upload tremgan/nanoESM "runs/$exp" "$name/runs"; fi

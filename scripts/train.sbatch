#!/bin/bash
#SBATCH --job-name=nanoesm
#SBATCH --account=dl
#SBATCH --gpus=5060ti:1          # recent torch wheels don't support the 1080ti (sm_61)
#SBATCH --time=01:00:00          # dl tag caps jobs at 60m
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
uv run python -u src/train.py "$@"   # usage (from repo root): sbatch -J <name> scripts/train.sbatch <name> [--flags]

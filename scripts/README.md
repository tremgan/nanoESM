# scripts

Run from the repo root.

| Script | What it does |
|---|---|
| `download_data.sh` | Downloads Swiss-Prot into `data/`. |
| `train.sbatch` | Slurm job for `src/train.py`: `sbatch -J <exp> scripts/train.sbatch <exp> [--flags]`. Reusing `<exp>` resumes; chain jobs with `--dependency=afterany:<jobid>` for the 60 min limit. |
| `push_to_hub.sh` | Uploads `checkpoints/<exp>/nanoesm_best.pt` and `runs/<exp>/` to the Hugging Face repo: `scripts/push_to_hub.sh <exp> [name on hub]`. |
| `plot_loss.py` | Plots val loss of one or more runs into one PNG: `uv run --with matplotlib --with tensorboard python scripts/plot_loss.py assets/loss.png "runs/<exp>:<label>" [...]`. |
| `sync_runs.sh` | Local only (gitignored): pulls the cluster's `runs/` every minute for TensorBoard. |

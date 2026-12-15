# scripts

Run from the repo root.

| Script | What it does |
|---|---|
| `download_data.sh` | Downloads Swiss-Prot into `data/`. |
| `uniref50_split.py` | Looks up each Swiss-Prot entry's UniRef50 cluster in UniProt's bulk ID-mapping table (streamed, cached in `data/uniref50.tsv`) and holds out whole clusters as val (`data/val_uniref50.txt`): `uv run python scripts/uniref50_split.py`. |
| `train.sbatch` | Slurm job for `src/train.py`: `sbatch -J <exp> scripts/train.sbatch <exp> [--flags]`. Reusing `<exp>` resumes; chain jobs with `--dependency=afterany:<jobid>` for the 60 min limit. |
| `push_to_hub.sh` | Uploads `checkpoints/<exp>/nanoesm_best.pt` and `runs/<exp>/` to the Hugging Face repo: `scripts/push_to_hub.sh <exp> [name on hub]`. |
| `plot_loss.py` | Plots val loss of one or more runs into one PNG: `uv run --with matplotlib --with tensorboard python scripts/plot_loss.py assets/loss.png "runs/<exp>:<label>" [...]`. |
| `plot_embeddings.py` | PCA and clustered cosine-similarity heatmap of a checkpoint's amino-acid embeddings: `uv run --with matplotlib --with scipy python scripts/plot_embeddings.py checkpoints/<exp>/nanoesm_best.pt assets/embeddings.png`. |
| `plot_protein.py` | RGB stripe of one protein's per-residue embeddings (PC1-3), plus the same colours on its AlphaFold Cα trace: `uv run --with matplotlib python scripts/plot_protein.py checkpoints/<exp>/nanoesm_best.pt EGFR_HUMAN assets/egfr.png [window]`. Takes a Swiss-Prot name/accession or a raw sequence; caches the AlphaFold model in `data/`. |
| `sync_runs.sh` | Local only (gitignored): pulls the cluster's `runs/` every minute for TensorBoard. |

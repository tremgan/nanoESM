# nanoESM

nanoESM is a small self-supervised transformer model trained by masking on protein sequences from swiss-prot, obviously inspired by the ESM family of models.

It can be used as a foundation model for downstream tasks, such as attribute predicition, variant scoring, etc.

## Data

Download Swiss-Prot (~90 MB) into the gitignored `data/` folder:

```bash
scripts/download_data.sh
```

The file stays gzipped and is read directly by `src/train.py`.

For a homology-aware split, hold out whole UniRef50 clusters (as ESM does), then train with `--val_ids data/val_uniref50.txt`:

```bash
uv run python scripts/uniref50_split.py
```

## Results

Masked-token cross-entropy on held-out Swiss-Prot, with whole UniRef50 clusters held out as val (as ESM does; 5788 sequences, of which the first 5120 are scored with fixed masks). The last column is the same model trained on a random 1% split, which leaks homologs into val.

| Model | Val loss | Perplexity | Random split |
|---|---|---|---|
| Amino-acid frequencies (best possible without context) | 2.710 | 15.0 | 2.713 |
| nanoESM d128-l4 (0.8M params) | 2.550 | 12.8 | 2.540 |
| nanoESM d192-l5 (2.2M params) | 2.453 | 11.6 | – |
| nanoESM d256-l6 (4.7M params) | **2.381** | **10.8** | 2.367 |

![loss curve](assets/loss.png)

All trained for 10k steps at 256 sequences per step on one RTX 5060 Ti, head dim 32: d128-l4 (lr 1e-3) in ~35 min, d192-l5 (lr 7e-4) in ~60 min, d256-l6 (lr 5e-4) in ~90 min. Holding out homologs costs only ~0.01 nats, so the models aren't relying on memorised near-copies. The frequency baseline is ~2.71 rather than ~2.89 because 10% of masked positions show the true residue.

The learned amino-acid embeddings of d256-l6 recover side-chain chemistry from sequence alone: hydrophobic vs polar along PC1, with aliphatic (I/V/L/M), aromatic (W/Y/F), small (S/T/A) and charged/amide (D/E/N/Q/K/R) residues grouped. The strongest pairs in the cosine similarities are I/V, F/Y, D/E, S/T and K/R.

![amino-acid embeddings](assets/embeddings.png)

Weights and training curves: https://huggingface.co/tremgan/nanoESM ([Training metrics](https://huggingface.co/tremgan/nanoESM/tensorboard))

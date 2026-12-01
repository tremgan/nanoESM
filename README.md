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

Masked-token cross-entropy on a random 1% held-out split of Swiss-Prot (fixed masks, 5120 val sequences).

| Model | Val loss | Perplexity |
|---|---|---|
| Amino-acid frequencies (best possible without context) | 2.713 | 15.1 |
| nanoESM d128-l4 (0.8M params) | 2.540 | 12.7 |
| nanoESM d256-l6 (4.7M params) | **2.367** | **10.7** |

![loss curve](assets/loss.png)

Both trained for 10k steps at 256 sequences per step on one RTX 5060 Ti: d128-l4 (4 layers, d_model 128, 4 heads, lr 1e-3) in ~35 min, d256-l6 (6 layers, d_model 256, 8 heads, lr 5e-4) in ~90 min. The frequency baseline is 2.713 rather than 2.889 because 10% of masked positions show the true residue. The random split leaks homologs between train and val, so these numbers are optimistic.

Weights: https://huggingface.co/tremgan/nanoESM

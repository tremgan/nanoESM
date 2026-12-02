# nanoESM

nanoESM is a small self-supervised transformer model trained by masking on protein sequences from [Swiss-Prot](https://www.expasy.org/resources/uniprotkb-swiss-prot), obviously inspired by the [ESM](https://github.com/facebookresearch/esm) family of models, specifically [ESM-2](https://doi.org/10.1126/science.ade2574).

It can be used as a foundation model for downstream tasks, such as attribute prediction, variant scoring, etc.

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

## Learned embeddings

The learned amino-acid embeddings of d256-l6 recover side-chain chemistry from sequence alone: PC1 separates hydrophobic from polar, and hierarchical clustering of the cosine similarities finds four families: aliphatic (M/L/I/V), aromatic (W/F/Y, with H and C), charged/amide (Q/K/R/N/D/E) and small (A/S/T/G/P).

![amino-acid embeddings](assets/embeddings.png)

## Pretrained weights

Weights and training curves: https://huggingface.co/tremgan/nanoESM ([Training metrics](https://huggingface.co/tremgan/nanoESM/tensorboard))

```python
# from a clone of the GitHub repo, with src/ on the path (uv run --with huggingface_hub python)
import torch
from huggingface_hub import hf_hub_download
from model import nanoESM, nanoESMConfig, ProteinTokenizer

ckpt = torch.load(hf_hub_download("tremgan/nanoESM", "d256-l6-ur50/nanoesm_best.pt"), map_location="cpu")  # or d128-l4-ur50, d192-l5-ur50
model = nanoESM(nanoESMConfig(**ckpt["model_cfg"]))
model.load_state_dict(ckpt["model"])
logits = model(ProteinTokenizer().encode(["MKTAYIAKQRQISFVKSHFSRQ"]))
```

## Training

Download Swiss-Prot (~90 MB) into the gitignored `data/` folder:

```bash
scripts/download_data.sh
```

The file stays gzipped and is read directly by `src/train.py`.

For a homology-aware split, hold out whole UniRef50 clusters (as ESM does), then train with `--val_ids data/val_uniref50.txt`:

```bash
uv run python scripts/uniref50_split.py
uv run python src/train.py d256-l6-ur50 --val_ids data/val_uniref50.txt
```

Every config field is a flag (`--help` lists them); reusing an experiment name resumes it. See [scripts/](scripts/) for the Slurm job, Hugging Face upload and plots.

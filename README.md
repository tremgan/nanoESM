# nanoESM

nanoESM is a small self-supervised transformer model trained by masking on protein sequences from [Swiss-Prot](https://www.expasy.org/resources/uniprotkb-swiss-prot), obviously inspired by the [ESM](https://github.com/facebookresearch/esm) family of models, specifically [ESM-2](https://doi.org/10.1126/science.ade2574).

It can be used as a foundation model for downstream tasks, such as attribute prediction, variant scoring, etc.

## Results

Masked-token cross-entropy on held-out Swiss-Prot, with whole UniRef50 clusters held out as val (as ESM does; 5788 sequences, of which the first 5120 are scored with fixed masks).

| Model | Val loss | Perplexity |
|---|---|---|
| Amino-acid frequencies (best possible without context) | 2.710 | 15.0 |
| nanoESM d128-l4 (0.8M params) | 2.550 | 12.8 |
| nanoESM d192-l5 (2.2M params) | 2.453 | 11.6 |
| nanoESM d256-l6 (4.7M params) | **2.381** | **10.8** |

![loss curve](assets/loss.png)

All trained for 10k steps at 256 sequences per step on one RTX 5060 Ti, head dim 32: d128-l4 (lr 1e-3) in ~35 min, d192-l5 (lr 7e-4) in ~60 min, d256-l6 (lr 5e-4) in ~90 min. The frequency baseline is ~2.71 rather than ~2.89 because 10% of masked positions show the true residue.

## Learned embeddings

The learned amino-acid embeddings of d256-l6 recover side-chain chemistry from sequence alone: PC1 separates hydrophobic from polar, and hierarchical clustering of the cosine similarities finds four families: aliphatic (M/L/I/V), aromatic (W/F/Y, with H and C), charged/amide (Q/K/R/N/D/E) and small (A/S/T/G/P).

![amino-acid embeddings](assets/embeddings.png)

## Embedding a protein

The same trick applied along a single sequence: take the per-residue hidden states of d256-l6, smooth them over a 15-residue window (raw per-residue PCs track amino-acid identity and come out as a barcode), and map PC1, PC2 and PC3 to red, green and blue. A change of colour is a change of context. Painting those colours onto the AlphaFold model shows where they land in the fold.

![EGFR embedding](assets/egfr.png)

EGFR (P00533) sits in the held-out UniRef50 val set, so the model never saw it or any of its cluster. The signal peptide and the transmembrane helix come out as the same cyan: two hydrophobic helices, 620 residues apart, given one signature. The ectodomain is warm orange, the kinase domain dark red, the C-terminal tail purple.

Two caveats. At 1210 residues EGFR is well past the 512 the model was ever trained on, so everything right of that mark is RoPE extrapolation; read the kinase and tail colours as suggestive, though their staying coherent blocks at all is mild evidence the extrapolation holds up. And the colours mark compositional shifts, not domain calls, so the annotated boundaries are a reference to compare against, not something the model predicted.

```bash
uv run --with matplotlib python scripts/plot_protein.py checkpoints/d256-l6-ur50/nanoesm_best.pt EGFR_HUMAN assets/egfr.png
```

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
print(logits.shape)  # torch.Size([1, 24, 25]): batch, <cls> + 22 residues + <eos>, vocab
print(logits[0, 1, 5:10])  # first residue's logits for A, C, D, E, F: tensor([ 1.5751, -1.5878,  0.9304,  0.8295,  0.4641])
```

## Finetuning

Clone the repo, `uv sync`, load a checkpoint as above, and put your own head on `model.embed(tokens)` (final hidden states, batch × length × d_model). For example, a per-sequence classifier on mean-pooled residues:

```python
import torch.nn as nn

pad = tokens != 0  # <pad> is id 0 (SpecialToken.PAD)
head = nn.Linear(model.config.d_model, n_classes)

h = model.embed(tokens)                                   # (B, L, d_model)
pooled = (h * pad[..., None]).sum(1) / pad.sum(1, keepdim=True)  # mean over real tokens (includes <cls>/<eos>)
loss = nn.functional.cross_entropy(head(pooled), labels)
```

Train `head` alone (freeze the model with `model.requires_grad_(False)`) or the whole model with a small learning rate. For per-residue tasks, apply the head to `h` directly.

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

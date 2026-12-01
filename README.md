# nanoESM

nanoESM is a small self-supervised transformer model trained by masking on protein sequences from swiss-prot, obviously inspired by the ESM family of models.

It can be used as a foundation model for downstream tasks, such as attribute predicition, variant scoring, etc.

## Data

Download Swiss-Prot (~90 MB) into the gitignored `data/` folder:

```bash
mkdir -p data
curl -L -o data/uniprot_sprot.fasta.gz https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz
```

The file stays gzipped and is read directly by `src/train.py`.

## Results

Masked-token cross-entropy on a random 1% held-out split of Swiss-Prot (fixed masks, 5120 val sequences).

| Model | Val loss | Perplexity |
|---|---|---|
| Amino-acid frequencies (best possible without context) | 2.713 | 15.1 |
| nanoESM (0.8M params) | **2.540** | **12.7** |

![loss curve](assets/loss.png)

The model has 4 layers, d_model 128 and 4 heads, trained for 10k steps at 256 sequences per step (~35 min on one RTX 5060 Ti). The frequency baseline is 2.713 rather than 2.889 because 10% of masked positions show the true residue. The random split leaks homologs between train and val, so these numbers are optimistic.

Weights: https://huggingface.co/tremgan/nanoESM

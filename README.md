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

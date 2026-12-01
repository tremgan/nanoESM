#!/bin/bash
# Download Swiss-Prot (~90 MB) into data/; train.py reads the .gz directly.
set -euo pipefail
cd "$(dirname "$0")/.."  # repo root
mkdir -p data
curl -fL -o data/uniprot_sprot.fasta.gz https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz

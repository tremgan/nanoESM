# Homology-aware val split by UniRef50 cluster (the convention ESM uses): whole clusters are held out.
# Cluster membership comes from UniProt's bulk ID-mapping table (streamed, filtered to Swiss-Prot,
# cached in data/uniref50.tsv), so nothing depends on the ID-mapping API's job queue.
# usage: uv run python scripts/uniref50_split.py   (writes data/val_uniref50.txt)
import gzip, random, sys, urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from train import TrainingConfig, read_records  # same canonical-aa filter as training

# same release directory as scripts/download_data.sh; col 1 = accession, col 10 = UniRef50 cluster
URL = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/idmapping/idmapping_selected.tab.gz"
VAL_FRAC, SEED = 0.01, 0
MAX_VAL_CLUSTER = 1000  # never hold out a giant family, it would dominate val
CACHE, OUT = ROOT / "data/uniref50.tsv", ROOT / "data/val_uniref50.txt"


def map_to_uniref50(accs):
    """Stream the 6 GB table, keep our accessions; stops early once all are found (Swiss-Prot rows come first)."""
    todo, rows = set(accs), []
    with urllib.request.urlopen(URL) as r, gzip.open(r, "rt") as f:
        stamp = r.headers.get("Last-Modified")
        for line in f:
            cols = line.split("\t")
            if cols[0] in todo:
                todo.discard(cols[0]); rows.append(f"{cols[0]}\t{cols[9]}")
                if len(rows) % 100_000 == 0:
                    print(f"found {len(rows)}/{len(accs)}", flush=True)
                if not todo:
                    break
    CACHE.write_text(f"# idmapping_selected.tab.gz, Last-Modified {stamp}\n" + "\n".join(rows) + "\n")


records = read_records(TrainingConfig().data_path)
acc = {i: (i.split("|")[1] if i.count("|") >= 2 else i) for i, _ in records}  # sp|ACC|NAME -> ACC
if not CACHE.exists():
    map_to_uniref50(list(acc.values()))
lines = CACHE.read_text().splitlines()
cluster_of = {a: c for a, c in (line.split("\t") for line in lines[1:]) if c}  # empty = no UniRef50 entry

clusters = defaultdict(list)
for i, a in acc.items():
    clusters[cluster_of.get(a, f"unmapped_{a}")].append(i)  # an unmapped entry is its own cluster
reps = sorted(clusters)
random.Random(SEED).shuffle(reps)
val, n_val_clusters = [], 0
for rep in reps:
    if len(val) >= VAL_FRAC * len(records):
        break
    if len(clusters[rep]) <= MAX_VAL_CLUSTER:
        val += clusters[rep]; n_val_clusters += 1
OUT.write_text("\n".join(sorted(val)) + "\n")

print(f"{lines[0][2:]}: {len(records)} sequences in {len(clusters)} UniRef50 clusters "
      f"({len(acc) - sum(a in cluster_of for a in acc.values())} unmapped, largest {max(map(len, clusters.values()))})")
print(f"val: {len(val)} sequences from {n_val_clusters} clusters -> {OUT.relative_to(ROOT)}")

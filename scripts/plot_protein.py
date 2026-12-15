# A protein's per-residue embeddings as an RGB stripe: PC1, PC2, PC3 mapped to red, green, blue, so a change of colour is a change of context.
# Embeddings are smoothed over a window first; raw per-residue PCs track amino-acid identity and come out as a barcode.
# With a Swiss-Prot lookup it also paints the same colours onto the AlphaFold CA trace (cached in the gitignored data/).
# usage: uv run --with matplotlib python scripts/plot_protein.py checkpoints/<exp>/nanoesm_best.pt EGFR_HUMAN assets/egfr.png [window]
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import gzip, urllib.request, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from torch.nn import functional as F
from Bio import SeqIO
from model import ProteinTokenizer, nanoESM, nanoESMConfig
ROOT = Path(__file__).resolve().parent.parent
ckpt_path, query, out = sys.argv[1], sys.argv[2], sys.argv[3]
window = int(sys.argv[4]) if len(sys.argv) > 4 else 15  # odd, in residues
# query is either a raw sequence or a Swiss-Prot name/accession to look up in the gzipped FASTA
if set(query).issubset(set(ProteinTokenizer.CANONICAL_AAS)):
    name, acc, seq = "query", None, query
else:
    hits = [r for r in SeqIO.parse(gzip.open(ROOT / "data/uniprot_sprot.fasta.gz", "rt"), "fasta") if query in r.id]
    assert len(hits) == 1, f"{query} matched {len(hits)} records"
    _, acc, name = hits[0].id.split("|"); seq = str(hits[0].seq)

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
model = nanoESM(nanoESMConfig(**ckpt["model_cfg"])); model.load_state_dict(ckpt["model"]); model.eval()
tok = ProteinTokenizer()
with torch.no_grad():
    h = model.embed(tok.encode([seq]))[0, 1:-1].float()  # (L, d_model), <cls>/<eos> dropped
L = len(seq)

h = F.avg_pool1d(h.T[None], window, stride=1, padding=window // 2)[0].T  # moving average: drops residue-identity flicker, keeps local context
h = h - h.mean(0)
U, S, Vh = torch.linalg.svd(h, full_matrices=False)  # exact PCA, as in plot_embeddings.py
P = h @ Vh[:3].T
var = (S**2 / (h**2).sum()).tolist()
lo, hi = P.quantile(0.02, dim=0), P.quantile(0.98, dim=0)  # percentiles, not min/max: one outlier residue would flatten the whole stripe
rgb = ((P - lo) / (hi - lo)).clamp(0, 1).numpy()

# AlphaFold CA trace, numbered against the same UniProt sequence
xyz = None
if acc:
    pdb = ROOT / f"data/AF-{acc}-F1.pdb"
    if not pdb.exists():
        req = urllib.request.Request(f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v6.pdb", headers={"User-Agent": "nanoESM"})
        pdb.write_bytes(urllib.request.urlopen(req).read())
    ca = {int(l[22:26]): (float(l[30:38]), float(l[38:46]), float(l[46:54]))
          for l in pdb.read_text().splitlines() if l.startswith("ATOM") and l[12:16].strip() == "CA"}
    assert set(ca) == set(range(1, L + 1)), "AlphaFold model does not cover the Swiss-Prot sequence 1:1"
    xyz = np.array([ca[i] for i in range(1, L + 1)])

plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": "#cccccc", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#333333", "ytick.major.size": 0})
fig = plt.figure(figsize=(10, 4.6), dpi=200)
gs = fig.add_gridspec(2, 2, height_ratios=[1, 2.6], top=0.88, bottom=0.04, left=0.04, right=0.99, hspace=0.1, wspace=0.0)
ax = fig.add_subplot(gs[0, :])
ax.imshow(rgb[None], aspect="auto", extent=(0.5, L + 0.5, 0, 1), interpolation="nearest")
ax.set_yticks([]); ax.set_xlabel("residue"); ax.spines[:].set_visible(False)
ax.set_title(f"{name}: per-residue embeddings smoothed over {window} residues, PC1-3 as RGB "
             f"({sum(var[:3]):.0%} of variance)", fontsize=8, color="#333333", pad=12)

# UniProt P00533 landmarks; any other protein just gets the bare stripe
if name == "EGFR_HUMAN":
    for start, end, label in [(1, 24, "signal"), (646, 668, "TM"), (712, 979, "kinase")]:
        for x in (start, end):
            ax.axvline(x, color="white", lw=0.9, ls=(0, (2, 2)))
        ax.annotate(label, ((start + end) / 2, 1), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color="#333333")
if L > nanoESMConfig().max_len:  # RoPE beyond the longest sequence ever trained on is extrapolation
    ax.annotate("", (nanoESMConfig().max_len, 0), xytext=(0, -26), textcoords="offset points", arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.8))
    ax.annotate(f"trained length ({nanoESMConfig().max_len}) → extrapolated", (nanoESMConfig().max_len, 0), xytext=(4, -30),
                textcoords="offset points", ha="left", va="center", fontsize=7, color="#999999")

if xyz is not None:
    segs = np.stack([xyz[:-1], xyz[1:]], axis=1)
    span = (xyz.max(0) - xyz.min(0)).max() / 2; mid = (xyz.max(0) + xyz.min(0)) / 2
    for col, azim in enumerate((-60, 30)):
        ax3 = fig.add_subplot(gs[1, col], projection="3d")
        ax3.add_collection3d(Line3DCollection(segs, colors=rgb[:-1], linewidths=1.2))
        ax3.set(xlim=(mid[0] - span, mid[0] + span), ylim=(mid[1] - span, mid[1] + span), zlim=(mid[2] - span, mid[2] + span))
        ax3.view_init(elev=18, azim=azim); ax3.set_axis_off()
        ax3.set_box_aspect((1, 1, 1), zoom=1.55)  # 3D axes reserve a lot of padding; zoom fills it, clipping only the disordered tail
    fig.text(0.5, 0.015, f"AlphaFold AF-{acc}-F1 Cα trace, same colours", ha="center", fontsize=7, color="#999999")
fig.savefig(out, facecolor="white")

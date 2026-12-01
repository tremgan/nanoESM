# PCA of the learned amino-acid embeddings, colored by side-chain chemistry.
# usage: uv run --with matplotlib python scripts/plot_embeddings.py checkpoints/<exp>/nanoesm_best.pt assets/embeddings.png
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from model import ProteinTokenizer
ckpt = sys.argv[1]; out = sys.argv[2]
sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
tok = ProteinTokenizer(); aas = tok.CANONICAL_AAS
E = sd["tok_emb.weight"][[tok.token2id[a] for a in aas]].float()
E = E / E.norm(dim=1, keepdim=True)  # cosine geometry: rare tokens (W, C) have longer vectors that would dominate
E = E - E.mean(0); U, S, Vh = torch.linalg.svd(E, full_matrices=False); P = E @ Vh[:2].T  # exact PCA (pca_lowrank is randomized)
var = (S**2 / (E**2).sum()).tolist()
groups = {"hydrophobic": "AVLIM", "aromatic": "FWY", "polar": "STNQ", "positive": "KRH", "negative": "DE", "special": "GPC"}
colors = ["#4477AA", "#CCBB44", "#228833", "#EE6677", "#AA3377", "#66CCEE"]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": "#cccccc", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#333333", "xtick.major.size": 0, "ytick.major.size": 0})
fig, ax = plt.subplots(figsize=(4.5, 4), dpi=200)
for (g, members), c in zip(groups.items(), colors):
    idx = [aas.index(a) for a in members]
    ax.scatter(P[idx, 0], P[idx, 1], s=60, color=c, edgecolor="white", lw=1.5, label=g, zorder=3)
    for i in idx: ax.annotate(aas[i], (P[i, 0], P[i, 1]), xytext=(5, 4), textcoords="offset points", fontsize=8, color="#333333")
ax.set_xlabel(f"PC1 ({var[0]:.0%} of variance)"); ax.set_ylabel(f"PC2 ({var[1]:.0%})")
ax.grid(color="#e0e0e0", lw=0.6); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="best")
fig.tight_layout(); fig.savefig(out, facecolor="white")

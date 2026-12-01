# Learned amino-acid embeddings: PCA colored by side-chain chemistry, and cosine similarity ordered by group.
# usage: uv run --with matplotlib python scripts/plot_embeddings.py checkpoints/<exp>/nanoesm_best.pt assets/embeddings.png
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from model import ProteinTokenizer
ckpt = sys.argv[1]; out = sys.argv[2]
sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
tok = ProteinTokenizer(); aas = tok.CANONICAL_AAS
E = sd["tok_emb.weight"][[tok.token2id[a] for a in aas]].float()
E = E / E.norm(dim=1, keepdim=True); sim = E @ E.T  # cosine geometry: rare tokens (W, C) have longer vectors that would dominate
E = E - E.mean(0); U, S, Vh = torch.linalg.svd(E, full_matrices=False); P = E @ Vh[:2].T  # exact PCA (pca_lowrank is randomized)
var = (S**2 / (E**2).sum()).tolist()
groups = {"hydrophobic": "AVLIM", "aromatic": "FWY", "polar": "STNQ", "positive": "KRH", "negative": "DE", "special": "GPC"}
colors = ["#4477AA", "#CCBB44", "#228833", "#EE6677", "#AA3377", "#66CCEE"]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": "#cccccc", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#333333", "xtick.major.size": 0, "ytick.major.size": 0})
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 4), dpi=200)
for (g, members), c in zip(groups.items(), colors):
    idx = [aas.index(a) for a in members]
    ax.scatter(P[idx, 0], P[idx, 1], s=60, color=c, edgecolor="white", lw=1.5, label=g, zorder=3)
    for i in idx: ax.annotate(aas[i], (P[i, 0], P[i, 1]), xytext=(5, 4), textcoords="offset points", fontsize=8, color="#333333")
ax.set_xlabel(f"PC1 ({var[0]:.0%} of variance)"); ax.set_ylabel(f"PC2 ({var[1]:.0%})")
ax.grid(color="#e0e0e0", lw=0.6); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="best")
order = [aas.index(a) for a in "".join(groups.values())]
M = sim[order][:, order].clone(); M.fill_diagonal_(float("nan"))  # self-similarity is 1, would wash out the scale
lim = M.nan_to_num(0).abs().max().item()
im = ax2.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
ticks = [aas[i] for i in order]
ax2.set_xticks(range(20), ticks); ax2.set_yticks(range(20), ticks); ax2.tick_params(labelsize=7)
for b in torch.tensor([len(m) for m in groups.values()]).cumsum(0)[:-1].tolist():
    ax2.axhline(b - 0.5, color="white", lw=1.5); ax2.axvline(b - 0.5, color="white", lw=1.5)
ax2.spines[:].set_visible(False)
fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="cosine similarity").outline.set_visible(False)
fig.tight_layout(); fig.savefig(out, facecolor="white")

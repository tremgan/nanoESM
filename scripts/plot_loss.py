# TensorBoard-style loss plot: train and val on one chart, raw values, TB run colors.
# usage: uv run --with matplotlib --with tensorboard python scripts/plot_loss.py runs/<exp> assets/loss.png "<title>"
import glob, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
COLORS, BASELINE = {"train/loss": "#0077bb", "val/loss": "#ee3377"}, 2.713

series = {t: {} for t in COLORS}
for f in sorted(glob.glob(f"{run}/events.*")):  # resumed jobs write separate files; later steps overwrite
    ea = EventAccumulator(f); ea.Reload()
    for tag, d in series.items():
        if tag in ea.Tags()["scalars"]:  # a resume that only logs config has no scalars
            d.update({s.step: s.value for s in ea.Scalars(tag)})

plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": "#cccccc",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#333333",
                     "xtick.major.size": 0, "ytick.major.size": 0})
fig, ax = plt.subplots(figsize=(5.5, 3), dpi=200)
for tag, d in series.items():
    steps = sorted(d)
    ax.plot(steps, [d[s] for s in steps], color=COLORS[tag], lw=1.5, label=tag.split("/")[0])
ax.axhline(BASELINE, color="#999999", ls=(0, (4, 3)), lw=0.8)
ax.text(max(series["val/loss"]), BASELINE + 0.006, "aa-frequency baseline", color="#666666", ha="right", va="bottom", fontsize=7)
ax.set_xlabel("step"); ax.set_ylabel("masked-token cross-entropy (nats)")
ax.set_title(title, loc="left", fontsize=9, color="#333333")
ax.grid(color="#e0e0e0", lw=0.6); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(2.5, 2.85)
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))
ax.legend(frameon=False, loc="upper center")
fig.tight_layout(); fig.savefig(out, facecolor="white")

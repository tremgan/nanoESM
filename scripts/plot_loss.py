# TensorBoard-style val-loss plot, one line per run (train tracks val closely, so it's left out).
# usage: uv run --with matplotlib --with tensorboard python scripts/plot_loss.py assets/loss.png runs/<exp>:<label> [runs/<exp>:<label> ...]
import glob, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

out, runs = sys.argv[1], [a.split(":", 1) for a in sys.argv[2:]]
COLORS, BASELINE = ["#0077bb", "#ee3377", "#009988", "#ee7733"], 2.710  # TensorBoard run colors, fixed order


def val_loss(run):
    d = {}
    for f in sorted(glob.glob(f"{run}/events.*")):  # resumed jobs write separate files; later steps overwrite
        ea = EventAccumulator(f); ea.Reload()
        if "val/loss" in ea.Tags()["scalars"]:  # a resume that only logs config has no scalars
            d.update({s.step: s.value for s in ea.Scalars("val/loss")})
    steps = sorted(d)
    return steps, [d[s] for s in steps]


plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": "#cccccc",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#333333",
                     "xtick.major.size": 0, "ytick.major.size": 0})
fig, ax = plt.subplots(figsize=(5.5, 3), dpi=200)
for (run, label), color in zip(runs, COLORS):
    steps, ys = val_loss(run)
    ema, smooth = 0.0, []
    for i, y in enumerate(ys):  # TensorBoard's debiased EMA smoothing, weight 0.8
        ema = 0.8 * ema + 0.2 * y
        smooth.append(ema / (1 - 0.8 ** (i + 1)))
    ax.plot(steps, smooth, color=color, lw=1.5, label=label)
ax.axhline(BASELINE, color="#999999", ls=(0, (4, 3)), lw=0.8)
ax.text(ax.get_xlim()[1], BASELINE + 0.006, "aa-frequency baseline", color="#666666", ha="right", va="bottom", fontsize=7)
ax.set_xlabel("step"); ax.set_ylabel("val masked-token cross-entropy (nats)")
ax.grid(color="#e0e0e0", lw=0.6); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(2.3, 2.85)
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))
ax.legend(frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(out, facecolor="white")

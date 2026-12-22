"""Part 3 plots from results/{1node,2node}/bench.txt and the training logs.

Usage: python3 results/plot.py   (from lab5/; needs matplotlib)
Writes results/plots/*.png
"""
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "plots")
os.makedirs(OUT, exist_ok=True)

# Fixed categorical order: each series keeps its color in every figure.
COLORS = {
    "PENNY ring": "#257de0",
    "PENNY tree": "#f47230",
    "NCCL match": "#00b894",
    "NCCL tuned": "#f2a600",
    "MPI": "#ee7fac",
}
SETUPS = {
    "1node": "One node: 2× RTX A6000 (PCIe)",
    "2node": "Two nodes: 2× H100 each, 100 Gb/s Ethernet",
}
TEXT = "#333333"
GRID = "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "lines.linewidth": 2, "legend.frameon": False,
})


def load_bench(path):
    """data[(impl, algo, channels, mapnode)][count] = (avg_ms, busbw)"""
    data = defaultdict(dict)
    mapnode = False
    for line in open(path):
        if line.startswith("###"):
            mapnode = "map-by" in line
        if not line.startswith("BENCH impl"):
            continue
        f = dict(kv.split("=") for kv in line.split()[1:])
        key = (f["impl"], int(f["algo"]), int(f["channels"]), mapnode)
        data[key][int(f["count"])] = (float(f["avg_ms"]), float(f["busbw"]))
    return data


def series(data, ch):
    return {
        "PENNY ring": data[("penny", 0, ch, False)],
        "PENNY tree": data[("penny", 1, ch, False)],
        "NCCL match": data[("nccl-match", 0, ch, False)],
        "NCCL tuned": data[("nccl-tuned", 0, 2, False)],
        "MPI": data[("mpi-host", 0, 2, False)],
    }


def fmt_bytes(b):
    for unit in ("B", "KB", "MB"):
        if b < 1024:
            return f"{b:g} {unit}"
        b /= 1024
    return f"{b:g} GB"


bench = {t: load_bench(os.path.join(HERE, t, "bench.txt")) for t in SETUPS}

# 1) bus bandwidth vs message size, 16 channels
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (tag, title) in zip(axes, SETUPS.items()):
    for name, pts in series(bench[tag], 16).items():
        xs = sorted(c for c in pts if c >= 16)
        ax.plot([4 * c for c in xs], [pts[c][1] for c in xs], color=COLORS[name],
                marker="o", markersize=4, label=name)
    ax.set_xscale("log", base=2)
    ticks = [64, 1024, 16384, 262144, 4 << 20, 128 << 20]
    ax.set_xticks(ticks, [fmt_bytes(t) for t in ticks])
    for size in (1 << 20, 25 << 20):  # DDP bucket sizes
        ax.axvline(size * 1.0, color="#999999", linewidth=0.8, linestyle=":")
    ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    ax.set_xlabel("buffer size (float32)")
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("bus bandwidth (GB/s)")
axes[0].legend(loc="upper left")
fig.suptitle("All-reduce bus bandwidth vs size (PENNY and NCCL match at 16 channels; "
             "dotted: 1 MB and 25 MB buckets)", fontsize=11, x=0.01, ha="left", color=TEXT)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "busbw_vs_size.png"), dpi=150)

# 2) bus bandwidth at 128 MB vs channel count
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
chans = [1, 2, 4, 8, 16]
big = 33554432
for ax, (tag, title) in zip(axes, SETUPS.items()):
    d = bench[tag]
    for name, key in (("PENNY ring", ("penny", 0)), ("PENNY tree", ("penny", 1)),
                      ("NCCL match", ("nccl-match", 0))):
        ax.plot(chans, [d[(key[0], key[1], c, False)][big][1] for c in chans],
                color=COLORS[name], marker="o", markersize=5, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks(chans, [str(c) for c in chans])
    ax.set_xlabel("channels")
    ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("bus bandwidth at 128 MB (GB/s)")
axes[0].legend(loc="lower right")
fig.suptitle("Scaling with the number of channels (128 MB float32)", fontsize=11,
             x=0.01, ha="left", color=TEXT)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "busbw_vs_channels.png"), dpi=150)


# 3) loss curves
def load_log(path):
    xs, ys = [], []
    for line in open(path):
        p = line.split()
        if len(p) >= 2 and re.fullmatch(r"\d+", p[0]):
            xs.append(int(p[0]))
            ys.append(float(p[1]))
    return xs, ys


LOSS = {"nccl": ("--comm nccl", "#257de0", "-"),
        "nccl-hook": ("--comm nccl-hook", "#f47230", "--"),
        "penny": ("--comm penny", "#00b894", "-")}
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (tag, title) in zip(axes, SETUPS.items()):
    for name, (label, color, style) in LOSS.items():
        xs, ys = load_log(os.path.join(HERE, tag, f"{name}.log"))
        ax.plot(xs, ys, color=color, linestyle=style, linewidth=1.5, label=label)
    ax.set_xlabel("step")
    ax.set_title(title + (" (2 ranks)" if tag == "1node" else " (4 ranks)"),
                 fontsize=10, loc="left", color=TEXT)
axes[0].set_ylabel("training loss")
axes[0].legend(loc="upper right")
fig.suptitle("ResNet-18 training loss, 200 steps", fontsize=11, x=0.01, ha="left", color=TEXT)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "loss_curves.png"), dpi=150)
print("wrote", sorted(os.listdir(OUT)))

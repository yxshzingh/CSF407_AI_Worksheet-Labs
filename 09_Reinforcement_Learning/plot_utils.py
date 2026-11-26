"""Shared plotting helpers."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from warehouse_env import OBSTACLES, N


def moving_avg(x, w):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(w) / w, mode="valid")


def draw_grid(ax, title=""):
    ax.set_xlim(-0.5, N - 0.5); ax.set_ylim(N - 0.5, -0.5); ax.set_aspect("equal")
    for r in range(N):
        for c in range(N):
            fc = "#555" if (r, c) in OBSTACLES else "white"
            ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fc=fc, ec="k", lw=.8))
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xlabel("column"); ax.set_ylabel("row"); ax.set_title(title, fontsize=10)


def plot_path(ax, path, color, label, offset=0.0, time_labels=False):
    ys = [p[0] + offset for p in path]; xs = [p[1] + offset for p in path]
    ax.plot(xs, ys, "-o", color=color, label=label, ms=5, lw=1.8, alpha=.85)
    ax.plot(xs[0], ys[0], "s", color=color, ms=11, mfc="none", mew=2)
    if time_labels:
        for t, (x, y) in enumerate(zip(xs, ys)):
            if t > 0 and path[t] == path[t - 1]:
                continue            # robot waited: keep only the first label of the stay
            ax.annotate(str(t), (x, y), textcoords="offset points",
                        xytext=(6 * (1 if offset >= 0 else -1) + 2, -6), fontsize=8, color=color)

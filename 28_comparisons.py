"""Report plots for the matched selection, mesh and delivery tests."""

from config import OUT
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from matplotlib.patches import Rectangle

p = OUT / "comparison"
ink, blue, sea, rust, grey, grid = "#10324e", "#1065a7", "#007d73", "#b84518", "#4d6275", "#d7e2e9"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11.2,
        "text.color": ink,
        "axes.labelcolor": ink,
        "ytick.color": grey,
        "xtick.color": grey,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "axes.titlesize": 13.1,
        "axes.titlepad": 12,
    }
)


def frame(ax, title):
    ax.set_title(title, loc="left")
    ax.tick_params(length=0, pad=5)
    ax.spines[["bottom", "left"]].set_color(grid)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=grid, lw=0.7)


def save(fig, name):
    fig.savefig(
        p / (name + ".png"), dpi=300, pad_inches=0.05, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)


fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.65), gridspec_kw=dict(wspace=0.34))
rank = pd.read_csv(p / "rankings.csv")
frame(a, "A   Rankings before allocation")
a.scatter(rank.rank_A, rank.rank_T, s=3, c=blue, alpha=0.15, lw=0)
sel = rank[rank.proposed]
a.scatter(sel.rank_A, sel.rank_T, s=38, c=rust, ec="white", lw=0.7, label="Selected sites")
a.plot([0, 9000], [0, 9000], ls="--", color=grey, lw=1)
a.set(
    xlim=(-200, 9250),
    ylim=(9300, -250),
    xticks=[1, 3000, 6000, 9000],
    yticks=[1, 3000, 6000, 9000],
    xlabel="AHP rank",
    ylabel="TOPSIS rank",
)
a.legend(frameon=False, loc="lower left", fontsize=10.3, facecolor="white", labelcolor=rust)
frame(b, "B   Fixed-price portfolio NPV")
data = pd.read_csv(p / "ageing.csv")
s = pd.read_csv(OUT / "recommended/portfolio.csv")
x = np.linspace(0, 0.018, 201)
year = np.arange(25)


def factor(z):
    return np.sum((1 - z[:, None]) ** year / 1.076 ** (year + 1), axis=1)


y = (s.safe.sum() + 0.07224 * s.gen_gwh.sum() * (factor(x) - factor(x)[0])) / 1000
b.axhline(0, color=grey, lw=0.92)
b.fill_between(100 * x, 0, y, where=y >= 0, color=sea, alpha=0.11)
b.fill_between(100 * x, 0, y, where=y < 0, color=rust, alpha=0.11)
b.plot(100 * x, y, c=ink, lw=2.2)
b.scatter(100 * data.decline, data.npv_m / 1000, color=[sea, sea, rust, rust, ink], s=44, zorder=4)
b.annotate(
    "Break-even 0.85%",
    (0.85, 0),
    (0.62, 1.30),
    arrowprops=dict(arrowstyle="-", color=ink),
    fontsize=11.3,
    weight="bold",
)
b.set(
    xlabel="Annual output decline (%)",
    ylabel="NPV (£bn)",
    xlim=(-0.05, 1.83),
    ylim=(-1.95, 1.95),
    xticks=[0, 0.4, 0.8, 1.2, 1.6],
)
save(fig, "figA4_rank")

fig, axs = plt.subplots(1, 2, figsize=(10.3, 4.6), gridspec_kw=dict(wspace=0.22))
z = np.load(p / "n20_repair.npz")
x = z["options"] / 1000
idx = np.load(OUT / "recommended/final_cells.npz")
cells = idx["cells"][list(idx["site"]).index("N20")]
for i, (ax, key, col) in enumerate(zip(axs, ["initial", "revised"], [rust, sea])):
    for cell in cells:
        ax.add_patch(
            Rectangle(
                (cell % 660, 1229 - cell // 660), 1, 1, fc="#edf4f7", ec="white", lw=0.4, zorder=0
            )
        )
    ax.scatter(*x.T, s=3, color="#afc4d1", lw=0)
    y = z[key] / 1000
    d = cdist(y, y)
    np.fill_diagonal(d, np.inf)
    minimum = d.min() * 1000
    ax.scatter(*y.T, s=15, color=col, lw=0, zorder=3)
    conflict = d.min(axis=1) < 0.6 - 1e-7
    if conflict.any():
        ax.scatter(*y[conflict].T, s=68, edgecolor=ink, facecolor="none", lw=1.1, zorder=5)
    ax.set_aspect("equal")
    ax.set_title(["A   Farthest first", "B   Fewest conflicts first"][i], loc="left", pad=24)
    ax.text(
        0,
        1.018,
        f"119 positions    /    {minimum:.0f} m minimum",
        transform=ax.transAxes,
        color=col,
        fontsize=11.2,
        weight="bold",
    )
    ax.set_xlabel("Easting (km)")
    if i == 0:
        ax.set_ylabel("Northing (km)")
    ax.tick_params(length=0, pad=4)
    ax.spines[["bottom", "left"]].set_color(grid)
    ax.grid(lw=0.42, color=grid)
save(fig, "figB3_mesh")

fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw=dict(wspace=0.33))
u = pd.read_csv(p / "peak.csv").query("scale=='half_hour' and load=='adjusted'")
frame(a, "A   Output in high-demand periods")
x = np.arange(4)
for i, (key, color, title) in enumerate([("wind", blue, "Wind"), ("solar", sea, "Solar proxy")]):
    bars = a.bar(x + (0.17 if i else -0.17), 100 * u[key], 0.32, color=color, label=title)
    a.bar_label(bars, fmt="%.1f", padding=2, fontsize=10)
a.set(
    xlim=(-0.52, 3.52),
    ylim=(0, 62),
    xticks=x,
    xticklabels=["All", "Top 10%", "Top 5%", "Top 1%"],
    ylabel="Output / capacity (%)",
    xlabel="Half-hours ranked by adjusted demand",
)
a.legend(loc="upper left", frameon=False, ncol=2, fontsize=10.5)
frame(b, "B   Additional export headroom")
d = pd.read_csv(p / "joint.csv").query("group=='Scotland' and extra_mw>=0")
b.axhline(0, lw=1, color=ink)
for key, color, name in [("fixed_m", sea, "Fixed"), ("merchant_m", rust, "Market")]:
    b.plot(d.extra_mw / 1000, d[key] / 1000, color=color, lw=2.6, marker="o", label=name)
b.set(
    xticks=[0, 1, 2, 3, 4],
    ylim=(-4.6, 1.55),
    ylabel="NPV (£bn)",
    xlabel="Hypothetical increase in limit (GW)",
)
b.legend(loc="upper left", frameon=False, fontsize=10.5)
save(fig, "figD2_peak")

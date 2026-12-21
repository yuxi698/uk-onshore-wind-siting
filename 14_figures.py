"""Draw the final portfolio, route tests, economic comparison and spatial validation."""

import numpy as np
import pandas as pd
import pyogrio
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
from config import ROOT, OUT, PROVIDED, BNG
from style import load_countries
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

p = OUT / "final"
dest = p / "figures"
dest.mkdir(exist_ok=True)
c = pd.read_csv(p / "portfolio.csv")
t = pd.read_csv(p / "delivery.csv")
f = pd.read_csv(p / "portfolios.csv").query("portfolio=='P'").set_index("case")
m = pd.read_csv(p / "original.csv")
land = np.load(OUT / "layers.npz")["land"]
score = np.load(OUT / "suitability.npz")["s0"]
masks = np.zeros((20, *land.shape), bool)
for u, z in enumerate(np.load(p / "final_cells.npz")["cells"]):
    masks[u].flat[z] = True
uk = load_countries()
uk.geometry = uk.geometry.scale(xfact=0.001, yfact=0.001, origin=(0, 0))
lines = pyogrio.read_dataframe(
    PROVIDED / "uk_transmission_lines.geojson", columns=["voltage"]
).to_crs(BNG)
kv = (
    lines.voltage.fillna("0")
    .str.split(";")
    .apply(lambda v: max([float(i) for i in v if i.replace(".", "").isdigit()] or [0]))
    / 1000
)
hv = lines[kv >= 275].copy()
hv.geometry = hv.geometry.scale(xfact=0.001, yfact=0.001, origin=(0, 0))
ink = "#10324e"
blue = "#1065a7"
teal = "#008378"
red = "#b84518"
grey = "#4d6275"
grid = "#d7e2e9"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "axes.edgecolor": grid,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.titleweight": "bold",
        "axes.titlesize": 10.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlepad": 8,
        "legend.frameon": False,
    }
)


def save(fig, n):
    fig.savefig(dest / (n + ".png"), dpi=320, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


extent = (0, 660, 0, 1230)


def frame(ax, box=(-7, 674, 0, 1220), lines=False):
    ax.set_facecolor("#eff5fa")
    uk.plot(ax=ax, color="#fcfcfa" if lines else "#e0e5e8", edgecolor="#9faeb9", linewidth=0.4)
    if lines:
        hv.plot(ax=ax, color="#9babb7", linewidth=0.68, zorder=3)
    ax.set(xlabel="", ylabel="", xlim=box[:2], ylim=box[2:], xticks=[], yticks=[], aspect="equal")
    for side in ax.spines.values():
        side.set_visible(True)


def bar(ax, x, y, d):
    ax.plot([x, x + d], [y, y], color=ink, lw=1.7, zorder=12)
    ax.annotate(
        str(d) + " km",
        (x + d / 2, y),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        zorder=13,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 0.4},
    )


def north(ax):
    ax.text(0.08, 0.96, "N", transform=ax.transAxes, ha="center", va="top", weight="bold")
    ax.annotate(
        "",
        (0.08, 0.925),
        (0.08, 0.86),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": ink, "lw": 1.2},
    )


def point(mask):
    y, x = np.where(mask)
    return x.mean() + 0.5, 1229.5 - y.mean()


cols = ["#cfab74", "#74c3b1", "#359ac4", "#1356a8", "#311457"]
ix = np.where(np.isfinite(score), np.digitize(score, [2.5, 3, 3.5, 4]), np.nan)


def show(ax, z, cmap):
    ax.imshow(
        z,
        extent=extent,
        cmap=ListedColormap(cmap),
        vmin=0,
        vmax=len(cmap) - 1,
        interpolation="nearest",
        zorder=2,
    )


# Figure 6. Centres are located by the actual connected footprint centroid.
fig = plt.figure(figsize=(8.4, 6.7))
ax = fig.add_axes([0.0, 0.025, 0.432, 0.97])
frame(ax, lines=True)
north(ax)
bar(ax, 35, 170, 100)
offset = {
    2: (-100, 28),
    13: (-102, 0),
    17: (103, 0),
    19: (-106, 5),
    14: (-101, -22),
    16: (-96, -20),
    15: (-83, 18),
    9: (-112, 1),
    18: (41, -84),
}
zoom = [
    (
        (178, 468, 495, 723),
        [1, 3, 4, 5, 6, 7, 8, 11],
        "A   Borders and northern England",
        {
            1: (393, 705),
            3: (274, 693),
            4: (439, 551),
            5: (335, 615),
            6: (217, 645),
            7: (433, 669),
            8: (442, 607),
            11: (285, 528),
        },
        0.552,
    ),
    (
        (421, 568, 390, 505),
        [10, 12, 20],
        "B   East Riding of Yorkshire",
        {10: (463, 485), 12: (539, 484), 20: (462, 432)},
        0.110,
    ),
]


def colour(i):
    return teal if c.site[i].startswith("R") else (red if c.node_npv[i] < 0 else blue)


for i, mask in enumerate(masks):
    x, y = point(mask)
    col = colour(i)
    ax.scatter(x, y, s=24, c=col, zorder=5, ec="white", lw=0.5)
    if i + 1 in offset:
        dx, dy = offset[i + 1]
        ax.annotate(
            c.site[i],
            (x, y),
            xytext=(x + dx, y + dy),
            ha="center",
            va="center",
            weight="bold",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85),
            zorder=6,
            bbox=dict(pad=0.35, fc="white", ec="none", alpha=0.85),
        )
for box, nums, title, labs, bottom in zoom:
    x, u, y, v = box
    ax.add_patch(Rectangle((x, y), u - x, v - y, fc="none", ec=ink, lw=1.2, zorder=5))
    ax.text(
        x - 38,
        (v + y) / 2,
        title[0],
        ha="center",
        va="center",
        weight="bold",
        color="white",
        bbox=dict(boxstyle="square,pad=.2", fc=ink, ec="none"),
        zorder=6,
    )
    a = fig.add_axes([0.457, bottom, 0.533, 0.395])
    frame(a, box, True)
    a.set_title(title, fontsize=9.5, loc="left")
    z = np.full(mask.shape, np.nan)
    for num in nums:
        msk = masks[num - 1]
        col = colour(num - 1)
        z[msk] = [blue, red, teal].index(col)
        a.annotate(
            c.site[num - 1],
            point(msk),
            xytext=labs[num],
            ha="center",
            va="center",
            weight="bold",
            color=col,
            bbox=dict(pad=0.6, fc="white", ec="none", alpha=0.9),
            arrowprops=dict(arrowstyle="-", color=col, lw=1.1, shrinkB=4),
            zorder=5,
        )
    a.imshow(
        z,
        extent=extent,
        cmap=ListedColormap([blue, red, teal]),
        vmin=0,
        vmax=2,
        interpolation="nearest",
        zorder=4,
    )
    bar(a, x + 11, y + 8, 25)
for x, col, lab in [
    (0.45, blue, "Retained"),
    (0.59, teal, "Replacement"),
    (0.78, red, "NPV < 0"),
    (0.90, "#8297a8", "≥275 kV"),
]:
    fig.add_artist(
        Rectangle(
            (x, 0.025),
            0.014,
            0.019 if col != "#8297a8" else 0.006,
            transform=fig.transFigure,
            fc=col,
        )
    )
    fig.text(x + 0.02, 0.025, lab, fontsize=8.4)
save(fig, "fig6_final")
# Figure 9. Simulation percentiles of site LCOE and direct NPV changes.
fig, (a, b) = plt.subplots(
    1, 2, figsize=(8.4, 4.95), gridspec_kw={"wspace": 0.62, "width_ratios": [1.23, 1]}
)
s = c.sort_values("lcoe")
y = np.arange(20)
a.hlines(y, s.L05, s.L95, color="#9cbbd2", lw=1.5)
a.scatter(s.lcoe, y, s=25, c=np.where(s.node_npv < 0, red, blue), zorder=4)
a.axvline(72.24, color=red, ls="--", lw=1)
a.set(yticks=y, yticklabels=s.site, ylim=(19.6, -0.65), xlim=(40, 111), xticks=[40, 60, 80, 100])
a.set_title("Project LCOE  ·  £/MWh", loc="left")
a.grid(axis="x", color=grid, lw=0.5)
names = [
    "Discount 5%",
    "Brief price",
    "Line",
    "20+5",
    "Local fund",
    "Low price",
    "Discount 8.9%",
    "Yield -10%",
    "B6 stress",
    "High build",
]
labs = [
    "Rate 5%",
    "US$103/MWh",
    "Line distance",
    "20 + 5 years",
    "Local fund",
    "£67.60/MWh",
    "Rate 8.9%",
    "Yield −10%",
    "Unpaid losses",
    "£1,700/kW",
]
b.set_title("Change in NPV  ·  £bn", loc="left")
for j, k in enumerate(names):
    val = f.at[k, "npv"] - f.at["GSP", "npv"]
    col = teal if val > 0 else red
    b.barh(j, val, color=col, height=0.55)
    b.text(
        val + np.sign(val) * 0.23,
        j,
        f"{val:+.2f}".replace("-", "−"),
        ha="left" if val > 0 else "right",
        va="center",
        color=col,
        fontsize=8.7,
    )
b.set(
    yticks=np.arange(len(names)),
    yticklabels=labs,
    ylim=(len(names) - 0.4, -0.6),
    xlim=(-7.6, 7.9),
    xticks=[-4, 0, 4],
)
b.axvline(0, color=grey, lw=0.8)
b.grid(axis="x", color=grid, lw=0.5)
save(fig, "fig9_risk")
# Figure B2. Outline each of the final edge-connected footprints at the same scale.
fig, axes = plt.subplots(4, 5, figsize=(8.2, 6.7), gridspec_kw={"hspace": 0.2, "wspace": 0.045})
for ax, (_, r), mask in zip(axes.flat, c.iterrows(), masks):
    y, x = r.row, r.col
    sl = np.s_[y - 11 : y + 12, x - 11 : x + 12]
    sub = np.where(land[sl], 1, 0)
    sub[np.isfinite(score[sl])] = 2
    sub[mask[sl]] = 3
    ax.imshow(
        sub,
        cmap=ListedColormap(["#f8fbfc", "#e7edf1", "#b6d9ec", colour(int(r.number) - 1)]),
        vmin=0,
        vmax=3,
        interpolation="nearest",
    )
    ax.add_patch(Circle((11, 11), 10, fc="none", ec=grey, lw=0.6))
    ax.scatter(11, 11, marker="+", c=red, s=27, zorder=4)
    ax.set_title(f"{r.site}    {r.mean_score:.2f} / {r.min_score:.2f}", fontsize=8.5, pad=2)
    ax.set_axis_off()
save(fig, "figB1_sites")


# The eight markers are projects, not matched pairs. Display in descending NPV.
fig, (a, b) = plt.subplots(
    1, 2, figsize=(8.4, 3.62), gridspec_kw={"wspace": 0.13, "width_ratios": [1.5, 1]}
)
u = pd.concat(
    [c[c.site.str.startswith("R")], m[m.site.isin(["C11", "C12", "C15", "C18"])]]
).sort_values("node_npv", ascending=False)
labels = ["East Riding" if s.startswith("East Riding") else s for s in u.area]
y = np.arange(len(u))
a.barh(y, u.node_npv, color=[teal] * 4 + [red] * 4, height=0.58)
a.axvline(0, lw=0.75, c=ink)
for j, r in enumerate(u.itertuples()):
    a.text(
        r.node_npv + np.sign(r.node_npv) * 3,
        j,
        f"{r.node_npv:+.1f}".replace("-", "−"),
        ha="left" if j < 4 else "right",
        va="center",
        weight="bold",
        fontsize=8.5,
        color=teal if j < 4 else red,
    )
a.set(
    yticks=y,
    yticklabels=[f"{i}   {n}" for i, n in zip(u.site, labels)],
    xlim=(-145, 98),
    ylim=(7.65, -0.65),
    xticks=[-100, -50, 0, 50],
)
a.set_title("Net present value  ·  £m", loc="left")
b.set(yticks=[], xlim=(2.97, 3.54), xticks=[3, 3.2, 3.4], ylim=(7.65, -0.65))
b.set_title("Mean suitability  ·  1 to 5", loc="left")
for j, v in enumerate(u.mean_score):
    b.plot([3, v], [j, j], c=grid, lw=2)
    b.scatter(v, j, color=teal if j < 4 else red, s=36)
    b.text(v + 0.026, j, f"{v:.2f}", va="center", fontsize=8.7)
for ax in (a, b):
    ax.axhline(3.5, color=grey, lw=0.7)
    ax.grid(axis="x", color=grid, lw=0.65)
save(fig, "fig7_swap")
# Welsh policy context. Orange segments are straight-line diagnostics only.
w = np.load(ROOT / "wales_screen.npz")
park = (w["parks"] | w["landscapes"]).astype(bool)
bg = np.where(park, 1, np.where(w["policy17"], 0, np.nan))
paths = np.load(p / "routes.npz")
sites = pd.read_csv(p / "gsp_check.csv").set_index("gsp_name")
fig, axes = plt.subplots(1, 2, figsize=(8.25, 4.6), gridspec_kw={"wspace": 0.06})
for ax, k, box, station, txt1, txt2, txt3 in [
    (axes[0], 15, (232, 352, 302, 396), "Connahs Quay", (266, 383), (235, 325), (294, 347)),
    (axes[1], 14, (230, 350, 168, 262), "Swansea North", (251, 250), (311, 193), (236, 180)),
]:
    frame(ax, box)
    show(ax, bg, ["#8bc6dd", "#dbd2ac"])
    r = c.iloc[k]
    old = sites.loc[r.gsp2]
    g = sites[sites.region_name == station].iloc[0]
    xx, yy = r.east, r.north
    mask = np.where(masks[k], 1.0, np.nan)
    show(ax, mask, [ink, ink])
    rr, cc = np.unravel_index(paths[r.site], land.shape)
    ax.plot(cc + 0.5, 1229.5 - rr, color=teal, lw=2.3, zorder=5)
    ax.plot([xx, old.east], [yy, old.north], ls="--", lw=1.65, color=red, zorder=6)
    for mm, xy, at, col in [
        (r.site, (xx, yy), txt1, ink),
        (old.region_name, (old.east, old.north), txt2, red),
        (g.region_name, (g.east, g.north), txt3, teal),
    ]:
        ax.scatter(*xy, s=30, marker="s", c=col, edgecolor="white", lw=0.6, zorder=7)
        ax.annotate(
            mm,
            xy,
            xytext=at,
            fontsize=8.5,
            weight="bold",
            color=col,
            zorder=8,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8),
            bbox=dict(fc="white", alpha=0.9, pad=0.9, ec="none"),
        )
    ax.set_title(
        ("A    Conwy   /   Eryri" if k == 15 else "B    Powys   /   Bannau Brycheiniog"),
        loc="left",
        fontsize=10.3,
    )
    bar(ax, box[0] + 7, box[2] + 4, 15)
fig.legend(
    handles=[
        Patch(fc="#8bc6dd", label="Pre-assessed wind area"),
        Patch(fc="#dbd2ac", label="Park or National Landscape"),
        Line2D([0], [0], c=red, ls="--", label="Direct"),
        Line2D([0], [0], c=teal, lw=2, label="Avoidance test"),
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, 0.054),
    ncol=4,
    fontsize=7.8,
    columnspacing=1.5,
    handlelength=1.45,
)
save(fig, "fig8_wales")
# Paired value difference and regional delivery.
fig, (a, b) = plt.subplots(
    1, 2, figsize=(8.15, 3.45), gridspec_kw={"wspace": 0.29, "width_ratios": [1.0, 1.32]}
)
net = pd.read_csv(p / "paired_draws.csv").difference
bins = np.arange(-1.5, 3.05, 0.1)
hist, edges = np.histogram(net, bins)
a.bar(
    edges[:-1],
    hist / 100,
    width=0.096,
    color=np.where(edges[:-1] < -0.001, red, teal),
    align="edge",
)
a.set(xlim=(-1.4, 2.63), xlabel="NPV gain (£bn)", xticks=[-1, 0, 1, 2])
a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
a.axvline(0, color=ink, lw=0.8)
a.set_title("A   Exchange vs original", loc="left")
xx = np.linspace(0, 0.32, 201)
for i, lab, col, line in [
    (0, "Recommended", teal, "-"),
    (1, "Original", blue, "--"),
    (3, "England and Wales", red, "-."),
]:
    z = t.iloc[i]
    yy = z["T"] * 0.995 - z.S * (xx - 0.005)
    b.plot(xx, yy, color=col, lw=2, ls=line, label=lab)
    b.scatter(0.28, z.delivery28, color=col, s=26, zorder=4)
    b.annotate(
        f"{z.delivery28:.2f}",
        (0.28, z.delivery28),
        xytext=(4, 1),
        textcoords="offset points",
        va="center",
        color=col,
        fontsize=8.3,
        weight="bold",
        bbox=dict(fc="white", ec="none", pad=0.3),
    )
b.axvline(0.28, color=grey, lw=0.8, ls=":", zorder=1)
b.set(
    xlim=(0, 0.349),
    ylim=(24.3, 30.45),
    xlabel="Scottish output curtailed",
    xticks=[0, 0.1, 0.164, 0.28],
)
b.set_xticklabels(["0%", "10%", "16.4%", "28%"])
b.set_title("B   Delivered output (TWh/year)", loc="left")
b.legend(loc="lower left", fontsize=8.5)
for ax in (a, b):
    ax.grid(axis="y", lw=0.5, color=grid)
save(fig, "fig10_paired")
# Each model is refitted without the test block or nearby farms.
v = pd.read_csv(p / "holdout.csv")
fig, (a, b) = plt.subplots(
    1, 2, figsize=(8, 4.2), gridspec_kw={"wspace": 0.34, "width_ratios": [0.65, 1]}
)
frame(a, (30, 623, 45, 1065))
for k in v.block.unique():
    x, y = divmod(k, 100)
    a.add_patch(
        Rectangle((x * 100, y * 100), 100, 100, fc="#589ad3", ec=blue, lw=0.9, alpha=0.28, zorder=3)
    )
a.scatter(v.x, v.y, c=ink, s=17, edgecolor="white", lw=0.35, zorder=5)
a.set_title("A   Test blocks", loc="left")
bar(a, 72, 93, 100)
b.plot([14, 80], [14, 80], color=grey, lw=0.9, ls="--")
b.scatter(
    v.observed, v.predicted, c=np.where(v.error.abs() > 15, red, blue), s=28, ec="white", lw=0.5
)
b.set(
    xlabel="Observed tariff load factor (%)",
    ylabel="Held-out prediction (%)",
    xlim=(12, 81),
    ylim=(12, 81),
    xticks=np.arange(20, 81, 10),
    yticks=np.arange(20, 81, 10),
)
b.set_aspect("equal")
b.set_title("B   Spatially held-out estimates", loc="left")
b.grid(lw=0.6, color=grid)
for name, offset in [
    ("TRALORG", (-30, 12)),
    ("GLEN APP", (0, 16)),
    ("HALSARY WIND FARM", (7, -15)),
]:
    u = v.loc[v.neso == name].iloc[0]
    b.annotate(
        name.split(" WIND")[0].title(),
        (u.observed, u.predicted),
        xytext=offset,
        textcoords="offset points",
        fontsize=8.5,
        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": grey},
    )
save(fig, "figE2_test")

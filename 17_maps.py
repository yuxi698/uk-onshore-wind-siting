"""Draw the allocation, layout, validation and investment comparisons."""

import numpy as np
import pandas as pd
import pyogrio
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import ListedColormap
from config import OUT, PROVIDED, BNG
from style import load_countries

p = OUT / "recommended"
dest = p / "figures"
dest.mkdir(exist_ok=True)
c = pd.read_csv(p / "portfolio.csv")
t = pd.read_csv(p / "delivery.csv")
f = pd.read_csv(p / "portfolios.csv").query("portfolio=='N'").set_index("case")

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
plt.rcParams["font.size"] = 11.2
fig = plt.figure(figsize=(8.4, 6.7))
ax = fig.add_axes([0.0, 0.025, 0.432, 0.97])
frame(ax, lines=True)
north(ax)
bar(ax, 35, 170, 100)

offset = {1: (91, 6), 2: (-91, 10), 3: (85, -5), 19: (36, -49), 20: (-97, -38)}
zoom = [
    (
        (155, 460, 496, 719),
        list(range(4, 15)),
        "A   Southern Scotland and northern England",
        {
            4: (388, 695),
            5: (323, 697),
            6: (268, 672),
            7: (431, 672),
            8: (351, 612),
            9: (437, 599),
            10: (183, 622),
            11: (432, 548),
            12: (181, 535),
            13: (266, 517),
            14: (322, 570),
        },
        0.588,
    ),
    (
        (440, 553, 423, 504),
        [15, 16, 17, 18],
        "B   Yorkshire",
        {15: (531, 487), 16: (468, 490), 17: (457, 455), 18: (522, 443)},
        0.094,
    ),
]


def colour(i):
    return red if c.node_npv[i] < 20 else (teal if c.node_npv[i] >= 100 else blue)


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
    a = fig.add_axes([0.457, bottom, 0.533, 0.372])
    frame(a, box, True)
    a.set_title(title, fontsize=10.6, loc="left")
    z = np.full(mask.shape, np.nan)
    for num in nums:
        msk = masks[num - 1]
        col = colour(num - 1)
        z[msk] = [blue, red, teal].index(col)
        if num >= 15:
            a.contour(
                np.arange(440, 554) + 0.5,
                1229.5 - np.arange(725, 808),
                msk[725:808, 440:554].astype(float),
                levels=[0.5],
                colors="white",
                linewidths=0.46,
                zorder=4.5,
                corner_mask=False,
            )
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
    (0.456, red, "< £20m"),
    (0.573, blue, "£20–99m"),
    (0.717, teal, "≥ £100m"),
    (0.86, "#8297a8", "≥275 kV"),
]:
    fig.add_artist(
        Rectangle(
            (x, 0.022), 0.014, 0.018 if x < 0.85 else 0.006, transform=fig.transFigure, fc=col
        )
    )
    fig.text(x + 0.02, 0.022, lab, fontsize=9.6)
save(fig, "fig6_final")
plt.rcParams["font.size"] = 9.5
# Figure 9. Simulation percentiles of site LCOE and direct NPV changes.
fig, (a, b) = plt.subplots(
    1, 2, figsize=(8.4, 4.68), gridspec_kw={"wspace": 0.62, "width_ratios": [1.23, 1]}
)
s = c.sort_values("lcoe")
y = np.arange(20)
a.hlines(y, s.L05, s.L95, color="#9cbbd2", lw=1.5)
a.scatter(s.lcoe, y, s=25, c=np.where(s.node_npv < 20, red, blue), zorder=4)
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


# Actual shortlisted footprints and a 119-point construction on each.
dots = pd.read_csv(p / "layout.csv")
fig = plt.figure(figsize=(8.4, 3.1))
for j, i in enumerate([3, 15]):
    a = fig.add_axes([0.011 + 0.303 * j, 0.139, 0.288, 0.78])
    r = c.iloc[i]
    x = r.col + 0.5
    y = 1229.5 - r.row
    a.set(xlim=(x - 11, x + 11), ylim=(y - 11, y + 11), xticks=[], yticks=[], aspect="equal")
    a.set_facecolor("#f2f6fa")
    a.imshow(
        np.where(masks[i], 1, np.nan),
        extent=extent,
        cmap=ListedColormap(["#abd3e7"]),
        interpolation="nearest",
    )
    z = dots[dots.site == r.site]
    a.scatter(z.x / 1000, z.y / 1000, c=ink, s=3.8, edgecolor="none")
    a.add_patch(Circle((x, y), 10, fc="none", ec=grey, lw=0.65, linestyle="dotted"))
    a.set_title(r.site + "   " + r.area, loc="left", fontsize=9.5, pad=6)
    a.text(0.05, 0.92, "N ↑", transform=a.transAxes, weight="bold", fontsize=8.2)
    bar(a, x - 9.8, y - 9.5, 5)
    a.text(
        0.5, -0.10, f"{r.n6_250} positions at 250 m", transform=a.transAxes, ha="center", fontsize=9
    )
a = fig.add_axes([0.752, 0.155, 0.229, 0.74])
labs = ["Zone cap 6", "Zone cap 5", "Zone cap 4", "700 m grid", "Index ≥3.25", "One per GSP"]
n = (
    pd.read_csv(p / "certificates.csv")
    .set_index("case")
    .loc[
        [
            "recommended",
            "five_positive",
            "four_positive",
            "wider_positive",
            "higher_score",
            "single",
        ],
        "count",
    ]
    .tolist()
)
a.barh(np.arange(6), n, height=0.62, color=[teal] + [blue] * 5)
for j, u in enumerate(n):
    a.text(u - 0.7, j, str(u), ha="right", va="center", weight="bold", color="white")
a.set(yticks=np.arange(6), yticklabels=labs, xticks=[0, 10, 20], xlim=(0, 20), ylim=(5.6, -0.6))
a.grid(axis="x", color=grid)
a.set_title("Profitable sites", loc="left", fontsize=9.8)
save(fig, "fig7_layout")
# Open validation observations next to their true locations.
v = pd.read_csv(p / "english.csv")
fig, (a, b) = plt.subplots(
    1, 2, figsize=(8.25, 3.35), gridspec_kw={"width_ratios": [1, 1.08], "wspace": 0.18}
)
frame(a, (100, 646, 37, 690))
bar(a, 133, 102, 100)
north(a)
a.scatter(v.east / 1000, v.north / 1000, c=blue, s=23, edgecolor="white", linewidth=0.6, zorder=5)
a.set_title("21 English farms", loc="left")
for u in range(100, 601, 100):
    a.axhline(u, color="white", lw=0.65)
    a.axvline(u, color="white", lw=0.65)
b.set(
    xlabel="Observed annual load factor (%)",
    ylabel="Predicted (%)",
    xlim=(10, 47),
    ylim=(10, 47),
    xticks=[10, 20, 30, 40],
    yticks=[10, 20, 30, 40],
)
b.plot([10, 47], [10, 47], lw=1, c=grey, zorder=2)
b.axhline(v["null"].mean(), c=red, lw=1, ls="--")
b.text(11, 38.4, "Training mean", color=red, fontsize=8.5)
b.axhline(25, color=teal, lw=1, ls=":")
b.text(11, 21.9, "UK 25%", color=teal, fontsize=8.5)
b.scatter(v.observed, v.predicted, s=31, edgecolor="white", color=blue, linewidth=0.6, zorder=4)
b.set_title("Transfer to England  ·  year to August 2026", loc="left", fontsize=10)
b.grid(color=grid, lw=0.5)
save(fig, "fig8_transfer")
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.32), gridspec_kw={"wspace": 0.31})
net = pd.read_csv(p / "paired_draws.csv").difference
bins = np.arange(-3, 3.61, 0.10)
h, ed, pat = a.hist(
    net, bins=bins, weights=np.full(len(net), 100 / len(net)), edgecolor="white", lw=0.35
)
for r, x in zip(pat, ed):
    r.set_facecolor(red if x < -0.001 else blue)
a.set(xlim=(-2.25, 2.8), xlabel="Change in NPV (£bn)", ylabel="Share of draws (%)")
a.axvline(0, color=grey, lw=0.9)
a.set_title("Gain over four changes", loc="left")
a.text(0.04, 0.90, "31% lower", transform=a.transAxes, color=red, fontsize=9)
a.text(0.70, 0.90, "69% higher", transform=a.transAxes, color=blue, fontsize=9)
a.grid(axis="y", color=grid, lw=0.5)
xx = np.linspace(0, 0.35, 150)
for k, co, lab in [
    ("EW", teal, "South"),
    ("P", grey, "Four changes"),
    ("N", blue, "Proposed"),
]:
    r = t[t.label == k].iloc[0]
    yy = 0.995 * r["T"] - (xx - 0.005) * r.S
    b.plot(100 * xx, yy, color=co, lw=1.9, ls="--" if k == "P" else "-", label=lab)

    b.scatter(28, r.delivery28, c=co, s=16, zorder=4, edgecolor="white", lw=0.4)
b.legend(loc="lower left", fontsize=8.4, frameon=False, labelspacing=0.25)
b.axvline(t.loc[t.label == "EW", "parity_with_N"].iloc[0] * 100, c=teal, ls=":", lw=1)
b.axvline(28, c=grey, ls=":", lw=1)
b.text(19.4, 30.85, "18.9%", color=teal, fontsize=8.6)
b.text(28.5, 30.85, "28%", color=grey, fontsize=8.6)
b.set(
    xlim=(0, 35),
    ylim=(25, 31.6),
    xlabel="Scottish output lost (%)",
    ylabel="Delivered energy (TWh/year)",
)
b.set_title("Curtailment and delivery", loc="left")
b.grid(axis="y", color=grid, lw=0.6)
save(fig, "fig10_paired")

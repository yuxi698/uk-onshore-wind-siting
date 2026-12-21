"""Render the connected portfolio. Run after 08_connected_appraisal.py.
An optional --raw-root points to a local full analysis for the nine individual
exclusions. No raw conservation polygons are bundled with this release.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import pyogrio
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
from config import OUT, PROVIDED, BNG
from style import load_countries
import geopandas as gpd
from config import DL
from libpysal.weights import lat2W, w_subset
from esda.moran import Moran

parser = argparse.ArgumentParser()
parser.add_argument("--raw-root", type=Path)
raw = parser.parse_args().raw_root
p = OUT / "baseline"
dest = p / "figures"
dest.mkdir(exist_ok=True)
c = pd.read_csv(p / "projects.csv")
t = pd.read_csv(p / "policies.csv")
f = pd.read_csv(p / "finance.csv").set_index("case")
m = pd.read_csv(p / "matches.csv")
land = np.load(OUT / "layers.npz")["land"]
score = np.load(OUT / "suitability.npz")["s0"]
masks = np.load(OUT / "connected_footprints.npz")["masks"]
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


# Figure 5. Both discs have exactly the same radius and share a legend.
fig = plt.figure(figsize=(8.15, 6.2))
ax = fig.add_axes([0.005, 0.01, 0.417, 0.97])
frame(ax)
show(ax, ix, cols)
north(ax)
bar(ax, 45, 154, 100)
for tag, x, y, dx in [("A", 386.5, 857.5, 110), ("B", 399.5, 576.5, 100)]:
    ax.add_patch(Circle((x, y), 29, facecolor="none", edgecolor=red, zorder=5, lw=1.5))
    ax.plot([x + 29, x + dx - 21], [y, y], color=red, lw=1.1, zorder=6)
    ax.text(
        x + dx,
        y,
        tag,
        ha="center",
        va="center",
        weight="bold",
        color="white",
        bbox=dict(boxstyle="circle,pad=.2", fc=red, ec="none"),
        zorder=6,
    )
for yy, title, xy, values in [
    (0.59, "A    Aberdeenshire  ·  S07", (386.5, 857.5), (128, 31)),
    (0.155, "B    Northumberland  ·  C04", (399.5, 576.5), (209, 204)),
]:
    a = fig.add_axes([0.443, yy, 0.277, 0.359])
    x, y = xy
    frame(a, (x - 11.5, x + 11.5, y - 11.5, y + 11.5))
    show(a, ix, cols)
    a.add_patch(Circle(xy, 10, fc="none", ec=ink, lw=1.25, zorder=4))
    a.set_title(title, loc="left", fontsize=10.2)
    a.scatter(x, y, marker="+", color="white", s=75, zorder=5)
    for i, (n, label) in enumerate(zip(values, ["eligible cells", "largest block (km²)"])):
        fig.text(
            0.745,
            yy + 0.272 - i * 0.145,
            str(n),
            size=17,
            color=ink if not i else (teal if n >= 100 else red),
            weight="bold",
        )
        fig.text(0.745, yy + 0.237 - i * 0.145, label, color=grey, fontsize=8.7)
    fig.text(
        0.745,
        yy + 0.012,
        "Fits 500 MW" if values[1] >= 100 else "Below 100 km²",
        color=teal if values[1] >= 100 else red,
        weight="bold",
        fontsize=9.7,
    )
for j, (k, label) in enumerate(
    zip(["#e0e5e8"] + cols, ["Excluded", "< 2.5", "2.5 – <3", "3 – <3.5", "3.5 – <4", "≥ 4"])
):
    x = 0.44 + (j % 3) * 0.179
    y = 0.071 - (j // 3) * 0.052
    fig.add_artist(Rectangle((x, y), 0.026, 0.031, transform=fig.transFigure, fc=k))
    fig.text(x + 0.034, y + 0.003, label, fontsize=9.0)
save(fig, "fig5_land")
# Figure 7. Exact and nearby matches are independently assigned at each radius.
fig, axes = plt.subplots(1, 2, figsize=(8, 3.48), gridspec_kw={"wspace": 0.24})
for j, ax in enumerate(axes):
    s = m.iloc[10 * j : 10 * j + 10]
    y = np.arange(10)
    ax.hlines(y, 0, 1, color=grid, lw=0.7)
    ax.hlines(y, s.exact, s.within20, color="#97bdd7", lw=2)
    ax.scatter(s.within20, y, s=56, fc="white", ec=blue, lw=1.4, label="Within 20 km", zorder=3)
    ax.scatter(s.within5, y, s=19, color=teal, label="Within 5 km", zorder=4)
    ax.scatter(s.exact, y, s=21, marker="D", color=ink, label="Exact", zorder=5)
    ax.set(
        yticks=y,
        yticklabels=s.site,
        ylim=(9.65, -0.7),
        xlim=(-0.02, 1.04),
        xticks=np.arange(0, 1.01, 0.25),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    for a, h in zip(ax.get_yticklabels(), s.within20):
        if h < 0.9:
            a.set_color(red)
            a.set_weight("bold")
axes[0].legend(ncols=3, loc="lower left", bbox_to_anchor=(0.12, 0.99), columnspacing=2)
save(fig, "fig7_frequency")
# Figure 8. Changing the population threshold may prevent a full portfolio.
fig, ax = plt.subplots(figsize=(7.5, 2.02))
rows = t.iloc[[0, 9, 10, 8]]
labels = ["Reference", "10% gradient", "No mapped peat", "≤10 residents / km²"]
for y, (_, r) in enumerate(rows.iterrows()):
    ax.barh(y, r.eligible / 1e3, height=0.62, color="#bdd8e9")
    ax.text(r.eligible / 1e3 + 0.46, y, f"{r.eligible:,}", va="center", ha="left")
    ax.text(47, y, f"{r.viable:,}", ha="center", va="center")
    ax.text(
        58,
        y,
        str(int(r.sites)),
        ha="center",
        va="center",
        color=red if r.sites < 20 else ink,
        weight="bold",
    )
    ax.text(68, y, str(int(r.kept_5)), ha="center", va="center")
for x, heading in [(17, "Eligible land (km²)"), (47, "Centres"), (58, "Sites"), (68, "≤5 km")]:
    ax.text(x, -0.87, heading, weight="bold", ha="center")
ax.set(xticks=[], yticks=np.arange(4), yticklabels=labels, xlim=(0, 72), ylim=(3.5, -0.72))
ax.spines["bottom"].set_visible(False)
save(fig, "fig8_screen")
if raw:
    import rasterio

    a = dict(np.load(raw / "outputs" / "layers.npz"))
    with rasterio.open(raw / "datasets" / "downloaded" / "worldcover_frac_1km.tif") as rr:
        lc = {int(d.split("_")[1]): rr.read(i + 1) for i, d in enumerate(rr.descriptions)}
    reject = [
        a["cf"] < 0.25,
        a["slope"] > 10,
        a["prot_share"] > 0.10,
        a["peat_share"] > 0.50,
        a["green_share"] > 0.50,
        (a["pop"] > 25) | (lc[50] > 0.02),
        lc[80] + lc[90] > 0.3,
        a["d_air"] <= 5,
        a["existing"],
    ]
    labs = [
        "Yield",
        "Mean slope",
        "Designations",
        "Peat in GB",
        "English Green Belt",
        "Settlement",
        "Water and wetland",
        "Aerodromes",
        "Wind projects",
    ]
    reg = pd.read_csv(raw / "outputs" / "tables" / "02_constraint_summary.csv")
    width = 3
    fig, axes = plt.subplots(
        3, width, figsize=(7.35, 9.65), gridspec_kw={"wspace": 0.02, "hspace": 0.23}
    )
    for j, (ax, rule, lab) in enumerate(zip(axes.flat, reject, labs)):
        mask = rule & land
        assert mask.sum() == reg.km2[j], lab
        frame(ax)
        show(ax, np.where(mask, 1.0, np.nan), ["white", blue])
        ax.set_title(lab, fontsize=10, pad=3)
        ax.text(
            0.5,
            -0.06,
            f"{mask.sum():,} km²",
            transform=ax.transAxes,
            ha="center",
            color=grey,
            fontsize=9,
        )
    assert np.array_equal(land & ~np.logical_or.reduce(reject), a["avail"])
    save(fig, "figF1_individual")


# Figure 1 and scale sensitivity of existing capacity.

rep = pd.read_csv(DL / "repd_q3_2026.csv", encoding="cp1252", low_memory=False)
rep.columns = rep.columns.str.strip()
for key, field in [
    ("mw", "Installed Capacity (MWelec)"),
    ("x", "X-coordinate"),
    ("y", "Y-coordinate"),
]:
    rep[key] = pd.to_numeric(rep[field].astype(str).str.replace(",", ""), errors="coerce")
sta = ["Operational", "Under construction", "Planned"]
rep["status"] = rep["Development Status (short)"].map(
    {
        "Operational": sta[0],
        "Under Construction": sta[1],
        "Application Submitted": sta[2],
        "Awaiting Construction": sta[2],
        "Appeal Lodged": sta[2],
    }
)
rep = rep.dropna(subset=["mw", "x", "y", "status"])
on = rep[rep["Technology Type"] == "Wind Onshore"]
off = rep[rep["Technology Type"] == "Wind Offshore"]
fig = plt.figure(figsize=(8.2, 6.65))
counts = []
for i, (lab, color) in enumerate(zip(sta, [blue, red, teal])):
    sub = on[on.status == lab]
    vis = sub[sub.mw >= 20].sort_values("mw", ascending=False)
    counts.append([lab, len(sub), len(vis), sub.mw.sum(), vis.mw.sum()])
    a = fig.add_axes([0.008 + i * 0.335, 0.253, 0.307, 0.661])
    frame(a)
    a.scatter(vis.x / 1e3, vis.y / 1e3, s=vis.mw * 0.34, fc=color, alpha=0.76, lw=0.45, ec="white")
    a.text(
        0.5, 1.102, lab, weight="bold", color=color, fontsize=11, ha="center", transform=a.transAxes
    )
    a.text(
        0.5,
        1.032,
        f"{sub.mw.sum() / 1000:.2f} GW  ·  {len(vis)} of {len(sub)} mapped",
        ha="center",
        transform=a.transAxes,
        fontsize=8.7,
    )
    if i == 0:
        north(a)
        bar(a, 32, 179, 100)
    if i == 1:
        for y, mw in zip([1030, 918, 806], [20, 100, 400]):
            a.scatter(466, y, s=mw * 0.34, fc=grey, alpha=0.8)
            a.text(514, y, f"{mw} MW", color=grey, va="center", fontsize=8.0)
pd.DataFrame(counts, columns=["status", "records", "shown", "all_mw", "shown_mw"]).to_csv(
    p / "status.csv", index=False
)
for i, (label, n) in enumerate(
    zip(
        ["Scotland", "England", "Wales", "Northern Ireland"],
        ["Scotland", "England", "Wales", "Northern Ireland"],
    )
):
    ax = fig.add_axes([0.004 + i * 0.253, 0.038, 0.221, 0.145])
    d = on[on.Country.str.strip() == n]
    vals = [d.loc[d.status == status, "mw"].sum() / 1000 for status in sta]
    ax.set_title(label, loc="left", fontsize=9.5, pad=3)
    for j, (value, color) in enumerate(zip(vals, [blue, red, teal])):
        ax.barh(j, value, color=color, height=0.63)
        lab = f"{value:.2f}" if value >= 0.1 else f"{value:.3f}"
        ax.text(value + 0.41, j, lab, color=ink, fontsize=8.7, va="center")
    ax.set(ylim=(2.55, -0.58), xlim=(0, 22), yticks=[], xticks=[])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
fig.text(
    0.005,
    0.213,
    "Capacity by nation and status  ·  GW, all records",
    color=grey,
    weight="bold",
    fontsize=9,
)
save(fig, "fig1_stages")
# Each grid uses a common origin and queen adjacency. Only the on-land centres enter.
op = on[on.status == sta[0]]
countries = load_countries()
result = []
for width in [15, 25, 50]:
    G = width * 1000
    gx, gy = np.arange(0, 660000 + G, G), np.arange(0, 1230000 + G, G)
    H = np.histogram2d(op.y, op.x, bins=[gy, gx], weights=op.mw)[0]
    cx, cy = np.meshgrid(gx[:-1] + G / 2, gy[:-1] + G / 2)
    cells = gpd.GeoDataFrame(geometry=gpd.points_from_xy(cx.ravel(), cy.ravel()), crs=BNG)
    keep = np.flatnonzero(
        cells.sjoin(countries, predicate="within", how="left")
        .groupby(level=0)
        .country.first()
        .notna()
        .to_numpy()
    )
    w = w_subset(lat2W(*H.shape, rook=False), keep.tolist())
    w.transform = "r"
    np.random.seed(1)
    mi = Moran(H.ravel()[keep], w, permutations=999)
    result.append([width, len(keep), H.ravel()[keep].sum(), mi.I, mi.p_sim, len(w.islands)])
pd.DataFrame(result, columns=["km", "cells", "mw", "moran_I", "p_sim", "islands"]).to_csv(
    p / "spatial_scale.csv", index=False
)
rows = []
for name, df in [("Onshore", on), ("Offshore", off)]:
    d = df[df.status != sta[2]]
    rows.append([name, len(d), d.mw.sum(), d.mw.nlargest(5).sum() / d.mw.sum()])
pd.DataFrame(rows, columns=["group", "n", "mw", "top5_share"]).to_csv(p / "size.csv", index=False)

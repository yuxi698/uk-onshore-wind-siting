"""Draw the allocation, layout, validation and investment comparisons."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import ListedColormap
from config import ROOT, OUT

p = OUT / "recommended"
q = OUT / "evidence"
dest = q / "figures"
dest.mkdir(exist_ok=True)
c = pd.read_csv(p / "portfolio.csv")
t = pd.read_csv(p / "delivery.csv")
f = pd.read_csv(p / "portfolios.csv").query("portfolio=='N'").set_index("case")

land = np.load(OUT / "layers.npz")["land"]
score = np.load(OUT / "suitability.npz")["s0"]
masks = np.zeros((20, *land.shape), bool)
for u, z in enumerate(np.load(p / "final_cells.npz")["cells"]):
    masks[u].flat[z] = True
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


# Actual shortlisted footprints and a 119-point construction on each.
dots = pd.read_csv(q / "layout.csv")
fig = plt.figure(figsize=(8.4, 3.1))
for j, i in enumerate([3, 19]):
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
    from scipy.spatial.distance import pdist

    spacing = pdist(z[["x", "y"]]).min()
    if i == 19:
        pa = np.load(ROOT / "wash.npz")
        a.imshow(
            np.where(pa["buffer"] == 1, pa["spa"], np.nan),
            extent=(x - 11, x + 11, y - 11, y + 11),
            cmap=ListedColormap(["#f5d8bd", "#cc8653"]),
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        a.text(x + 5, y + 7, "The Wash", ha="center", color=ink, fontsize=8, weight="bold")
    a.scatter(z.x / 1000, z.y / 1000, c=ink, s=3.8, edgecolor="none")
    a.add_patch(Circle((x, y), 10, fc="none", ec=grey, lw=0.65, linestyle="dotted"))
    a.set_title(r.site + "   " + r.area, loc="left", fontsize=9.5, pad=6)
    a.text(0.05, 0.92, "N ↑", transform=a.transAxes, weight="bold", fontsize=8.2)
    bar(a, x - 9.8, y - 9.5, 5)
    a.text(
        0.5,
        -0.10,
        f"Min. spacing  {spacing:.0f} m",
        transform=a.transAxes,
        ha="center",
        fontsize=9,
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
save(fig, "fig7_refined")

# Paired metered and proposed output, ranked by output independently.
d = pd.read_csv(ROOT / "settlement.csv")
d = d[d.SettlementDate.str.startswith("2025")].copy()
profiles = np.load(q / "profiles.npz")
d["Proposed"] = np.repeat(profiles["net"].sum(1), 2)
d = d[d.Volume > 0].copy()
fig, (a, b) = plt.subplots(1, 2, figsize=(8.35, 3.3), gridspec_kw={"wspace": 0.36})
for col, label, co in [("total", "Metered GB", blue), ("Proposed", "Proposed", teal)]:
    g = d.Price.groupby(pd.qcut(d[col].rank(method="first"), 10, labels=False)).mean()
    a.plot(np.arange(1, 11), g, marker="o", ms=4.2, lw=1.7, color=co, label=label)
a.axhline(d.Price.mean(), c=grey, lw=0.85, ls="--")
a.text(0.98, 0.91, "Mean £79.89", transform=a.transAxes, ha="right", color=grey, fontsize=8.4)
a.set_title("A   Price by wind output", loc="left")
a.set(
    xlabel="Output decile   ·   low to high",
    ylabel="Mean index price (£/MWh)",
    xticks=[1, 3, 5, 7, 9, 10],
    ylim=(30, 111),
)
a.grid(axis="y", color=grid, lw=0.6)
a.legend(fontsize=8.5, loc="lower left")
cash = pd.read_csv(q / "price_sites.csv")
v = np.array([cash.node_npv.sum(), cash["tail"].sum(), cash.merchant.sum()]) / 1e3
b.barh(np.arange(3), v, color=[blue, teal, red], height=0.47)
b.axvline(0, color=grey, lw=0.8)
for i, (name, u) in enumerate(
    zip(["Fixed benchmark", "20 years fixed", "Full market exposure"], v)
):
    b.text(
        -0.05 if u > 0 else 0.04,
        i,
        name,
        va="center",
        ha="right" if u > 0 else "left",
        color=ink,
        fontsize=8.4,
    )
    b.text(
        u - 0.075 * np.sign(u),
        i,
        f"{u:+.2f}".replace("-", "−"),
        va="center",
        ha="right" if u > 0 else "left",
        color="white",
        weight="bold",
    )
b.set(
    xlim=(-2.0, 2.02), ylim=(2.57, -0.58), yticks=[], xlabel="NPV (£bn)", xticks=[-2, -1, 0, 1, 2]
)
b.set_title("B   Same mean price, different timing", loc="left", fontsize=9.7)
b.grid(axis="x", color=grid, lw=0.55)
save(fig, "fig10_market")
# Site differences in access and wake loss.
w = pd.read_csv(q / "wake.csv")
ctx = pd.read_csv(q / "context.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 4.2), gridspec_kw={"wspace": 0.25})
j = np.arange(20)
a.hlines(j, 100 * w.wake_fast, 100 * w.wake_slow, color="#8ab8d6", lw=2.1)
a.scatter(100 * w.wake_base, j, c=blue, s=17, zorder=3)
a.set(xlim=(2, 13), xlabel="Wake loss (%)", yticks=j, yticklabels=w.site, ylim=(19.6, -0.7))
a.set_title("A   Wind interaction", loc="left")
b.hlines(j, ctx.haul, ctx.p90, color="#a3d5cb", lw=2.1)
b.scatter(ctx.haul, j, c=teal, s=17, zorder=3)
b.set(
    xlim=(0, max(ctx.p90) * 1.09),
    xlabel="Distance to an A road (km)",
    yticks=j,
    yticklabels=ctx.site,
    ylim=(19.6, -0.7),
)
b.set_title("B   Potential delivery routes", loc="left")
for ax in [a, b]:
    ax.tick_params(axis="y", labelsize=8.4)
    ax.grid(axis="x", color=grid, lw=0.6)
save(fig, "figB2_access")
# Flow and output timing using simultaneous SCOTEX snapshots.
d = pd.read_csv(ROOT / "settlement.csv")
d = d[d.SettlementDate.str.startswith("2025")].copy()
d["injection"] = np.repeat(profiles["net"][:, (c.nation == "Scotland").to_numpy()].sum(1), 2)
d = d.dropna(subset=["Limit_MW", "Flow_MW"])
d["gap"] = (d.Limit_MW - d.Flow_MW) / 1000
d["month"] = pd.to_datetime(d.SettlementDate).dt.month
g = d.groupby("month").gap.quantile([0.25, 0.5, 0.75]).unstack()
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.25), gridspec_kw={"wspace": 0.35})
j = np.arange(1, 13)
a.fill_between(j, g[0.25], g[0.75], fc="#c3e0f0", label="Middle 50%")
a.plot(j, g[0.5], c=blue, marker="o", ms=3.8, label="Median")
a.axhline(0, c=red, ls="--", lw=0.9)
a.set(
    xticks=j,
    xticklabels=list("JFMAMJJASOND"),
    ylabel="Limit less scheduled flow (GW)",
    xlabel="2025",
)
a.legend(loc="lower left", ncols=2, fontsize=8)
a.set_title("A   Day-ahead Scottish export margin", loc="left", fontsize=9.6)
v = pd.read_csv(q / "boundary.csv")
for key, lab, co in [
    ("Geography", "Nine Scottish sites", blue),
    ("Include Eccles", "Plus Eccles pair", red),
]:
    u = v[(v.group == key) & (v.share == 1)]
    b.plot(u.additional_mw / 1000, 100 * u.loss, label=lab, c=co, marker="o", ms=4)
b.set(
    xticks=[0, 1, 2, 3, 4],
    ylim=(0, 79),
    ylabel="Group energy exposed (%)",
    xlabel="Extra transfer assumed (GW)",
)
b.legend(loc="lower left", fontsize=8.4)
b.set_title("B   Full export stress", loc="left")
for ax in [a, b]:
    ax.grid(axis="y", color=grid, lw=0.55)
save(fig, "figD1_grid")
# Direct validation on complete RO years.
panel = pd.read_csv(q / "validation_panel.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(8.35, 3.25), gridspec_kw={"wspace": 0.39})
a.plot([10, 42], [10, 42], c=grey, lw=0.85)
for year, col in zip(range(2022, 2026), [blue, teal, "#8e73b0", red]):
    m = panel[panel.year == year]
    a.scatter(
        m.observed,
        m.physical,
        s=20,
        color=col,
        edgecolor="white",
        linewidths=0.45,
        label=str(year) + "/" + str(year + 1)[-2:],
    )
a.legend(ncols=2, fontsize=7.5, loc="lower right", columnspacing=0.4, handletextpad=0)
a.set(xlim=(10, 42), ylim=(10, 42), xlabel="Observed (%)", ylabel="Hourly model (%)")
a.set_title("A   79 complete farm-years", loc="left")
r = pd.read_csv(q / "errors.csv")
r = r[r.year == "forward"].set_index("method")
names = ["physical", "adjusted", "training_mean", "past_mean", "local"]
labs = ["Hourly wind", "Area offset", "Training mean", "Own history", "Local offset"]
for j, k in enumerate(names):
    val = r.loc[k, "mae"]
    b.barh(j, val, color=blue if j < 3 else teal, height=0.58)
    b.text(val + 0.1, j, f"{val:.2f}", va="center", fontsize=8.8)
b.axhline(2.5, c=grey, lw=0.7, ls=":")
b.set(
    yticks=np.arange(5),
    yticklabels=labs,
    ylim=(4.6, -0.6),
    xlim=(0, 5.65),
    xlabel="Mean absolute error (points)",
)
b.set_title("B   Later years only  ·  58 tests", loc="left")
save(fig, "figE3_panel")

# Figure B4. Zoom in on the largest initial intrusion and count distinct reasons for moves.
from wind_clearance import wind_circles, PROXY_MW, ROTOR_M
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

moves = pd.read_csv(q / "relocations.csv")
worst = moves.loc[moves.centre_gap_m.idxmin(), "site"]
changes = moves.loc[moves.site == worst]
fig, (a, b) = plt.subplots(
    1, 2, figsize=(9.4, 5.6), gridspec_kw={"wspace": 0.23, "width_ratios": [1.17, 1]}
)
x0 = np.floor(changes.x.mean() / 1000) - 4
y0 = np.floor(changes.y.mean() / 1000) - 5
a.set(
    xlim=(x0, x0 + 10),
    ylim=(y0, y0 + 10),
    aspect="equal",
    xlabel="Easting (km)",
    ylabel="Northing (km)",
)
a.set_title("A   " + worst + "   |   Local detail", loc="left", fontsize=12)
a.set_facecolor("#f5f8fb")
for row, col in zip(*np.where(masks[c.site.to_list().index(worst)])):
    a.add_patch(Rectangle((col, 1229 - row), 1, 1, fc="#c6e2ee", ec="white", lw=0.55))
farms = wind_circles(pd.read_csv(ROOT / "onshore.csv"), PROXY_MW, ROTOR_M)
for farm in farms.itertuples():
    x, y = farm.easting_m / 1000, farm.northing_m / 1000
    radius = farm.radius_m / 1000
    if x0 - radius < x < x0 + 10 + radius and y0 - radius < y < y0 + 10 + radius:
        a.add_patch(Circle((x, y), radius, ec="#bc652e", fc="#ffe9cb", lw=1, alpha=0.78))
        a.add_patch(Circle((x, y), radius - 1.0705, ec="#b6814d", fc="#edbf88", lw=0.8))
        a.plot(x, y, marker="+", color="#845122", ms=9, mew=1.5)
loc = dots[dots.site == worst]
a.scatter(loc.x / 1000, loc.y / 1000, s=18, color=ink, lw=0.25, ec="white", zorder=4)
for row in changes.itertuples():
    start = np.array([row.x, row.y]) / 1000
    end = np.array([row.new_x, row.new_y]) / 1000
    a.plot(*start, marker="x", color="#b2390d", ms=7, mew=1.6, zorder=8)
    a.plot(*end, marker="o", color=teal, ms=6, mec="white", mew=0.7, zorder=7)
    if row.move_m > 400:
        a.annotate(
            "",
            end,
            start,
            arrowprops=dict(arrowstyle="->", color=ink, lw=1.4, shrinkA=4, shrinkB=4),
            zorder=9,
        )
a.text(0.93, 0.93, "N ↑", transform=a.transAxes, ha="center", weight="bold", fontsize=11)
a.xaxis.set_major_locator(MultipleLocator(2))
a.yaxis.set_major_locator(MultipleLocator(2))
a.tick_params(labelsize=10)
bar(a, x0 + 0.45, y0 + 0.38, 2)
counts = pd.crosstab(moves.site, moves.reason).reindex(c.site, fill_value=0)
left = np.zeros(len(c))
for reason, colour, label in [
    ("rated", blue, "Rated"),
    ("missing capacity", red, "Proxy"),
    ("rotor", teal, "Rotor"),
]:
    b.barh(c.site, counts[reason], left=left, color=colour, label=label, height=0.68)
    left += counts[reason].to_numpy()
b.invert_yaxis()
b.set(xlim=(0, 13.2), xticks=[0, 3, 6, 9, 12], xlabel="Turbines moved")
b.set_title("B   Moves by additional check", loc="left", fontsize=12, pad=27)
b.legend(
    ncols=3,
    frameon=False,
    loc="lower left",
    bbox_to_anchor=(0, 1.0),
    borderaxespad=0,
    columnspacing=0.9,
    handlelength=1.1,
    fontsize=9.6,
)

b.grid(axis="x", color=grid, lw=0.5)
for j, n in enumerate(left):
    b.text(n + 0.18, j, str(int(n)), va="center", fontsize=9.6)
save(fig, "figB4_buffers")

"""Step 1 - exploratory analysis of existing and planned wind farms (research question 1).

Inputs : REPD Q3 2026, ONS country boundaries, supplied wind-speed grid.
Outputs: figures/fig1_onshore_wind_status.png, figures/fig2_onshore_vs_offshore_density.png,
         tables/01_existing_summary.csv, tables/01_existing_stats.json
"""

import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from esda.moran import Moran
from libpysal.weights import lat2W
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

from config import BNG, DL, FIG, PROVIDED, TAB
from style import (
    AQUA,
    BLUE,
    INK,
    INK2,
    LAND,
    ORANGE,
    SEA,
    SEQ,
    bar_axes,
    base_map,
    load_countries,
    plt,
    scale_bar,
    setup_style,
)
from libpysal.weights import w_subset
from esda.moran import Moran_Local
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

sys.stdout.reconfigure(encoding="utf-8")
setup_style()
MAP_MIN_MW = 20  # smallest project drawn on Figure 1 (all projects are kept in the statistics)
STATUS = {
    "Operational": "Operational",
    "Under Construction": "Under construction",
    "Awaiting Construction": "Planned",
    "Application Submitted": "Planned",
    "Appeal Lodged": "Planned",
}
COL = {"Operational": BLUE, "Under construction": ORANGE, "Planned": AQUA}


def load_repd():
    d = pd.read_csv(DL / "repd_q3_2026.csv", encoding="cp1252", low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    d["mw"] = pd.to_numeric(
        d["Installed Capacity (MWelec)"].astype(str).str.replace(",", ""), errors="coerce"
    )
    d["x"] = pd.to_numeric(d["X-coordinate"].astype(str).str.replace(",", ""), errors="coerce")
    d["y"] = pd.to_numeric(d["Y-coordinate"].astype(str).str.replace(",", ""), errors="coerce")
    d["Country"] = d["Country"].str.strip()
    d["status"] = d["Development Status (short)"].map(STATUS)
    d["year"] = pd.to_datetime(d["Operational"], dayfirst=True, errors="coerce").dt.year
    return d


repd = load_repd()
repd.to_pickle(TAB / "repd_clean.pkl")  # reused by later steps
live = repd[repd.status.notna() & repd.mw.notna() & repd.x.notna()].copy()
on = live[live["Technology Type"] == "Wind Onshore"].copy()
off = live[live["Technology Type"] == "Wind Offshore"].copy()
countries = load_countries()
stats = {}

# ------------------------------------------------------------------ summary numbers
allren = repd[
    (repd["Development Status (short)"] == "Operational")
    & ~repd["Technology Type"].isin(
        [
            "Wind Offshore",
            "Battery",
            "Tidal Stream",
            "Shoreline Wave",
            "Tidal Lagoon",
            "Pumped Storage Hydroelectricity",
            "Hydrogen",
            "Liquid Air Energy Storage",
            "Compressed Air Energy Storage",
            "Flywheels",
            "Fuel Cell (Hydrogen)",
        ]
    )
]
tech = (
    allren.groupby("Technology Type").mw.agg(["count", "sum"]).sort_values("sum", ascending=False)
)
print(
    "Operational onshore renewable capacity in REPD by technology (MW):\n",
    tech.round(0).head(8).to_string(),
)
stats["onshore_renewables_operational_gw"] = round(tech["sum"].sum() / 1000, 1)
stats["tech_share_pct"] = (100 * tech["sum"] / tech["sum"].sum()).round(1).head(6).to_dict()

by = on.pivot_table(index="Country", columns="status", values="mw", aggfunc="sum", fill_value=0)[
    list(COL)
]
by_n = on.pivot_table(
    index="Country", columns="status", values="mw", aggfunc="count", fill_value=0
)[list(COL)]
by.loc["UK"] = by.sum()
by_n.loc["UK"] = by_n.sum()
summary = by.round(0).add_suffix(" (MW)").join(by_n.add_suffix(" (n)"))
summary.to_csv(TAB / "01_existing_summary.csv")
print(summary.to_string())

op = on[on.status == "Operational"]
land_km2 = countries.set_index("country").area / 1e6
stats["onshore_operational_gw"] = round(op.mw.sum() / 1000, 2)
stats["onshore_operational_sites"] = int(len(op))
stats["onshore_under_construction_gw"] = round(
    on[on.status == "Under construction"].mw.sum() / 1000, 2
)
stats["onshore_planned_gw"] = round(on[on.status == "Planned"].mw.sum() / 1000, 2)
stats["offshore_operational_gw"] = round(off[off.status == "Operational"].mw.sum() / 1000, 2)
stats["share_of_operational_capacity_pct"] = (
    (100 * op.groupby("Country").mw.sum() / op.mw.sum()).round(1).to_dict()
)
stats["share_of_uk_land_pct"] = (100 * land_km2 / land_km2.sum()).round(1).to_dict()
stats["operational_mw_per_1000km2"] = (
    (op.groupby("Country").mw.sum() / land_km2 * 1000).round(0).to_dict()
)
stats["size_median_mw"] = float(op.mw.median())
stats["size_mean_mw"] = round(float(op.mw.mean()), 1)
stats["share_sites_below_20mw_pct"] = round(100 * float((op.mw < 20).mean()), 1)
stats["largest_operational"] = op.nlargest(3, "mw")[["Site Name", "mw", "Country"]].values.tolist()
stats["sites_at_least_500mw_any_status"] = int((on.mw >= 500).sum())
stats["mean_size_by_period_mw"] = (
    op.groupby(pd.cut(op.year, [1990, 2005, 2010, 2015, 2020, 2027]))
    .mw.mean()
    .round(1)
    .astype(float)
    .rename(lambda i: f"{i.left + 1}-{i.right}")
    .to_dict()
)
stats["planned_mean_size_mw"] = round(float(on[on.status == "Planned"].mw.mean()), 1)
shown = on[on.mw >= MAP_MIN_MW]
stats["map_threshold_mw"] = MAP_MIN_MW
stats["map_threshold_keeps_sites_pct"] = round(100 * len(shown) / len(on), 1)
stats["map_threshold_keeps_capacity_pct"] = round(100 * shown.mw.sum() / on.mw.sum(), 1)

# clustering of operational onshore sites: Clark-Evans nearest-neighbour ratio (R < 1 = clustered)
xy = op[["x", "y"]].drop_duplicates().to_numpy()
d1 = cKDTree(xy).query(xy, k=2)[0][:, 1]
expected = 0.5 / np.sqrt(len(xy) / (land_km2.sum() * 1e6))
stats["nearest_neighbour_ratio"] = round(float(d1.mean() / expected), 2)
stats["nearest_neighbour_mean_km"] = round(float(d1.mean() / 1000), 1)

# global Moran's I of operational onshore capacity on a 25 km grid (queen contiguity, land cells only)
G = 25_000
gx, gy = np.arange(0, 660_000 + G, G), np.arange(0, 1_230_000 + G, G)
H = np.histogram2d(op.y, op.x, bins=[gy, gx], weights=op.mw)[0]
cx, cy = np.meshgrid(gx[:-1] + G / 2, gy[:-1] + G / 2)
cells = gpd.GeoDataFrame(geometry=gpd.points_from_xy(cx.ravel(), cy.ravel()), crs=BNG)
on_land = (
    cells.sjoin(countries, predicate="within", how="left")
    .groupby(level=0)
    .country.first()
    .notna()
    .to_numpy()
)
w = lat2W(*H.shape, rook=False)
keep = np.flatnonzero(on_land)

ws = w_subset(w, keep.tolist())
ws.transform = "r"
np.random.seed(1)
mi = Moran(H.ravel()[keep], ws, permutations=999)
stats["moran_I_25km"] = round(float(mi.I), 3)
stats["moran_p_sim"] = float(mi.p_sim)

# wind resource at the sites compared with all UK land
if (PROVIDED / "wind_speed_5km.nc").is_file():
    wind = xr.open_dataset(PROVIDED / "wind_speed_5km.nc", engine="h5netcdf")[
        "wind_speed_baseline_median"
    ].mean("season")
    at_sites = wind.sel(
        x=xr.DataArray(op.x.values, dims="p"),
        y=xr.DataArray(op.y.values, dims="p"),
        method="nearest",
    ).values
    ok = ~np.isnan(at_sites)
    stats["wind10m_capacity_weighted_at_sites"] = round(
        float(np.average(at_sites[ok], weights=op.mw.values[ok])), 2
    )
    stats["wind10m_uk_grid_mean"] = round(float(wind.mean()), 2)
    stats["share_capacity_in_top_quartile_wind_pct"] = round(
        100
        * float(
            op.mw.values[ok][at_sites[ok] >= float(wind.quantile(0.75))].sum()
            / op.mw.values[ok].sum()
        ),
        1,
    )
(TAB / "01_existing_stats.json").write_text(
    json.dumps(stats, indent=1, default=str), encoding="utf-8"
)
print(json.dumps(stats, indent=1, default=str))

# ------------------------------------------------------------------ Figure 1: status map
fig = plt.figure(figsize=(7.2, 6.2))
ax = fig.add_axes([0.0, 0.0, 0.56, 1.0])
base_map(ax, countries)


def size(mw):
    return 4 + mw * 0.55  # marker area (pt^2), linear in MW so area is proportional to capacity


for st in ("Planned", "Under construction", "Operational"):
    s = shown[shown.status == st].sort_values("mw", ascending=False)
    ax.scatter(
        s.x,
        s.y,
        s=size(s.mw),
        color=COL[st],
        alpha=0.75,
        edgecolor="white",
        linewidth=0.35,
        zorder=3,
    )
scale_bar(ax)
h = [
    Line2D(
        [],
        [],
        marker="o",
        linestyle="",
        markersize=7,
        markerfacecolor=COL[k],
        markeredgecolor="white",
        label=k,
    )
    for k in COL
]
leg1 = ax.legend(
    handles=h,
    loc="upper left",
    frameon=True,
    framealpha=0.9,
    edgecolor="none",
    title="Status",
    alignment="left",
)
ax.add_artist(leg1)
h2 = [
    Line2D(
        [],
        [],
        marker="o",
        linestyle="",
        markersize=np.sqrt(size(m)),
        markerfacecolor="#9a9a9a",
        markeredgecolor="white",
        label=f"{m} MW",
    )
    for m in (20, 100, 400)
]
ax.legend(
    handles=h2,
    loc="upper right",
    frameon=True,
    framealpha=0.9,
    edgecolor="none",
    title="Capacity",
    labelspacing=1.1,
    borderpad=0.8,
)
for name, (x, y) in {
    "Scotland": (455_000, 890_000),
    "England": (585_000, 520_000),
    "Wales": (165_000, 262_000),
    "Northern\nIreland": (70_000, 455_000),
}.items():
    ax.text(
        x,
        y,
        name,
        fontsize=8.5,
        color=INK2,
        ha="center",
        va="center",
        style="italic",
        zorder=2,
        linespacing=0.95,
    )

axb = fig.add_axes([0.70, 0.56, 0.29, 0.33])
order = ["Scotland", "England", "Wales", "Northern Ireland"]
left = np.zeros(len(order))
for st in COL:
    v = by.loc[order, st].to_numpy() / 1000
    axb.barh(
        order[::-1],
        v[::-1],
        left=left[::-1],
        color=COL[st],
        height=0.62,
        edgecolor="white",
        linewidth=1.0,
    )
    left += v
for i, c in enumerate(order[::-1]):
    axb.text(left[::-1][i] + 0.4, i, f"{left[::-1][i]:.1f}", va="center", fontsize=8.5, color=INK)
bar_axes(axb)
axb.set_xlim(0, left.max() * 1.18)
axb.set_xlabel("Onshore wind capacity (GW), all sizes")
axb.set_title("Capacity by nation and status", loc="left", fontweight="bold")

axc = fig.add_axes([0.70, 0.10, 0.29, 0.30])
bins = [0, 5, 10, 20, 50, 100, 200, 700]
labels = ["<5", "5–10", "10–20", "20–50", "50–100", "100–200", "≥200"]
cnt = pd.cut(op.mw, bins, labels=labels, right=False).value_counts().reindex(labels)
axc.bar(labels, cnt.values, color=BLUE, width=0.7)
for i, v in enumerate(cnt.values):
    axc.text(i, v + 6, str(int(v)), ha="center", fontsize=8, color=INK)
for s in ("top", "right", "left"):
    axc.spines[s].set_visible(False)
axc.set_yticks([])
axc.tick_params(length=0, axis="x", labelrotation=35)
axc.set_xlabel("Project size (MW)")
axc.set_title("Operational projects by size", loc="left", fontweight="bold")
fig.savefig(FIG / "fig1_onshore_wind_status.png")
plt.close(fig)

# ------------------------------------------------------------------ Figure 2: onshore vs offshore capacity density
fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.3), gridspec_kw=dict(wspace=0.04))
ext = (-60_000, 780_000, 0, 1_230_000)
HEX_KM = 30
gridsize = int((ext[1] - ext[0]) / (HEX_KM * 1000))
norm = LogNorm(vmin=10, vmax=4000)
for ax, sub, title in ((axes[0], on, "Onshore wind"), (axes[1], off, "Offshore wind")):
    ax.set_facecolor(SEA)
    countries.plot(ax=ax, color=LAND, edgecolor="#b5b5b5", linewidth=0.4, zorder=1)
    s = sub[sub.status.isin(["Operational", "Under construction"])]
    hb = ax.hexbin(
        s.x,
        s.y,
        C=s.mw,
        reduce_C_function=np.sum,
        gridsize=(gridsize, 24),
        extent=ext,
        cmap=SEQ,
        norm=norm,
        mincnt=1,
        linewidths=0.2,
        edgecolors="white",
        zorder=3,
        alpha=0.95,
    )
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_color("#c2c2c2")
    ax.set_title(
        f"{title}\n{s.mw.sum() / 1000:.1f} GW in {len(s)} projects",
        loc="left",
        fontweight="bold",
        fontsize=8.5,
    )
scale_bar(axes[0])

# third panel: local Moran's I (LISA) of operational onshore capacity on the 25 km grid used for the global statistic

lisa = Moran_Local(H.ravel()[keep], ws, permutations=999, seed=1)
klass = np.zeros(
    H.size, int
)  # 0 = sea, 1 = not significant, 2 = high-high, 3 = low-low, 4 = outlier
klass[keep] = 1
sig = (lisa.p_sim < 0.05) & (np.asarray([ws.cardinalities[a] for a in ws.id_order]) > 0)
print("Moran cells, isolated cells, included MW", len(keep), len(ws.islands), H.ravel()[keep].sum())
klass[keep[sig & (lisa.q == 1)]] = 2
klass[keep[sig & (lisa.q == 3)]] = 3
klass[keep[sig & np.isin(lisa.q, (2, 4))]] = 4
stats["lisa_high_high_cells"] = int((klass == 2).sum())
stats["lisa_low_low_cells"] = int((klass == 3).sum())
stats["lisa_share_of_capacity_in_high_high_pct"] = round(
    100 * float(H.ravel()[klass == 2].sum() / H.sum()), 1
)
(TAB / "01_existing_stats.json").write_text(
    json.dumps(stats, indent=1, default=str), encoding="utf-8"
)
print(
    "LISA: %d high-high cells hold %.0f%% of operational capacity; %d low-low cells"
    % (
        stats["lisa_high_high_cells"],
        stats["lisa_share_of_capacity_in_high_high_pct"],
        stats["lisa_low_low_cells"],
    )
)
ax = axes[2]
ax.set_facecolor(SEA)
lcols = [SEA, "#ecebe6", ORANGE, BLUE, "#9a9a9a"]
ax.imshow(
    klass.reshape(H.shape),
    origin="lower",
    extent=(gx[0], gx[-1], gy[0], gy[-1]),
    cmap=ListedColormap(lcols),
    vmin=-0.5,
    vmax=4.5,
    interpolation="nearest",
    zorder=2,
)
countries.boundary.plot(ax=ax, color="#8f8f8f", linewidth=0.3, zorder=3)
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], ext[3])
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("")
ax.set_ylabel("")
for sp in ax.spines.values():
    sp.set_color("#c2c2c2")
ax.set_title(
    f"Onshore clusters (local Moran)\nglobal I = {mi.I:.2f}, p = {mi.p_sim:.3f}",
    loc="left",
    fontweight="bold",
    fontsize=8.5,
)
ax.legend(
    handles=[
        Patch(facecolor=ORANGE, label="High–high: above average"),
        Patch(facecolor=BLUE, label="Low–low: below average"),
        Patch(facecolor="#9a9a9a", label="Outlier"),
        Patch(facecolor="#ecebe6", edgecolor="#c2c2c2", linewidth=0.4, label="Other land cells"),
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.02),
    frameon=False,
    fontsize=6.8,
    ncol=1,
)
cax = fig.add_axes([0.14, 0.085, 0.48, 0.02])
cb = fig.colorbar(hb, cax=cax, orientation="horizontal")
cb.set_label("Operating and building, MW per hexagon (log scale)", fontsize=7.5)
cb.set_ticks([10, 30, 100, 300, 1000, 3000])
cb.set_ticklabels(["10", "30", "100", "300", "1,000", "3,000"])
cb.outline.set_visible(False)
fig.savefig(FIG / "fig2_onshore_vs_offshore_density.png")
plt.close(fig)
hex_on = on[on.status.isin(["Operational", "Under construction"])]
hex_off = off[off.status.isin(["Operational", "Under construction"])]
print(
    "fig2: onshore mean project %.0f MW, offshore mean project %.0f MW; offshore share of projects north of y=600km: on %.0f%% off %.0f%%"
    % (
        hex_on.mw.mean(),
        hex_off.mw.mean(),
        100 * hex_on[hex_on.y > 600_000].mw.sum() / hex_on.mw.sum(),
        100 * hex_off[hex_off.y > 600_000].mw.sum() / hex_off.mw.sum(),
    )
)
print("saved figures 1 and 2")

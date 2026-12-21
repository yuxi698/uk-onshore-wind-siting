"""Step 4 - turn the suitability surface into 20 wind-farm sites of 500 MW each.

Sites are picked greedily (best site quality first; see siting.py) under two portfolio rules:
  - footprints may not overlap (centres at least 20 km apart);
  - no more than four sites (2 GW) in one region (the ITL1 regions, with Scotland split into its two
    approximate transmission areas, north and south), and at most one in Northern Ireland (separate grid).

The script also builds the alternative portfolios used later:
  - no regional cap; England and Wales only; and a "frontier" of portfolios with 0, 1, ..., 20 Scottish sites;
  - the base rules applied to three other weightings and to the two other wind datasets (sensitivity test).

Outputs: tables/04_sites.csv, tables/04_sites_nocap.csv, tables/04_sites_ew.csv, tables/04_frontier_sites.csv,
         tables/04_sensitivity.csv, outputs/sites.geojson, outputs/site_footprints.npz,
         figures/fig6_sites.png, figures/fig7_sensitivity.png
"""

import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from shapely.geometry import Point

from config import BNG, CELL, DL, FIG, GRID_MIN_KV, NX, NY, OUT, PROVIDED, TAB, X0, Y1
from siting import (
    L,
    N_SITES,
    NATIONS,
    ZONE,
    ZONE_NAMES,
    cell_xy,
    footprint,
    pick,
    same_site,
    site_quality,
)
from style import (
    AQUA,
    BLUE,
    INK,
    INK2,
    ORANGE,
    SEA,
    base_map,
    load_countries,
    plt,
    scale_bar,
    setup_style,
)

sys.stdout.reconfigure(encoding="utf-8")
setup_style()
EXTENT = (X0, X0 + NX * CELL, Y1 - NY * CELL, Y1)
SU = np.load(OUT / "suitability.npz", allow_pickle=True)
schemes = {str(n): SU[f"s{i}"] for i, n in enumerate(SU["names"])}
base = schemes["AHP (base case)"]
admin = gpd.read_file(DL / "ne_admin1_uk.gpkg").to_crs(BNG)
hv = pyogrio.read_dataframe(PROVIDED / "uk_transmission_lines.geojson", columns=["voltage"]).to_crs(
    BNG
)
hv["kv"] = (
    hv.voltage.fillna("0")
    .str.split(";")
    .apply(lambda v: max([float(x) for x in v if x.replace(".", "").isdigit()] or [0]))
    / 1000
)
hv = hv[hv.kv >= GRID_MIN_KV]
hv_tree = hv.sindex


def describe(chosen_sites, s):
    """One row of site characteristics per chosen site, plus the footprint masks."""
    rows, masks = [], []
    for rank, (r, c, qv) in enumerate(chosen_sites, start=1):
        m = footprint(s, r, c)
        masks.append(m)
        rr, cc = np.nonzero(m)
        cx, cy = cell_xy(rr.mean(), cc.mean())  # centroid of the footprint
        pt = Point(cx, cy)
        near = hv.iloc[hv_tree.nearest(pt)[1]]
        j = int(near.distance(pt).values.argmin())
        place = admin.iloc[admin.distance(pt).values.argmin()]["name"]
        rows.append(
            dict(
                rank=rank,
                site=f"S{rank:02d}",
                area=place,
                nation=NATIONS[int(L["nation"][r, c]) - 1],
                region=ZONE_NAMES[int(ZONE[r, c])],
                row=r,
                col=c,
                x=round(cx),
                y=round(cy),
                site_quality=round(qv, 2),
                mean_suitability=round(float(s[m].mean()), 2),
                footprint_km2=int(m.sum()),
                hub_wind_ms=round(float(L["wind_hub"][m].mean()), 2),
                capacity_factor=round(float(L["cf"][m].mean()), 4),
                grid_km=round(float(near.distance(pt).min()) / 1000, 1),
                grid_kv=int(near.kv.values[j]),
                road_km=round(float(L["d_road"][m].mean()), 1),
                slope_deg=round(float(L["slope"][m].mean()), 1),
                residents_5km=int(L["pop5"][m].mean()),
                landscape_km=round(float(L["d_scenic"][m].mean()), 1),
                tree_cover_pct=round(100 * float(L["tree"][m].mean()), 0),
                elevation_m=int(L["elev"][m].mean()),
                peat_pct=round(100 * float(L["peat_share"][m].mean()), 1),
                **{
                    f"score_{k}": round(float(L[f"s_{k}"][m].mean()), 2)
                    for k in ("wind", "grid", "people", "slope", "landscape", "landcover", "road")
                },
            )
        )
    out = pd.DataFrame(rows)
    ll = gpd.GeoSeries(gpd.points_from_xy(out.x, out.y), crs=BNG).to_crs(4326)
    out["lat"], out["lon"] = ll.y.round(3), ll.x.round(3)
    return out, masks


# ------------------------------------------------------------------ base case
quality = site_quality(base)
chosen = pick(quality)
sites, masks = describe(chosen, base)
gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.x, sites.y), crs=BNG).to_crs(
    4326
).to_file(OUT / "sites.geojson", driver="GeoJSON")
np.savez_compressed(OUT / "site_footprints.npz", masks=np.array(masks), quality=quality)
print(
    sites.drop(
        columns=["x", "y", "row", "col"] + [c for c in sites if c.startswith("score_")]
    ).to_string(index=False)
)
print("sites per nation:", sites.nation.value_counts().to_dict())
print("sites per region:", sites.region.value_counts().to_dict())

# ------------------------------------------------------------------ alternative portfolios from the same suitability surface
nocap = pick(quality, cap_regions=False)
describe(nocap, base)[0].to_csv(TAB / "04_sites_nocap.csv", index=False)
ew = pick(quality, skip_nations=("Scotland", "Northern Ireland"))
describe(ew, base)[0].to_csv(TAB / "04_sites_ew.csv", index=False)
front = []
for k in range(N_SITES + 1):  # k = number of Scottish sites allowed; no regional cap otherwise
    d = describe(pick(quality, cap_regions=False, scot_max=k), base)[0]
    d.insert(0, "scot_max", k)
    front.append(d)
pd.concat(front).to_csv(TAB / "04_frontier_sites.csv", index=False)
# a pool of 60 non-overlapping candidates (no caps), used by the robustness script to compare ranking methods
describe(pick(quality, cap_regions=False, n=60), base)[0].to_csv(
    TAB / "04_candidate_pool.csv", index=False
)


# ------------------------------------------------------------------ sensitivity: other rules, other weights, other wind data
def summarise(label, ch, surface=base, variant="B"):
    rws = [
        (
            NATIONS[int(L["nation"][r, c]) - 1],
            float(L["cf_" + variant][footprint(surface, r, c)].mean()),
            float(L["d_grid"][r, c]),
            r,
            c,
        )
        for r, c, _ in ch
    ]
    d = pd.DataFrame(rws, columns=["nation", "cf", "grid", "r", "c"])
    out = dict(
        scenario=label,
        sites=len(d),
        same_as_base=sum(same_site(r, c, chosen) for r, c in zip(d.r, d.c)),
        mean_cf=round(d.cf.mean(), 3),
        mean_grid_km=round(d.grid.mean(), 1),
    )
    out.update({n: int((d.nation == n).sum()) for n in NATIONS})
    return out, d


sens, picks = [], {}
for label, key, ch in [
    ("AHP weights, regional cap (base case)", "Base case", chosen),
    ("AHP weights, no regional cap", "No regional cap", nocap),
    ("AHP weights, England and Wales only", "England and Wales only", ew),
]:
    out, d = summarise(label, ch)
    sens.append(out)
    picks[key] = d
for name, s in schemes.items():
    if name == "AHP (base case)":
        continue
    variant = {"Wind data: supplied only": "A", "Wind data: Global Wind Atlas": "C"}.get(name, "B")
    out, d = summarise(f"{name}, regional cap", pick(site_quality(s)), s, variant)
    sens.append(out)
    picks[name] = d
sens = pd.DataFrame(sens)
sens.to_csv(TAB / "04_sensitivity.csv", index=False)
print(sens.to_string(index=False))
alt = [
    k for k in picks if k not in ("Base case", "No regional cap", "England and Wales only")
]  # runs that keep the base rules
sites["times_reselected"] = [
    sum(same_site(r, c, list(zip(picks[k].r, picks[k].c))) for k in alt) for r, c, _ in chosen
]
sites.to_csv(TAB / "04_sites.csv", index=False)
print(
    f"base sites re-selected in the {len(alt)} runs with other weights or wind data:",
    sites.times_reselected.tolist(),
)

# ------------------------------------------------------------------ Figure 6: the 20 sites
countries = load_countries()
BINS = [1, 2.5, 3.0, 3.5, 4.0, 5.01]
cols = ["#e3effc", "#cce3fd", "#a9cff8", "#84b9f3", "#5fa3ee"]
fig = plt.figure(figsize=(7.2, 6.4))
ax = fig.add_axes([0.0, 0.0, 0.51, 1.0])
ax.set_facecolor(SEA)
ax.imshow(
    np.ma.masked_where(~L["land"], np.zeros((NY, NX))),
    extent=EXTENT,
    cmap=ListedColormap(["#f3f1ec"]),
    interpolation="nearest",
    zorder=2,
)
ax.imshow(
    np.ma.masked_invalid(base),
    extent=EXTENT,
    cmap=ListedColormap(cols),
    norm=BoundaryNorm(BINS, len(cols)),
    interpolation="nearest",
    zorder=3,
)
hv.plot(ax=ax, color="#8a8a8a", linewidth=0.35, zorder=4)
base_map(ax, countries, face="none", edge="#8f8f8f", lw=0.3)
allm = np.any(masks, axis=0)
ax.imshow(
    np.ma.masked_where(~allm, allm.astype(float)),
    extent=EXTENT,
    cmap=ListedColormap([ORANGE]),
    interpolation="nearest",
    zorder=5,
)
placed = []  # each label goes in the direction where it is furthest from other sites and labels
pts = sites[["x", "y"]].to_numpy(dtype=float)
for i, s in sites.reset_index(drop=True).iterrows():
    others = np.vstack([np.delete(pts, i, axis=0)] + ([np.array(placed)] if placed else []))
    best, best_d = None, -1.0
    for ang in np.arange(0, 360, 30):
        lx, ly = s.x + 36_000 * np.cos(np.radians(ang)), s.y + 28_000 * np.sin(np.radians(ang))
        dmin = float(np.hypot(others[:, 0] - lx, others[:, 1] - ly).min())
        if dmin > best_d:
            best, best_d = (lx, ly), dmin
    placed.append(best)
    ax.annotate(
        s.site,
        (s.x, s.y),
        xytext=best,
        fontsize=7.5,
        fontweight="bold",
        color=INK,
        zorder=8,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.5, shrinkA=0, shrinkB=2),
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
    )
scale_bar(ax)
ax.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markersize=7,
            markerfacecolor=ORANGE,
            markeredgecolor="none",
            label="Selected site footprint (100 km²)",
        ),
        Line2D([], [], color="#8a8a8a", linewidth=1, label=f"Transmission line ≥{GRID_MIN_KV} kV"),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markersize=7,
            markerfacecolor="#84b9f3",
            markeredgecolor="none",
            label="Eligible cells (darker = higher score)",
        ),
    ],
    loc="upper left",
    frameon=True,
    framealpha=0.92,
    edgecolor="none",
    fontsize=7.5,
)
axb = fig.add_axes([0.69, 0.06, 0.30, 0.90])
srt = sites.sort_values("rank", ascending=False)
colr = {"Scotland": BLUE, "England": ORANGE, "Wales": AQUA, "Northern Ireland": "#8a8a8a"}
axb.barh(
    srt.site
    + "  "
    + srt.area.str.replace("East Riding of Yorkshire", "East Riding").str.replace(
        "Perthshire and Kinross", "Perth and Kinross"
    ),
    srt.capacity_factor * 100,
    color=[colr[n] for n in srt.nation],
    height=0.66,
)
for j, (_, s) in enumerate(srt.iterrows()):
    axb.text(
        s.capacity_factor * 100 + 0.5,
        j,
        f"{s.capacity_factor * 100:.0f}%",
        va="center",
        fontsize=7.5,
        color=INK,
    )
for sp in ("top", "right", "left"):
    axb.spines[sp].set_visible(False)
axb.tick_params(length=0, labelsize=7.5)
axb.set_xlim(0, sites.capacity_factor.max() * 100 * 1.15)
axb.set_xlabel("Modelled net capacity factor (%)")
axb.set_title("Sites in order of site quality", loc="left", fontweight="bold")
axb.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markersize=6,
            markerfacecolor=c,
            markeredgecolor="none",
            label=n,
        )
        for n, c in colr.items()
        if n in set(sites.nation)
    ],
    loc="upper center",
    bbox_to_anchor=(0.4, -0.07),
    ncol=2,
    frameon=False,
    fontsize=7.5,
)
fig.savefig(FIG / "fig6_sites.png")
plt.close(fig)

# ------------------------------------------------------------------ Figure 7: sensitivity small multiples
titles = {
    "Base case": "Base case",
    "No regional cap": "No regional\ncap",
    "England and Wales only": "England and\nWales only",
    "Equal weights": "Equal\nweights",
    "Techno-economic": "Economic\nweights",
    "Social-environmental": "Social / green\nweights",
    "Wind data: supplied only": "Supplied\nwind only",
    "Wind data: Global Wind Atlas": "Atlas\nonly",
}
fig, axes = plt.subplots(
    1, len(picks), figsize=(8.0, 2.65), gridspec_kw=dict(wspace=0.03, bottom=0.27, top=0.84)
)
for ax, (label, d) in zip(axes, picks.items()):
    base_map(ax, countries, lw=0.2)
    xs, ys = map(np.array, zip(*[cell_xy(r, c) for r, c in zip(d.r, d.c)]))
    kept = np.array([same_site(r, c, chosen) for r, c in zip(d.r, d.c)])
    ax.scatter(xs[kept], ys[kept], s=8, color=BLUE, edgecolor="white", linewidth=0.3, zorder=5)
    ax.scatter(xs[~kept], ys[~kept], s=8, color=ORANGE, edgecolor="white", linewidth=0.3, zorder=6)
    ax.set_title(titles.get(label, label), fontsize=6.4, fontweight="bold")
    ax.text(
        0.5,
        -0.03,
        f"{kept.sum()} of 20\nCF {d.cf.mean() * 100:.1f}%",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.8,
        color=INK2,
    )
fig.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=5,
            markerfacecolor=BLUE,
            markeredgecolor="white",
            label="Within 20 km of a base centre",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=5,
            markerfacecolor=ORANGE,
            markeredgecolor="white",
            label="Further away",
        ),
    ],
    loc="lower center",
    ncol=2,
    frameon=False,
    fontsize=8,
    bbox_to_anchor=(0.5, 0.0),
)
fig.savefig(FIG / "fig7_sensitivity.png")
plt.close(fig)
print("saved sites and figures 6-7")

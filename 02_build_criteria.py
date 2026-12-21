"""Step 2 - turn every dataset into a layer on the common 1 km grid, then build constraints and factor scores.

Wind is handled three ways so that the result does not rest on one dataset:
  A  "supplied"    the Met Office 5 km seasonal means supplied with the brief, smoothed to 1 km;
  B  "downscaled"  the same 5 km values, modulated by the local anomaly from the
                   Global Wind Atlas (relative to a moving 5 by 5 window)  <- MAIN
  C  "GWA"         the Global Wind Atlas alone (annual mean at 100 m).
Each variant is calibrated separately against the measured load factor of the existing fleet (see wind_model.py).

Outputs: outputs/layers.npz, tables/02_constraint_summary.csv, tables/02_factor_table.csv, tables/02_cf_calibration.csv,
         tables/02_cf_validation.csv, figures/fig3_constraints.png, figures/fig4_factor_scores.png, figures/figA1_wind_variants.png
"""

import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import xarray as xr
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from scipy.optimize import brentq

from config import BNG, CELL, DL, FIG, GRID_MIN_KV, NX, NY, OUT, PROVIDED, TAB, X0, Y1
from style import (
    AQUA,
    BLUE,
    INK,
    INK2,
    ORANGE,
    SEA,
    SEQ,
    base_map,
    load_countries,
    plt,
    scale_bar,
    setup_style,
)
from wind_model import (
    FLEET_CLASSES,
    NEW_HUB,
    OBSERVED_FLEET_CF,
    capacity_factor,
    fleet_cf,
    fleet_class,
    to_height,
)

sys.stdout.reconfigure(encoding="utf-8")
setup_style()
T = from_origin(X0, Y1, CELL, CELL)
SHAPE = (NY, NX)
EXTENT = (X0, X0 + NX * CELL, Y1 - NY * CELL, Y1)
MAIN = "B"
VARIANT_NAMES = {
    "A": "Supplied Met Office data",
    "B": "Supplied data, downscaled with GWA",
    "C": "Global Wind Atlas",
}

# ---- thresholds for the exclusion mask (listed in the report, Table 1) ----
MIN_CF = 0.25  # a new farm must at least match the load factor of today's fleet (25%)
MAX_SLOPE_DEG = 10.0  # mean slope of the 1 km cell
MAX_POP_CELL = 25  # residents in the 1 km cell (about ten homes)
MAX_BUILT_SHARE = 0.02  # built-up share of the cell
MAX_WATER_WETLAND = 0.30  # open water + wetland share of the cell
MAX_PROTECTED_SHARE = 0.10  # share of the cell inside a designated site
MAX_PEAT_SHARE = 0.50  # share of the cell on mapped deep / nationally important peat
MAX_GREENBELT_SHARE = 0.50  # share of the cell inside the English Green Belt
AIRPORT_KM = 5.0  # around aerodromes that carry an ICAO or IATA code
WIND_DENSITY = 5.0  # MW per km2, used to size the footprint of existing wind farms
PROTECTED_SKIP = (
    "UNESCO-MAB Biosphere Reserve",
    "Regional Park",
)  # large multi-use zones, not a bar to development
LANDSCAPE = (
    "National Park",
    "Area of Outstanding Natural Beauty",
    "Area Of Outstanding Natural Beauty",
    "National Scenic Area",
)

# ---- factor value functions: raw value that scores 1 (worst) and 5 (best); linear in between ----
FACTORS = {
    "wind": dict(
        label="Wind resource",
        unit="net capacity factor of a modern turbine (%)",
        worst=25,
        best=45,
    ),
    "grid": dict(
        label="Grid proximity", unit=f"distance to a ≥{GRID_MIN_KV} kV line (km)", worst=50, best=0
    ),
    "slope": dict(label="Slope", unit="mean slope (degrees)", worst=10, best=0),
    "people": dict(
        label="Residents nearby", unit="residents within 5 km (log scale)", worst=20_000, best=200
    ),
    "landscape": dict(
        label="Landscape setting", unit="km to National Park, AONB or NSA", worst=0, best=15
    ),
    "landcover": dict(
        label="Land cover", unit="share-weighted class score (1–5)", worst=1, best=5
    ),
    "road": dict(label="Road access", unit="distance to a major road (km)", worst=15, best=0),
}
LC_SCORE = {
    10: 2.0,
    20: 4.0,
    30: 5.0,
    40: 4.0,
    60: 4.0,
    100: 3.0,
}  # tree, shrub, grass, crop, bare, moss; others are constraints
# load factors measured in 2025 (DESNZ, "Regional renewable electricity in 2025", Energy Trends, Sept 2026), used only as a check
OBSERVED_2025 = {"Scotland": 0.241, "England": 0.241, "Wales": 0.260, "Northern Ireland": 0.220}


def score(v, worst, best, log=False):
    if log:
        v, worst, best = np.log10(np.maximum(v, 1)), np.log10(worst), np.log10(best)
    return (1 + 4 * np.clip((v - worst) / (best - worst), 0, 1)).astype("float32")


def burn(geoms, all_touched=True, transform=T, shape=SHAPE):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, "uint8")
    return rasterize(
        geoms,
        out_shape=shape,
        transform=transform,
        all_touched=all_touched,
        fill=0,
        default_value=1,
        dtype="uint8",
    )


def share_of_cell(geoms):
    """Share of every 1 km cell covered by the polygons (rasterised at 200 m, then averaged)."""
    fine = burn(
        geoms, all_touched=False, transform=from_origin(X0, Y1, 200, 200), shape=(NY * 5, NX * 5)
    )
    return fine.reshape(NY, 5, NX, 5).mean(axis=(1, 3)).astype("float32")


def dist_km(mask):
    """Distance from every cell to the nearest True cell, in km."""
    return (ndimage.distance_transform_edt(~mask.astype(bool)) * CELL / 1000).astype("float32")


def disk(radius_cells):
    r = int(np.ceil(radius_cells))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx**2 + yy**2 <= radius_cells**2).astype("float32")


def fill_nearest(a):
    idx = ndimage.distance_transform_edt(np.isnan(a), return_distances=False, return_indices=True)
    return a[tuple(idx)]


# ------------------------------------------------------------------ land, nations, regions
countries = load_countries()
nation_names = ["England", "Northern Ireland", "Scotland", "Wales"]
nation = np.zeros(SHAPE, "uint8")
for i, n in enumerate(nation_names, start=1):
    nation[burn(countries[countries.country == n].geometry, all_touched=False) == 1] = i
land = nation > 0
itl = gpd.read_file(DL / "ons_itl1_2025.geojson").to_crs(BNG)
itl_name_col = [c for c in itl.columns if c.upper().endswith("NM")][0]
region_names = sorted(itl[itl_name_col])
region = np.zeros(SHAPE, "uint8")
for i, n in enumerate(region_names, start=1):
    region[burn(itl[itl[itl_name_col] == n].geometry, all_touched=False) == 1] = i
print(
    "land cells (km2):",
    int(land.sum()),
    {n: int((nation == i + 1).sum()) for i, n in enumerate(nation_names)},
)

# ------------------------------------------------------------------ wind: three variants, each a list of mean-speed fields
ws = xr.open_dataset(PROVIDED / "wind_speed_5km.nc", engine="h5netcdf")[
    "wind_speed_baseline_median"
]
src_t = from_origin(float(ws.x[0]) - 2500, float(ws.y[0]) + 2500, 5000, 5000)
seasons = []
for s in ws.season.values:
    out = np.zeros(SHAPE, "float32")
    reproject(
        fill_nearest(ws.sel(season=s).values.astype("float32")),
        out,
        src_transform=src_t,
        src_crs=BNG,
        dst_transform=T,
        dst_crs=BNG,
        resampling=Resampling.bilinear,
    )
    seasons.append(out)
with rasterio.open(DL / "gwa_wind_speed_100m.tif") as r:
    gwa = np.full(SHAPE, np.nan, "float32")
    reproject(
        rasterio.band(r, 1),
        gwa,
        dst_transform=T,
        dst_crs=BNG,
        resampling=Resampling.average,
        dst_nodata=np.nan,
    )
gwa = fill_nearest(np.where(gwa > 0, gwa, np.nan))
ratio = gwa / ndimage.uniform_filter(
    gwa, size=5, mode="nearest"
)  # fine-scale pattern: cell relative to its 5 km neighbourhood
WIND = {  # variant -> (list of mean-speed fields, height they refer to)
    "A": (seasons, 10),
    "B": ([s * ratio for s in seasons], 10),
    "C": ([gwa], 100),
}

repd = pd.read_pickle(TAB / "repd_clean.pkl")
fleet = repd[
    (repd["Technology Type"] == "Wind Onshore")
    & (repd["Development Status (short)"] == "Operational")
    & repd.x.notna()
    & repd.mw.notna()
]
fr, fc = (
    ((Y1 - fleet.y) // CELL).astype(int).clip(0, NY - 1).to_numpy(),
    ((fleet.x - X0) // CELL).astype(int).clip(0, NX - 1).to_numpy(),
)
cls = fleet_class(pd.to_numeric(fleet["Turbine Capacity (MW)"], errors="coerce").to_numpy())
mw = fleet.mw.to_numpy()
print(
    "fleet classes (share of capacity):",
    {
        FLEET_CLASSES[i][1]: round(float(mw[cls == i].sum() / mw.sum()), 2)
        for i in range(len(FLEET_CLASSES))
    },
)

cal_rows, val_rows, W = [], [], {}
for v, (fields, ref) in WIND.items():

    def modelled(scale, fields=fields, ref=ref):
        return np.mean([fleet_cf(f[fr, fc], ref, cls, scale) for f in fields], axis=0)

    raw_cf = float(np.average(modelled(1.0), weights=mw))
    beta = brentq(lambda sc: np.average(modelled(sc), weights=mw) - OBSERVED_FLEET_CF, 0.3, 3.0)
    hub = np.mean([to_height(f, ref, NEW_HUB) for f in fields], axis=0) * beta
    cf = np.mean(
        [capacity_factor(to_height(f, ref, NEW_HUB) * beta) for f in fields], axis=0
    ).astype("float32")
    W[v] = dict(hub=hub.astype("float32"), cf=cf)
    cal_rows.append(
        dict(
            variant=v,
            name=VARIANT_NAMES[v],
            modelled_fleet_cf_before=round(raw_cf, 3),
            wind_speed_multiplier=round(beta, 3),
            fleet_mean_hub_speed_after=round(
                float(
                    np.average(
                        np.mean([to_height(f[fr, fc], ref, 75) for f in fields], axis=0) * beta,
                        weights=mw,
                    )
                ),
                2,
            ),
            uk_land_mean_cf_new_turbine=round(float(cf[land].mean()), 3),
        )
    )
    fitted = modelled(beta)
    for n in nation_names:
        m = (fleet.Country == n).to_numpy()
        val_rows.append(
            dict(
                variant=v,
                nation=n,
                modelled=round(float(np.average(fitted[m], weights=mw[m])), 3),
                observed_2025=OBSERVED_2025[n],
                fleet_mw=round(float(mw[m].sum())),
            )
        )
cal = pd.DataFrame(cal_rows)
val = pd.DataFrame(val_rows)
cal.to_csv(TAB / "02_cf_calibration.csv", index=False)
val.to_csv(TAB / "02_cf_validation.csv", index=False)
print(cal.to_string(index=False))
print(
    val.pivot(index="nation", columns="variant", values="modelled")
    .join(pd.Series(OBSERVED_2025, name="observed_2025"))
    .to_string()
)
print(
    "agreement of calibrated capacity factors on land: r(A,C) %.2f, r(B,C) %.2f, r(A,B) %.2f"
    % (
        np.corrcoef(W["A"]["cf"][land], W["C"]["cf"][land])[0, 1],
        np.corrcoef(W["B"]["cf"][land], W["C"]["cf"][land])[0, 1],
        np.corrcoef(W["A"]["cf"][land], W["B"]["cf"][land])[0, 1],
    )
)

# ------------------------------------------------------------------ terrain, land cover, population
with rasterio.open(DL / "dem_slope_1km.tif") as r:
    elev, slope, steep = r.read()
slope = np.nan_to_num(slope, nan=0.0)
with rasterio.open(DL / "worldcover_frac_1km.tif") as r:
    lc = {int(d.split("_")[1]): r.read(i + 1) for i, d in enumerate(r.descriptions)}
built, water_wet = lc[50], lc[80] + lc[90]
open_share = sum(lc[c] for c in LC_SCORE)
lc_score = np.where(
    open_share > 0, sum(lc[c] * v for c, v in LC_SCORE.items()) / np.maximum(open_share, 1e-6), 1.0
).astype("float32")
with rasterio.open(DL / "worldpop_gbr_2025_1km.tif") as r:
    pop_src = np.where(r.read(1) < 0, 0, r.read(1)).astype("float32")
    pop = np.zeros(SHAPE, "float32")
    reproject(
        pop_src,
        pop,
        src_transform=r.transform,
        src_crs=r.crs,
        dst_transform=T,
        dst_crs=BNG,
        resampling=Resampling.sum,
    )
pop5 = ndimage.convolve(pop, disk(5), mode="constant")
print("population on grid: %.1f million" % (pop.sum() / 1e6))

# ------------------------------------------------------------------ grid, roads, aerodromes
lines = pyogrio.read_dataframe(
    PROVIDED / "uk_transmission_lines.geojson", columns=["voltage"]
).to_crs(BNG)
lines["kv"] = (
    lines.voltage.fillna("0")
    .str.split(";")
    .apply(lambda v: max([float(x) for x in v if x.replace(".", "").isdigit()] or [0]))
    / 1000
)
hv = lines[lines.kv >= GRID_MIN_KV]
print(
    "transmission lines ≥%d kV: %d segments, %.0f km"
    % (GRID_MIN_KV, len(hv), hv.length.sum() / 1000)
)
d_grid = dist_km(burn(hv.geometry))
roads = pyogrio.read_dataframe(DL / "ne_roads_uk.gpkg").to_crs(BNG)
d_road = dist_km(burn(roads.geometry))
aero = gpd.read_file(DL / "osm_aerodromes.geojson").to_crs(BNG)
aero = aero[aero.icao.notna() | aero.iata.notna()]
d_air = dist_km(burn(aero.geometry))
print("aerodromes with an ICAO/IATA code:", len(aero))

# ------------------------------------------------------------------ designations, peat, Green Belt
wd = pyogrio.read_dataframe(DL / "wdpa_gbr.gpkg").to_crs(BNG)
wd = wd[(wd.realm != "Marine") & ~wd.desig_eng.isin(PROTECTED_SKIP)]
prot_share = share_of_cell(wd.geometry.buffer(0))
scenic = wd[wd.desig_eng.isin(LANDSCAPE)]
d_scenic = dist_km(burn(scenic.geometry.buffer(0), all_touched=False))
peat_share = np.zeros(SHAPE, "float32")
for f in ("peat_scotland", "peat_england", "peat_wales"):
    g = pyogrio.read_dataframe(DL / f"{f}.gpkg").to_crs(BNG)
    sh = share_of_cell(g.geometry.make_valid())
    print("  %s: %.0f km2 on the grid" % (f, sh.sum()))
    peat_share = np.maximum(peat_share, sh)
green_share = share_of_cell(
    pyogrio.read_dataframe(DL / "green_belt_england.gpkg").to_crs(BNG).geometry.make_valid()
)
print(
    "designated sites used: %d (landscape designations: %d); designated %.1f%%, peat %.1f%%, Green Belt %.1f%% of UK land"
    % (
        len(wd),
        len(scenic),
        100 * prot_share[land].mean(),
        100 * peat_share[land].mean(),
        100 * green_share[land].mean(),
    )
)

# ------------------------------------------------------------------ existing and consented wind farms
ex = repd[
    (repd["Technology Type"] == "Wind Onshore")
    & repd["Development Status (short)"].isin(
        ["Operational", "Under Construction", "Awaiting Construction"]
    )
    & repd.x.notna()
    & repd.mw.notna()
]
radius = (
    np.sqrt(ex.mw / WIND_DENSITY / np.pi) * 1000 + 1000
)  # footprint radius plus a 1 km separation
existing = burn(
    gpd.GeoSeries(gpd.points_from_xy(ex.x, ex.y), crs=BNG).buffer(radius.values), all_touched=False
).astype(bool)

# ------------------------------------------------------------------ exclusion mask (wind differs by variant, the rest is shared)
COMMON = {  # name -> boolean layer (True = excluded), in the order they are reported
    "Mean slope above %d°" % MAX_SLOPE_DEG: slope > MAX_SLOPE_DEG,
    "Designated nature or landscape site": prot_share > MAX_PROTECTED_SHARE,
    "Mapped peat (GB)": peat_share > MAX_PEAT_SHARE,
    "Green Belt (England)": green_share > MAX_GREENBELT_SHARE,
    "Settlement (residents or built-up land)": (pop > MAX_POP_CELL) | (built > MAX_BUILT_SHARE),
    "Open water or wetland": water_wet > MAX_WATER_WETLAND,
    "Within %d km of an aerodrome" % AIRPORT_KM: d_air <= AIRPORT_KM,
    "Existing or consented wind farm": existing,
}
WIND_NAME = "Capacity factor below %d%%" % (100 * MIN_CF)
common_excl = np.any(list(COMMON.values()), axis=0)
for v in W:
    W[v]["avail"] = land & ~common_excl & (W[v]["cf"] >= MIN_CF)
    W[v]["s_wind"] = score(W[v]["cf"] * 100, FACTORS["wind"]["worst"], FACTORS["wind"]["best"])
    print(
        "developable land, variant %s: %d km2 (%.1f%%)"
        % (v, W[v]["avail"].sum(), 100 * W[v]["avail"].sum() / land.sum())
    )
C = {WIND_NAME: W[MAIN]["cf"] < MIN_CF, **COMMON}
avail = W[MAIN]["avail"]
first = np.zeros(SHAPE, "uint8")  # which constraint removes the cell first (for the map)
rows = []
for i, (name, m) in enumerate(C.items(), start=1):
    m = m & land
    first[(first == 0) & m] = i
    rows.append(
        dict(
            constraint=name,
            km2=int(m.sum()),
            share_of_land_pct=round(100 * m.sum() / land.sum(), 1),
            only_this_km2=int(
                (m & ~np.any([x & land for k, x in C.items() if k != name], axis=0)).sum()
            ),
        )
    )
excluded = land & ~avail
rows.append(
    dict(
        constraint="Any constraint",
        km2=int(excluded.sum()),
        share_of_land_pct=round(100 * excluded.sum() / land.sum(), 1),
    )
)
rows.append(
    dict(
        constraint="Developable land",
        km2=int(avail.sum()),
        share_of_land_pct=round(100 * avail.sum() / land.sum(), 1),
    )
)
con = pd.DataFrame(rows)
for i, n in enumerate(nation_names, start=1):
    con.loc[len(con)] = dict(
        constraint=f"Developable land: {n}",
        km2=int((avail & (nation == i)).sum()),
        share_of_land_pct=round(100 * (avail & (nation == i)).sum() / (nation == i).sum(), 1),
    )
con.to_csv(TAB / "02_constraint_summary.csv", index=False)
print(con.to_string(index=False))

# ------------------------------------------------------------------ factor scores (1 = worst, 5 = best)
raw = dict(
    wind=W[MAIN]["cf"] * 100,
    grid=d_grid,
    slope=slope,
    people=pop5,
    landscape=d_scenic,
    landcover=lc_score,
    road=d_road,
)
S = {k: score(raw[k], f["worst"], f["best"], log=(k == "people")) for k, f in FACTORS.items()}
ft = pd.DataFrame(
    [
        dict(
            factor=f["label"],
            measure=f["unit"],
            scores_1_at=f["worst"],
            scores_5_at=f["best"],
            mean_score_developable=round(float(S[k][avail].mean()), 2),
        )
        for k, f in FACTORS.items()
    ]
)
ft.to_csv(TAB / "02_factor_table.csv", index=False)
print(ft.to_string(index=False))

np.savez_compressed(
    OUT / "layers.npz",
    land=land,
    nation=nation,
    region=region,
    avail=avail,
    first=first,
    wind_hub=W[MAIN]["hub"],
    cf=W[MAIN]["cf"],
    slope=slope,
    elev=np.nan_to_num(elev),
    pop=pop,
    pop5=pop5,
    d_grid=d_grid,
    d_road=d_road,
    d_air=d_air,
    d_scenic=d_scenic,
    prot_share=prot_share,
    peat_share=peat_share,
    green_share=green_share,
    lc_score=lc_score,
    tree=lc[10],
    existing=existing,
    **{f"s_{k}": v for k, v in S.items()},
    **{f"{key}_{v}": W[v][key] for v in W for key in ("cf", "hub", "avail", "s_wind")},
)
(TAB / "02_names.txt").write_text(
    "nations="
    + "|".join(nation_names)
    + "\nregions="
    + "|".join(region_names)
    + f"\nmain_wind={MAIN}",
    encoding="utf-8",
)

# ------------------------------------------------------------------ Figure 3: constraints
cols = [
    "#f3f1ec",
    "#84b9f3",
    "#8a6d3b",
    "#00b894",
    "#5b3a1e",
    "#b5d99c",
    "#ec4647",
    "#257de0",
    "#f2a600",
    "#6a4ce2",
]
fig = plt.figure(figsize=(7.2, 5.6))
ax = fig.add_axes([0.0, 0.0, 0.5, 1.0])
ax.set_facecolor(SEA)
ax.imshow(
    np.ma.masked_where(~land, first),
    extent=EXTENT,
    cmap=ListedColormap(cols),
    vmin=-0.5,
    vmax=len(cols) - 0.5,
    interpolation="nearest",
    zorder=2,
)
countries.boundary.plot(ax=ax, color="#8f8f8f", linewidth=0.3, zorder=3)
base_map(ax, countries, face="none", edge="none")
scale_bar(ax)
ax.text(0.075, 0.94, "N ↑", transform=ax.transAxes, weight="bold", fontsize=11, color="#10324e")
names = [
    "Eligible land",
    "Low wind yield",
    "Steep terrain",
    "Designated land",
    "Peat (GB)",
    "Green Belt (England)",
    "Settlement",
    "Water or wetland",
    "Aerodrome",
    "Existing or consented wind",
]
ax2 = fig.add_axes([0.48, 0.43, 0.50, 0.55])
ax2.axis("off")
ax2.legend(
    handles=[
        Patch(facecolor=cols[i], edgecolor="#b5b5b5", linewidth=0.4, label=n)
        for i, n in enumerate(names)
    ],
    loc="upper left",
    frameon=False,
    title="First exclusion in screening order",
    alignment="left",
    fontsize=10.6,
    labelspacing=0.34,
    borderpad=0.2,
    title_fontsize=11.2,
)
ax3 = fig.add_axes([0.66, 0.08, 0.31, 0.28])
dv = [100 * (avail & (nation == i)).sum() / (nation == i).sum() for i in range(1, 5)]
order = np.argsort(dv)
ax3.barh([nation_names[i] for i in order], [dv[i] for i in order], color=BLUE, height=0.6)
for j, i in enumerate(order):
    ax3.text(
        dv[i] + 0.5,
        j,
        f"{dv[i]:.0f}%  ({(avail & (nation == i + 1)).sum():,} km²)",
        va="center",
        fontsize=9.8,
        color=INK,
    )
for sp in ("top", "right", "left", "bottom"):
    ax3.spines[sp].set_visible(False)
ax3.set_xticks([])
ax3.tick_params(length=0, labelsize=9.8)
ax3.set_xlim(0, max(dv) * 2.1)
ax3.set_title("Eligible share of land", loc="left", fontweight="bold")
fig.savefig(FIG / "fig3_constraints.png")
plt.close(fig)

# ------------------------------------------------------------------ Figure 4: the seven factor scores
fig, axes = plt.subplots(2, 4, figsize=(7.6, 7.45), gridspec_kw=dict(wspace=0.045, hspace=0.30))
for ax, (k, f) in zip(axes.ravel(), FACTORS.items()):
    ax.set_facecolor(SEA)
    im = ax.imshow(
        np.ma.masked_where(~land, S[k]),
        extent=EXTENT,
        cmap=SEQ,
        vmin=1,
        vmax=5,
        interpolation="nearest",
        zorder=2,
    )
    base_map(ax, countries, face="none", edge="#8f8f8f", lw=0.2)
    ax.set_title(f["label"], loc="left", fontweight="bold", fontsize=10.4, color="#10324e")
    unit = dict(
        wind="Net CF (%)",
        grid="Line ≥275 kV (km)",
        slope="Mean slope (°)",
        people="Within 5 km (log)",
        landscape="Scenic area (km)",
        landcover="Area-weighted",
        road="Major road (km)",
    )[k]
    ax.set_xlabel(
        f"{unit}\n{f['worst']:,g} to {f['best']:,g}", fontsize=9.1, color="#26435a", labelpad=3
    )
axl = axes.ravel()[-1]
axl.axis("off")
cax = axl.inset_axes([0.08, 0.55, 0.84, 0.06])
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_label("Suitability score\n1 low to 5 high", fontsize=10.5, weight="bold")
axl.text(0.5, 0.91, "N ↑", ha="center", fontsize=12, weight="bold", transform=axl.transAxes)
axl.plot(
    [0.5 - 100 / 680, 0.5 + 100 / 680],
    [0.79, 0.79],
    transform=axl.transAxes,
    color="#10324e",
    lw=2.2,
)
axl.text(0.5, 0.735, "200 km", ha="center", fontsize=10, transform=axl.transAxes)
axl.text(
    0.5,
    0.16,
    "British National Grid\n1 km cells",
    ha="center",
    fontsize=9.4,
    transform=axl.transAxes,
)
cb.set_ticks([1, 2, 3, 4, 5])
cb.outline.set_visible(False)
fig.savefig(FIG / "fig4_factor_scores.png")
plt.close(fig)

# ------------------------------------------------------------------ Appendix figure: the three wind variants and the nation check
fig = plt.figure(figsize=(7.2, 4.3))
for j, v in enumerate("ABC"):
    ax = fig.add_axes([0.0 + j * 0.215, 0.10, 0.21, 0.80])
    ax.set_facecolor(SEA)
    im = ax.imshow(
        np.ma.masked_where(~land, W[v]["cf"] * 100),
        extent=EXTENT,
        cmap=SEQ,
        vmin=15,
        vmax=50,
        interpolation="nearest",
        zorder=2,
    )
    base_map(ax, countries, face="none", edge="#8f8f8f", lw=0.2)
    ax.set_title(
        {"A": "A. Supplied wind", "B": "B. Local adjustment", "C": "C. Atlas only"}[v],
        fontsize=7,
        fontweight="bold",
        loc="left",
    )
    ax.set_xlabel(
        f"wind-speed multiplier {cal.wind_speed_multiplier[j]:.2f}", fontsize=7.5, color=INK2
    )
cax = fig.add_axes([0.02, 0.045, 0.60, 0.02])
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_label("Calibrated net capacity factor of the modern turbine (%)", fontsize=8)
cb.outline.set_visible(False)
axv = fig.add_axes([0.74, 0.22, 0.25, 0.62])
x = np.arange(len(nation_names))
for j, (v, c) in enumerate(zip("ABC", (BLUE, ORANGE, AQUA))):
    d = val[val.variant == v].set_index("nation").loc[nation_names]
    axv.bar(x + (j - 1) * 0.22, d.modelled * 100, width=0.2, color=c, label=f"Model {v}")
axv.scatter(
    x,
    [OBSERVED_2025[n] * 100 for n in nation_names],
    marker="_",
    s=260,
    color=INK,
    linewidth=1.8,
    zorder=5,
    label="Measured 2025",
)
axv.set_xticks(x)
axv.set_xticklabels(["England", "N. Ireland", "Scotland", "Wales"], fontsize=7.5, rotation=20)
for sp in ("top", "right"):
    axv.spines[sp].set_visible(False)
axv.set_ylabel("Fleet load factor (%)")
axv.set_ylim(0, 34)
axv.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
fig.savefig(FIG / "figA1_wind_variants.png")
plt.close(fig)
print("saved layers.npz, figures 3-4 and A1")

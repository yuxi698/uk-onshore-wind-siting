"""Catalogue connected footprints, including a check against NESO grid supply points.
Supported by National Energy SO Open Data. See SOURCES.md for all sources.
"""

import heapq
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
import shapely
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from config import OUT, ROOT, DL, PROVIDED, BNG
from siting import ZONE, ZONE_NAMES, NATIONS, L, DISK

dest = OUT / "final"
dest.mkdir(exist_ok=True)
baseline = OUT / "baseline"
ref = pd.read_csv(baseline / "projects.csv")
score = np.load(OUT / "suitability.npz")["s0"]
valid = np.load(baseline / "viability.npz")["connected"]
welsh = np.load(ROOT / "wales_screen.npz")["policy17"]
gsp = pd.read_csv(ROOT / "grid_points.csv")
tr = pyogrio.read_dataframe(PROVIDED / "uk_transmission_lines.geojson", columns=["voltage"]).to_crs(
    BNG
)
kv = (
    tr.voltage.fillna("0")
    .str.split(";")
    .apply(lambda v: max([float(i) for i in v if i.replace(".", "").isdigit()] or [0]))
    / 1000
)
hv = tr[kv >= 275]
tree = shapely.STRtree(hv.geometry.to_numpy())


def km(pts):
    ij, ds = tree.query_nearest(pts, return_distance=True, all_matches=False)
    return ds[np.argsort(ij[0])] / 1000


gs = gpd.GeoSeries(gpd.points_from_xy(gsp.gsp_lon, gsp.gsp_lat), crs=4326).to_crs(BNG)
gsp["east"] = gs.x / 1000
gsp["north"] = gs.y / 1000
gsp["km_line"] = km(gs.to_numpy())
gsp.to_csv(dest / "gsp_check.csv", index=False)


def grow(s):
    lab, n = ndi.label(np.isfinite(s) & (DISK > 0))
    allowed = np.bincount(lab.ravel(), minlength=n + 1) >= 100
    allowed[0] = False
    yes = allowed[lab]
    i, j = np.unravel_index(np.where(yes, s, -np.inf).argmax(), s.shape)
    heap = [(-s[i, j], i, j)]
    m = np.zeros_like(yes)
    k = 0
    while k < 100:
        _, i, j = heapq.heappop(heap)
        if m[i, j]:
            continue
        m[i, j] = 1
        k += 1
        for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= u < 21 and 0 <= v < 21 and yes[u, v] and not m[u, v]:
                heapq.heappush(heap, (-s[u, v], u, v))
    return np.where(m)


# Vary the priority used to seed and grow a parcel, leaving the original AHP score for appraisal.
# All three rules use the same eligible grid and the same connectivity requirement.
yr0, xr0 = np.where(valid)
yr = np.tile(yr0, 3)
xr = np.tile(xr0, 3)
cells = []
for alpha in (0.0, 0.5, 1.0):
    field = np.where(np.isfinite(score), (1 - alpha) * score + alpha * L["s_wind"], np.nan)
    pad = np.pad(field, 10, constant_values=np.nan)
    for y, x in zip(yr0, xr0):
        a, b = grow(pad[y : y + 21, x : x + 21])
        cells.append(np.ravel_multi_index((a + y - 10, b + x - 10), valid.shape))
    print("Growth complete", alpha, flush=True)
ix = np.asarray(cells, dtype="int32")
np.save(dest / "cells.npy", ix)
rr, cc = np.unravel_index(ix, valid.shape)
x = cc.mean(1) + 0.5
y = 1229.5 - rr.mean(1)
pts = gpd.GeoSeries(gpd.points_from_xy(x * 1000, y * 1000), crs=BNG)
ll = pts.to_crs(4326)
admin = gpd.read_file(DL / "ne_admin1_uk.gpkg").to_crs(BNG)
order, ad = shapely.STRtree(admin.geometry.to_numpy()).query_nearest(
    pts.to_numpy(), all_matches=False
)


def avg(key):
    return L[key].ravel()[ix].mean(1)


A = (1 - 1.076**-25) / 0.076
d = pd.DataFrame(
    dict(
        row=yr,
        col=xr,
        east=x,
        north=y,
        lat=ll.y,
        lon=ll.x,
        zone=[ZONE_NAMES.get(a, "Unassigned") for a in ZONE[yr, xr]],
        nation=[NATIONS[k - 1] for k in L["nation"][yr, xr]],
        area=admin.name.to_numpy()[ad[np.argsort(order)]],
        cf=np.round(avg("cf_B").astype(float), 4),
        line_km=np.round(km(pts.to_numpy()), 1),
        mean_score=score.ravel()[ix].mean(1),
        min_score=score.ravel()[ix].min(1),
        peat=100 * avg("peat_share"),
        people5=avg("pop5"),
        slope=avg("slope"),
        scenic_km=avg("d_scenic"),
        road_km=avg("d_road"),
        people_in=100 * avg("pop"),
        welsh_cells=welsh.ravel()[ix].sum(1),
        high=(score.ravel()[ix] >= 3.5).sum(1),
        same_nation=(L["nation"].ravel()[ix] == L["nation"][yr, xr, None]).sum(1),
        same_zone=(ZONE.ravel()[ix] == ZONE[yr, xr, None]).sum(1),
    )
)
for tol in [1, 2, 5, 999]:
    h = gsp[gsp.km_line <= tol].reset_index(drop=True)
    dist, j = cKDTree(h[["east", "north"]]).query(d[["east", "north"]])
    d["gsp" + str(tol)] = h.gsp_name.to_numpy()[j]
    d["km" + str(tol)] = dist
    if tol == 2:
        d["station"] = h.region_name.to_numpy()[j]
    print("nodes retained within", tol, "km:", len(h))


def val(length, scale=1.0, price=72.24):
    return (
        (d.cf * 4380 * scale * price / 1000 - 19.95) * A - 848 - 2.08 * length - 15.95 / 1.076**25
    )


d["npv"] = val(d.line_km)
d["node_npv"] = val(1.25 * d.km2)
d["downside"] = val(1.25 * d.km2, 1, 67.60)
d["weak"] = val(1.25 * d.km2, 0.9)
d["alpha"] = np.repeat([0.0, 0.5, 1.0], len(yr0))
d["id"] = d.index
d = d.merge(ref[["site", "row", "col"]], on=["row", "col"], how="left")
d.loc[d.alpha != 0, "site"] = pd.NA
assert (d.id == np.arange(len(d))).all()
orig = d[d.site.notna()].sort_values("site")
assert np.allclose(orig.npv, ref.npv_m, atol=1e-4)
masks = np.load(OUT / "connected_footprints.npz")["masks"]
for j, i in enumerate(orig.id):
    assert np.array_equal(ix[i], np.flatnonzero(masks[j]))
fixed = orig[orig.npv > 0]
d["fixed_clearance"] = cKDTree(fixed[["row", "col"]]).query(d[["row", "col"]])[0]
d["old_clearance"] = cKDTree(orig[["row", "col"]]).query(d[["row", "col"]])[0]
d["clear15"] = cKDTree(orig.loc[orig.node_npv > 0, ["row", "col"]]).query(d[["row", "col"]])[0]
d["cf_A"] = avg("cf_A")
d["cf_C"] = avg("cf_C")
d["complete_A"] = (L["avail_A"].ravel()[ix]).sum(1)
d["complete_C"] = (L["avail_C"].ravel()[ix]).sum(1)
d.to_csv(dest / "catalogue.csv", index=False)
print("Connected catalogue verified.", len(d))

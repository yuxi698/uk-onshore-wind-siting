"""Optional local checks. File names and versions are in SOURCES.md."""

from pathlib import Path
import numpy as np
import pandas as pd
import zipfile
import sys
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter
import pyogrio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
import geopandas as gp

if len(sys.argv) != 5:
    raise SystemExit(
        "Run from a completed calculation. Pass a full GIS directory the UPRN zip, a folder of local extracts and the Code-Point zip as arguments."
    )
full = Path(sys.argv[1])
d = Path("outputs/final")
cells = np.load(d / "cells.npy")
k = np.unique(cells)
y, x = np.unravel_index(k, (1230, 660))
halo = np.zeros((1230, 660), bool)
halo[y, x] = True
halo = maximum_filter(halo, size=3)
z = zipfile.ZipFile(sys.argv[2])
points = []
n = 0
with z.open(next(p for p in z.namelist() if p.endswith(".csv"))) as f:
    for t in pd.read_csv(f, usecols=["X_COORDINATE", "Y_COORDINATE"], chunksize=500000):
        n += len(t)
        xy = t.to_numpy()
        rr, cc = 1229 - np.floor(xy[:, 1] / 1000).astype(int), np.floor(xy[:, 0] / 1000).astype(int)
        ok = (
            (rr >= 0)
            & (rr < 1230)
            & (cc >= 0)
            & (cc < 660)
            & halo[rr.clip(0, 1229), cc.clip(0, 659)]
        )
        points.append(xy[ok])
pts = np.concatenate(points)
print("OS points", n, "neighbourhood", len(pts), flush=True)
cKD = cKDTree(pts)
counts = np.zeros((1230, 660), "int32")
np.add.at(
    counts,
    (1229 - np.floor(pts[:, 1] / 1000).astype(int), np.floor(pts[:, 0] / 1000).astype(int)),
    1,
)
g = np.stack([x * 1000 + 500, 1229500 - y * 1000], axis=1)
dx, dy = np.meshgrid(np.arange(-450, 500, 100), np.arange(-450, 500, 100))
micro = (g[:, None, :] + np.stack([dx.ravel(), dy.ravel()], axis=1)).reshape(-1, 2)
dst = cKD.query(micro, workers=4, distance_upper_bound=751)[0].reshape(-1, 100)
q = pd.DataFrame({"index": k, "refs": counts[y, x]})
for r in [250, 500, 750]:
    q["open" + str(r)] = (dst >= r).sum(1)
# Re-aggregate environmental exposure without exporting original geometries.
L = dict(np.load(full / "outputs/layers.npz"))
q["protected_pct"] = L["prot_share"][y, x] * 100
idx = np.searchsorted(k, cells)
out = pd.DataFrame({"id": np.arange(len(idx))})
for col in ["refs", "open250", "open500", "open750", "protected_pct"]:
    v = q[col].to_numpy()[idx]
    out[col] = v.sum(1) if col == "refs" else v.mean(1).round(4)

dst = dst.ravel()
wd = pyogrio.read_dataframe(
    full / "datasets/downloaded/wdpa_gbr.gpkg", columns=["desig_eng", "realm"]
).to_crs(27700)
wd = wd[
    (wd.realm != "Marine") & ~wd.desig_eng.isin(["UNESCO-MAB Biosphere Reserve", "Regional Park"])
]
rx = (micro[:, 0] // 100).astype(int)
ry = (micro[:, 1] // 100).astype(int)
geometries = wd.geometry.buffer(0)
geometries = geometries[~geometries.is_empty & ~shapely.is_missing(geometries.to_numpy())]
eco = rasterize(
    geometries,
    out_shape=(12300, 6600),
    transform=from_origin(0, 1230000, 100, 100),
    dtype="uint8",
)
clear = eco[12299 - ry, rx] == 0
print("clear", np.mean(clear), flush=True)


outdir = Path("outputs/spatial_check")
outdir.mkdir(exist_ok=True)
x = Path(sys.argv[3])
layout = pd.read_csv("outputs/evidence/layout.csv")
en = (
    pyogrio.read_dataframe(x / "engspa.geojson")
    .to_crs(27700)
    .rename(columns={"SPA_CODE": "code", "SPA_NAME": "name"})
)
sc = (
    pyogrio.read_dataframe(x / "scot/SPA_SCOTLAND.gpkg")
    .to_crs(27700)
    .rename(columns={"EUROPEAN_C": "code", "NAME": "name"})
)
sp = gp.GeoDataFrame(
    pd.concat([a[["code", "name", "geometry"]] for a in [en, sc]], ignore_index=True)
)
sp.geometry = sp.geometry.make_valid()
geos = sp.geometry.to_numpy()
sp = sp.dissolve(by="code").reset_index()
birds = pd.read_csv(x / "interests.csv").dropna(subset=["Common_name"])
print("SPA codes", sp.shape, sp.code.isin(birds.SITE_CODE).sum(), flush=True)
rows = []
for site, t in layout.groupby("site"):
    pts = shapely.points(t.x, t.y)
    s = sp.copy()
    s["km"] = s.geometry.distance(shapely.multipoints(pts)) / 1000
    for r in s.sort_values("km").head(30).itertuples():
        if r.km > 30 and any(a[0] == site for a in rows):
            break
        names = sorted(set(birds[birds.SITE_CODE == r.code].Common_name))
        dist = shapely.distance(pts, r.geometry)
        rows.append(
            [
                site,
                r.code,
                r.name,
                round(r.km, 4),
                sum(dist <= 2000),
                sum(dist <= 5000),
                sum(dist <= 10000),
                sum(dist <= 20000),
                "|".join(names),
            ]
        )
s = pd.DataFrame(
    rows,
    columns=[
        "site",
        "code",
        "spa_name",
        "km",
        "within2",
        "within5",
        "within10",
        "within20",
        "qualifying",
    ],
)
s.to_csv(outdir / "spa_check.csv", index=False)
print(
    s.groupby("site", sort=False).first()[["spa_name", "km", "within2", "within5"]].to_string(),
    flush=True,
)
print("missing species", s[s.qualifying == ""].code.unique(), flush=True)
z = zipfile.ZipFile(sys.argv[4])
dom = pd.read_csv(x / "pcdom.csv")
dom["pc"] = dom.Postcode.str.replace(" ", "", regex=False)
postal = pd.concat(
    [
        pd.read_csv(z.open(f), header=None, usecols=[0, 2, 3], names=["pc", "x", "y"])
        for f in z.namelist()
        if f.startswith("Data/CSV/") and f.endswith(".csv")
    ],
    ignore_index=True,
)
postal["pc"] = postal.pc.str.replace(" ", "", regex=False)
hh = dom.merge(postal, on="pc", validate="one_to_one")
print("Match", len(hh), len(dom), hh.Count.sum(), dom.Count.sum(), flush=True)
nrs = pyogrio.read_dataframe(next((x / "ps").rglob("*.shp")))
sc = pd.DataFrame(dict(x=nrs.geometry.x, y=nrs.geometry.y, Count=nrs.HHcount))
w = (
    pd.concat([hh[["x", "y", "Count"]], sc], ignore_index=True)
    .query("Count>0 and x>0 and y>0")
    .reset_index(drop=True)
)
points = w[["x", "y"]].to_numpy()
ds = cKDTree(points)
p = []
for site, t in layout.groupby("site"):
    xy = t[["x", "y"]].to_numpy()
    distance = ds.query(xy)[0]
    ix = np.unique(np.concatenate(ds.query_ball_point(xy, 1000)).astype(int))
    near = cKDTree(xy).query(points[ix])[0]
    row = dict(site=site)
    for d in [250, 500, 750, 1000]:
        check = near <= d
        row["hh" + str(d)] = w.Count.to_numpy()[ix[check]].sum()
        row["pc" + str(d)] = check.sum()
        row["turb" + str(d)] = (distance <= d).sum()
    p.append(row)
a = pd.DataFrame(p)
a.to_csv(outdir / "residents.csv", index=False)
print(a[["site", "hh500", "turb500", "pc500", "hh1000"]].to_string(index=False))

assert a.hh500.sum() == 0 and s.km.min() > 1

xy = micro
c = np.load("outputs/recommended/final_cells.npz")
out = []
for site, cells in zip(c["site"], c["cells"]):
    j = (np.searchsorted(k, cells)[:, None] * 100 + np.arange(100)).ravel()
    j = j[clear[j] & (dst[j] >= 250)]
    u = xy[j]
    ok = ds.query(u)[0] > 500
    u = u[ok]
    out.append(pd.DataFrame(dict(site=site, x=u[:, 0].astype(int), y=u[:, 1].astype(int))))
a = pd.concat(out, ignore_index=True)
print("candidates", len(a), flush=True)
p = shapely.points(a.x, a.y)


# Intersect with locally relevant polygon pieces, split by subcell enumeration only for indexing.
def distances(geometries, cap):
    # Clip to the vicinity of each footprint with an ample halo.
    result = np.full(len(a), cap, dtype=float)
    tree = shapely.STRtree(geometries)
    for site, idx in a.groupby("site").indices.items():
        box = shapely.box(
            a.x.iloc[idx].min() - cap - 20,
            a.y.iloc[idx].min() - cap - 20,
            a.x.iloc[idx].max() + cap + 20,
            a.y.iloc[idx].max() + cap + 20,
        )
        indices = tree.query(box)
        if len(indices):
            parts = shapely.get_parts(shapely.clip_by_rect(geometries[indices], *box.bounds))
            if not len(parts):
                continue
            pairs, dist = shapely.STRtree(parts).query_nearest(
                p[idx], max_distance=cap, return_distance=True, all_matches=False
            )
            result[idx[pairs[0]]] = dist
    return result


a["spa_clear_m"] = np.floor(distances(geos, 1001)).astype(int)
a["protected"] = distances(wd.geometry.buffer(0).to_numpy(), 80) <= 70.5
print(
    a.groupby("site").agg(size=("x", "size"), pa=("protected", "sum"), spa=("spa_clear_m", "min"))
)
a = a[~a.protected & (a.spa_clear_m > 75)]
a[["site", "x", "y", "spa_clear_m"]].to_csv(outdir / "eligible_points.csv", index=False)


for name in ["eligible_points.csv", "spa_check.csv", "residents.csv"]:
    print("File comparison", name, (outdir / name).read_bytes() == Path(name).read_bytes())

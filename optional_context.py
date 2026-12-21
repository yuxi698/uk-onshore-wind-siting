"""Aggregate OS Open UPRN locations. Use only coordinates, no individual identifiers retained."""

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

if len(sys.argv) != 3:
    raise SystemExit(
        "Run from a completed calculation. Pass a full GIS directory and the OS Open UPRN CSV zip as arguments."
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
idx = np.searchsorted(k, cells)
for step in (6, 7):
    phase = (rx % step) * step + ry % step
    n = step**2
    loc = phase + np.repeat(np.arange(len(k)) * n, 100)
    for r in [250, 500, 750]:
        cnt = (
            np.bincount(loc[clear & (dst >= r)], minlength=n * len(k))
            .reshape(len(k), n)
            .astype("uint8")
        )
        counts = np.concatenate(
            [cnt[u].sum(axis=1, dtype="int16") for u in np.array_split(idx, 18)]
        )
        out[f"n{step}_{r}"] = counts.max(1)
        out[f"phase{step}_{r}"] = counts.argmax(1)

target = Path("outputs/context_check")
target.mkdir(parents=True, exist_ok=True)
out.to_csv(target / "exposure.csv", index=False)
s = pd.read_csv("outputs/recommended/recommended.csv")
xy = micro
points = []
for r in s.itertuples():
    j = (np.searchsorted(k, cells[r.id])[:, None] * 100 + np.arange(100)).ravel()
    ph = (xy[j, 0] // 100 % 6) * 6 + (xy[j, 1] // 100 % 6)
    chosen = j[(ph == r.phase6_250) & clear[j] & (dst[j] >= 250)]
    assert len(chosen) == r.n6_250
    for u in chosen:
        points.append((r.site, r.id, *xy[u], int(min(750, dst[u]))))
b = pd.DataFrame(points, columns=["site", "id", "x", "y", "uprn_m_capped"])
tree = shapely.STRtree(geometries.to_numpy())
points = shapely.points(b.x, b.y)
b["rotor_clear"] = ~np.isin(
    np.arange(len(b)), tree.query(points, predicate="dwithin", distance=70.5)[0]
)
print(b.groupby("site").rotor_clear.agg(["sum", "size"]).T.to_string())
assert b.groupby("site").rotor_clear.sum().min() >= 119
b.to_csv(target / "positions.csv", index=False)

"""Optional OS Open Roads regeneration. Supply the GB shapefile ZIP."""

from pathlib import Path
import pyogrio as ogr
import pandas as pd
import numpy as np
import shapely
import zipfile
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import sys

root = Path("outputs/road_check")
root.mkdir(exist_ok=True)
t = pd.read_csv("outputs/evidence/layout.csv")
z = zipfile.ZipFile(sys.argv[1])


# British national grid 100 km sheet codes indexed by northing band.
def tile(x, y):
    letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
    k = (19 - y) - (19 - y) % 5 + (x + 10) // 5
    second_letter = ((19 - y) * 5) % 25 + x % 5
    return letters[k] + letters[second_letter]


sets = {}
for site, a in t.groupby("site"):
    x, y = a[["x", "y"]].mean()
    for i in range(int((x - 32000) // 1e5), int((x + 32000) // 1e5) + 1):
        for j in range(int((y - 32000) // 1e5), int((y + 32000) // 1e5) + 1):
            sets.setdefault(tile(i, j), []).append((x, y))
parts = []
for key, centres in sets.items():
    name = "data/" + key + "_RoadLink"
    if name + ".shp" not in z.namelist():
        continue
    if not (root / (name + ".shp")).exists():
        for suf in [".shp", ".dbf", ".shx", ".prj"]:
            z.extract(name + suf, root)
    # Keep each road link once within 32 km in easting and northing of at least one centroid.
    s = ogr.read_dataframe(
        root / (name + ".shp"),
        columns=["identifier", "startNode", "endNode", "class", "length", "fictitious"],
    )
    x0, y0, x1, y1 = s.total_bounds
    b = s.bounds.to_numpy()
    keep = np.zeros(len(b), bool)
    for x, y in centres:
        keep |= (
            (b[:, 2] >= x - 32000)
            & (b[:, 0] <= x + 32000)
            & (b[:, 3] >= y - 32000)
            & (b[:, 1] <= y + 32000)
        )
    parts.append(s[keep & (s.fictitious == "false")].copy())
    print(key, len(parts[-1]), flush=True)
s = pd.concat(parts, ignore_index=True).drop_duplicates("identifier")
print(s["class"].value_counts(), flush=True)
v = pd.Index(pd.unique(pd.concat([s.startNode, s.endNode])))
i = v.get_indexer(s.startNode)
j = v.get_indexer(s.endNode)
nodes = np.zeros((len(v), 2))
for h, index in [(0, i), (-1, j)]:
    nodes[index] = shapely.get_coordinates(shapely.get_point(s.geometry, h))
a = (s["class"] == "A Road").to_numpy()
sources = np.unique(np.r_[i[a], j[a]])
edges = pd.DataFrame({"i": np.minimum(i, j), "j": np.maximum(i, j), "m": s.length.to_numpy()})
edges = edges.groupby(["i", "j"], as_index=False).m.min()
g = coo_matrix((edges.m, (edges.i, edges.j)), shape=(len(v), len(v))).tocsr()
d = dijkstra(g, directed=False, indices=sources, min_only=True)
use = np.where(np.isfinite(d))[0]
spur, match = cKDTree(nodes[use]).query(t[["x", "y"]].to_numpy())
t["spur_m"] = spur
t["network_m"] = d[use[match]]
t["haul_m"] = t.spur_m + t.network_m
print(t.groupby("site")[["spur_m", "haul_m"]].median().round(0))
t[["site", "x", "y", "spur_m", "network_m"]].round(1).to_csv(root / "haul.csv", index=False)

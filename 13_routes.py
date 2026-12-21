"""Welsh landscape avoidance test on a common 1 km grid. A route sensitivity, not a planning rule."""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from config import ROOT, OUT

p = OUT / "final"
t = pd.read_csv(p / "portfolio.csv")
z = pd.read_csv(p / "reserve.csv")
a = np.load(ROOT / "wales_screen.npz")
land = np.load(OUT / "layers.npz")["land"]
v = land & ~(a["parks"] | a["landscapes"]).astype(bool)
# Model a separate routing window covering Wales plus adjacent English land.
v[:795] = False
v[1150:] = False
v[:, :130] = False
v[:, 451:] = False
grid = np.arange(v.size).reshape(v.shape)
pairs = []
for di, dj in [(1, 0), (0, 1), (1, 1), (1, -1)]:
    y, x = np.where(v)
    ok = v[y + di, x + dj] & v[y + di, x] & v[y, x + dj]
    pairs.append(
        (grid[y[ok], x[ok]], grid[y[ok] + di, x[ok] + dj], np.full(ok.sum(), np.hypot(di, dj)))
    )
s, e, d = [np.concatenate(b) for b in zip(*pairs)]
G = coo_matrix((d, (s, e)), shape=(v.size, v.size)).tocsr()
gsp = pd.read_csv(p / "gsp_check.csv")
gsp = gsp[gsp.km_line <= 2].copy()


def index(t):
    return grid[np.floor(1230 - t.north).astype(int), np.floor(t.east).astype(int)]


gsp["cell"] = index(gsp)
out = []
paths = {}
for _, r in pd.concat([t[t.nation == "Wales"], z]).iterrows():
    start = index(r)
    dist, pred = dijkstra(G, directed=False, indices=start, return_predecessors=True)
    end = gsp.iloc[np.argmin(dist[gsp.cell])]
    assert np.isfinite(dist[end.cell])
    path = [int(end.cell)]
    while path[-1] != start:
        path.append(int(pred[path[-1]]))
    paths[r.site] = np.array(path)
    route = dist[end.cell]
    tie = index(gsp[gsp.gsp_name == r.gsp2].iloc[0])
    limit = r.node_npv / 2.08 + 1.25 * r.km2
    out.append(
        dict(
            site=r.site,
            original=r.station,
            original_valid=bool(v.ravel()[tie]),
            alternative=end.region_name,
            grid_km=route,
            breakeven_km=limit,
            value_m=(limit - route) * 2.08,
            extra25_m=(limit - 1.25 * route) * 2.08,
        )
    )
np.savez_compressed(p / "routes.npz", **paths)
m = pd.DataFrame(out)
m.to_csv(p / "routes.csv", index=False)
print(m.round(2).to_string(index=False))

# Repeat the avoidance test for every eligible Welsh exchange, allowing the endpoint to change.
pool = pd.read_csv(p / "catalogue.csv", low_memory=False)
wel = pool.query(
    "nation=='Wales' and same_zone==100 and same_nation==100 and old_clearance>=20 and npv>0 and node_npv>0 and mean_score>=3 and complete_A==100 and complete_C==100"
).copy()
gsp = gsp[v.ravel()[gsp.cell]]
lengths, pre, sources = dijkstra(
    G, directed=False, indices=gsp.cell.to_numpy(), min_only=True, return_predecessors=True
)
all_w = pool.loc[pool.nation == "Wales", ["id", "east", "north"]].copy()
all_w["avoid_km"] = lengths[index(all_w)]
all_w["dest"] = pd.Series(sources[index(all_w)], index=all_w.index).map(
    gsp.drop_duplicates("cell").set_index("cell").region_name
)
all_w.to_csv(p / "all_wales.csv", index=False)
wel["avoid_km"] = lengths[index(wel)]
wel["avoid_npv"] = wel.node_npv + 2.08 * (1.25 * wel.km2 - wel.avoid_km)
wel["endpoint"] = pd.Series(sources[index(wel)], index=wel.index).map(
    gsp.drop_duplicates("cell").set_index("cell").region_name
)
wel.to_csv(p / "welsh_alternatives.csv", index=False)
print("Avoidance reranking", len(wel), sum(wel.avoid_npv > 0))
print(
    wel.nlargest(3, "avoid_npv")[
        [
            "id",
            "area",
            "mean_score",
            "km2",
            "node_npv",
            "avoid_km",
            "avoid_npv",
            "endpoint",
            "cf",
            "alpha",
        ]
    ].to_string(index=False)
)

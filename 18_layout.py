"""Second-stage siting within the selected 100-cell footprints. All coordinates in metres."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.spatial import cKDTree
from config import ROOT, OUT

q = OUT / "evidence"
q.mkdir(exist_ok=True)
options = pd.read_csv(ROOT / "eligible_points.csv")
f = pd.read_csv(OUT / "recommended/portfolio.csv")
placed = []
audit = []
for r in f.itertuples():
    t = options[options.site == r.site]
    t = t[t.spa_clear_m > 1000].sort_values(["x", "y"]).reset_index(drop=True)
    coords = t[["x", "y"]].to_numpy()
    clear = (
        np.full(len(t), 1e6)
        if not placed
        else cKDTree(pd.concat(placed)[["x", "y"]].to_numpy()).query(coords)[0]
    )
    eligible = clear >= 600
    first = np.argmin(
        np.where(
            eligible, np.hypot(coords[:, 0] - 1000 * r.east, coords[:, 1] - 1000 * r.north), np.inf
        )
    )
    pick = [first]
    for _ in range(118):
        clear = np.minimum(clear, np.linalg.norm(coords - coords[pick[-1]], axis=1))
        pick.append(np.argmax(clear))
    d = pdist(coords[pick]).min()
    print(r.site, len(t), d, flush=True)
    assert d >= 600
    placed.append(t.iloc[pick].copy())
    audit.append(
        dict(site=r.site, eligible=len(t), first_min_m=d, final_min_m=pdist(coords[pick]).min())
    )
layout = pd.concat(placed, ignore_index=True)
pd.DataFrame(audit).to_csv(q / "packing.csv", index=False)
layout.to_csv(q / "layout.csv", index=False)
print("Cross-site minimum", pdist(layout[["x", "y"]]).min())
assert len(layout) == 2380 and pdist(layout[["x", "y"]]).min() >= 600

"""Grid-origin tests for the 119-position layout on the frozen land allocation.

Thin the filtered 100 m grid without interpolating. Run the same selection
order at every offset. A shortfall diagnoses the heuristic and mesh only.
"""

from config import OUT, ROOT
from wind_clearance import wind_circles, clearance, PROXY_MW, ROTOR_M
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

q = OUT / "comparison"
base = pd.read_csv(OUT / "recommended/portfolio.csv")
farms = wind_circles(pd.read_csv(ROOT / "onshore.csv"), PROXY_MW, ROTOR_M)
eligible = (
    pd.read_csv(ROOT / "eligible_points.csv").query("spa_clear_m > 1000").sort_values(["x", "y"])
)
eligible = eligible.loc[clearance(eligible, farms)[0] >= 0]
coords = {k: v[["x", "y"]].to_numpy(dtype=float) for k, v in eligible.groupby("site")}
results = []
repair = []
rng = np.random.default_rng(934)


def rescue(z, fixed):
    # A deterministic random sequence breaks ties among equal-degree points.
    z = z[cKDTree(np.vstack(fixed)).query(z)[0] >= 600]
    adj = cKDTree(z).query_pairs(600 - 1e-8, output_type="ndarray")
    E = np.zeros((len(z), len(z)), dtype=bool)
    E[adj[:, 0], adj[:, 1]] = True
    E |= E.T.copy()
    best = []
    for _ in range(24):
        live = np.ones(len(z), dtype=bool)
        degree = E.sum(0)
        picked = []
        while live.any() and len(picked) < 119:
            m = rng.choice(np.flatnonzero(live & (degree == degree[live].min())))
            picked.append(m)
            kill = E[m] & live
            kill[m] = True
            live[kill] = False
            degree -= E[kill].sum(0)
        if len(picked) > len(best):
            best = picked
        if len(best) == 119:
            break
    return z[best]


for m in (1, 2, 3, 5, 10):
    for i in range(m):
        for j in range(m):
            chosen = []
            missed = []
            for r in base.itertuples():
                xy = coords[r.site]
                sel = ((xy[:, 0] // 100) % m == i) & ((xy[:, 1] // 100) % m == j)
                x = xy[sel]
                if len(x) < 119:
                    results.append((100 * m, 100 * i, 100 * j, r.site, len(x), 0, 0, False))
                    continue
                clear = (
                    np.full(len(x), 1e12) if not chosen else cKDTree(np.vstack(chosen)).query(x)[0]
                )
                distance = np.hypot(x[:, 0] - 1000 * r.east, x[:, 1] - 1000 * r.north)
                first = np.argmin(np.where(clear >= 600, distance, np.inf))
                pick = [first]
                for _ in range(118):
                    dist = x - x[pick[-1]]
                    clear = np.minimum(clear, np.linalg.norm(dist, axis=1))
                    pick.append(np.argmax(clear))
                pitch = min(
                    cKDTree(np.vstack(chosen)).query(x[pick])[0].min() if chosen else np.inf,
                    pdist(x[pick]).min(),
                )
                ok = pitch >= 600
                if ok:
                    chosen.append(x[pick])
                elif m in (2, 3):
                    missed.append((r.site, x, x[pick]))
                results.append((100 * m, 100 * i, 100 * j, r.site, len(x), 119, pitch, ok))
            for site, x, raw in missed:
                revised = rescue(x, chosen)
                if len(revised) == 119:
                    chosen.append(revised)
                repair.append(
                    dict(
                        mesh=m * 100,
                        shift_x=i * 100,
                        shift_y=j * 100,
                        site=site,
                        placed=len(revised),
                        min_m=pdist(revised).min() if len(revised) > 1 else 0,
                    )
                )
                if m == 2 and site == "N20":
                    np.savez(q / "n20_repair.npz", initial=raw, revised=revised, options=x)
            if chosen:
                assert pdist(np.vstack(chosen)).min() >= 600
pd.DataFrame(repair).to_csv(q / "repair.csv", index=False)
print(pd.DataFrame(repair))
t = pd.DataFrame(
    results,
    columns=["mesh", "x_shift", "y_shift", "site", "points", "attempted", "minimum_m", "passed"],
)
t.to_csv(q / "mesh.csv", index=False)
by = t.groupby(["mesh", "x_shift", "y_shift"]).passed.sum().reset_index()
summary = by.groupby("mesh").passed.agg(
    ["size", "min", "median", "max", lambda x: (x == 20).sum()]
)
summary.columns = ["origins", "minimum", "median", "maximum", "all_pass"]
summary.to_csv(q / "mesh_summary.csv")
print(summary)
print(t.groupby(["site", "mesh"]).passed.sum().unstack())

"""Second-stage siting within the selected 100-cell footprints. All coordinates in metres."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.spatial import cKDTree
from config import ROOT, OUT
from wind_clearance import wind_circles, clearance, relocate, XY, PROXY_MW, ROTOR_M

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
    audit.append(dict(site=r.site, before=len(t), first_min_m=d))

initial = pd.concat(placed, ignore_index=True)
initial.to_csv(q / "before_buffer.csv", index=False)
register = pd.read_csv(ROOT / "onshore.csv")
candidates = options.query("spa_clear_m > 1000")
cf = np.load(OUT / "layers.npz")["cf_B"]
annuity = (1 - 1.076**-25) / 0.076
projects = f.set_index("site")


def point_npv(positions):
    wind = cf[1229 - positions.y // 1000, positions.x // 1000].astype(float)
    by_site = pd.Series(wind).groupby(positions.site).mean()
    return projects.node_npv + (by_site - projects.cf) * 4380 * 0.07224 * annuity


# All scenarios start at the same coordinates. Break ties by location, never by NPV.
upper = register.loc[register.detail == "Awaiting Construction", "mw"].quantile(0.95)
trials = []
for label, proxy, rotor in [
    ("rated centres", None, 0.0),
    ("proxy centres", PROXY_MW, 0.0),
    ("upper stress", upper, ROTOR_M),
    ("rotor clearance", PROXY_MW, ROTOR_M),
]:
    farms = wind_circles(register, proxy, rotor)
    revised, moves, eligible = relocate(initial, candidates, farms)
    value = point_npv(revised)
    trials.append(
        dict(
            case=label,
            farms=len(farms),
            proxy_mw=proxy,
            rotor_m=rotor,
            moved=len(moves),
            sites=moves.site.nunique(),
            point_npv_m=value.sum(),
            positive=(value > 0).sum(),
            min_gap_m=clearance(revised, farms)[0].min(),
            median_move_m=moves.move_m.median(),
            longest_m=moves.move_m.max(),
        )
    )
    if label == "rotor clearance":
        layout, changes, pool = revised, moves, eligible
        chosen_farms = farms
summary = pd.DataFrame(trials)
summary.to_csv(q / "buffer_sensitivity.csv", index=False)
print(summary.to_string(index=False))
rated = wind_circles(register)
changes["centre_gap_m"] = clearance(changes, rated)[0]
changes["reason"] = np.select(
    [changes.centre_gap_m < 0, clearance(changes, wind_circles(register, PROXY_MW))[0] < 0],
    ["rated", "missing capacity"],
    default="rotor",
)
changes.to_csv(q / "relocations.csv", index=False)
gaps, _ = clearance(layout, chosen_farms)
layout.to_csv(q / "layout.csv", index=False)
report = pd.DataFrame(audit).set_index("site")
report["eligible"] = pool.groupby("site").size()
report["moved"] = changes.site.value_counts().reindex(report.index, fill_value=0)
report["final_min_m"] = layout.groupby("site")[XY].apply(lambda v: pdist(v).min())
report["buffer_gap_m"] = pd.Series(gaps).groupby(layout.site).min()
report["initial_point_npv_m"] = point_npv(initial)
report["final_point_npv_m"] = point_npv(layout)
report.to_csv(q / "packing.csv")
print(report.to_string())
print("Cross-site minimum", pdist(layout[XY]).min())
assert layout.groupby("site").size().eq(119).all()
assert len(layout) == 2380 and pdist(layout[XY]).min() >= 600

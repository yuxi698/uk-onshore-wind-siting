"""All-slot project allocation. Relax separation, then add valid clique cuts until feasible."""

from config import ROOT, OUT
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
import pandas as pd
import numpy as np

p = OUT / "final"
q = OUT / "recommended"
q.mkdir(exist_ok=True)
base = pd.read_csv(p / "catalogue.csv", low_memory=False)
m = base.merge(pd.read_csv(ROOT / "exposure.csv"), on="id", validate="one_to_one").merge(
    pd.read_csv(p / "all_wales.csv")[["id", "avoid_km", "dest"]],
    on="id",
    how="left",
    validate="one_to_one",
)
assert len(m) == len(base)
m = m.query(
    'same_nation==100 and same_zone==100 and complete_A==100 and complete_C==100 and km2>=0 and nation!="Northern Ireland"'
).copy()
A = (1 - 1.076**-25) / 0.076
m["floor_npv"] = m.node_npv + 4380 * 0.07224 * A * (m[["cf_A", "cf", "cf_C"]].min(axis=1) - m.cf)
m["route_adjusted"] = np.where(
    m.nation == "Wales", m.node_npv + 2.08 * (1.25 * m.km2 - m.avoid_km), m.node_npv
)
m["safe"] = np.minimum(m.node_npv, m.route_adjusted)
m["loss"] = m.node_npv - m.safe
m["precaution"] = m.floor_npv - m.loss
records = []
cut_pool = set()


def solve(
    name,
    positions="n6_250",
    score=3,
    cap=2,
    zone=4,
    target="safe",
    extra=None,
    limit=20,
    objective="profit",
    gap=1e-8,
):
    f = m[(m.mean_score >= score) & np.isfinite(m[target])].copy()
    if positions:
        f = f[f[positions] >= 119]
    if extra:
        f = f.query(extra)
    # One choice per search centre. Distinct station/zone assignments cannot be coalesced.
    t = (
        f.sort_values([target, "id"], ascending=[False, True])
        .drop_duplicates(["row", "col", "station", "zone"])
        .reset_index(drop=True)
    )
    xy = t[["row", "col"]].to_numpy()
    n = len(t)
    groups = [np.arange(n)]
    rhs = [limit]

    def group(k, b):
        for idx in pd.Series(np.arange(n)).groupby(k, sort=False).indices.values():
            if len(idx) > b:
                groups.append(idx)
                rhs.append(b)

    group(t.zone, zone)
    group(t.station, cap)
    for i in [0, 7]:
        for j in [0, 7]:
            group(((t.row + i) // 14) * 100 + ((t.col + j) // 14), 1)
    tree = cKDTree(xy)
    for mid in sorted(cut_pool):
        group_ids = tree.query_ball_point(mid, 10 + 1e-8)
        if len(group_ids) > 1:
            groups.append(np.array(group_ids))
            rhs.append(1)
    cost = -t[target].to_numpy() if objective == "profit" else -np.ones(n)
    print(name, len(f), n, flush=True)
    lower = limit if objective == "profit" else 0
    for iteration in range(500):
        rows = np.repeat(np.arange(len(groups)), [len(a) for a in groups])
        cols = np.concatenate(groups)
        M = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(groups), n)).tocsc()
        res = milp(
            cost,
            integrality=np.ones(n),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(M, [lower] + [0] * (len(rhs) - 1), rhs),
            options={"mip_rel_gap": gap},
        )
        if res.status == 2:
            print(name, "infeasible", flush=True)
            return solve(name, positions, score, cap, zone, target, extra, limit, "count")
        if not res.success:
            raise ValueError(res.message)
        pick = np.flatnonzero(res.x > 0.5)
        bad = np.argwhere(np.triu(squareform(pdist(xy[pick])) <= 20, k=1))
        if iteration % 10 == 0:
            print(" round", iteration, round(-res.fun, 4), len(bad), flush=True)
        if not len(bad):
            break
        for ia, ib in bad:
            i, j = pick[[ia, ib]]
            mid = (xy[i] + xy[j]) / 2
            # Diameter-20 disks give valid inequalities for all points in the disk.
            cut_pool.add(tuple(mid))
            groups.append(np.array(tree.query_ball_point(mid, 10 + 1e-8)))
            rhs.append(1)
    else:
        raise RuntimeError("Separation failed to converge")
    y = t.iloc[pick].sort_values(["north", "east"], ascending=[False, True]).copy()
    assert y.zone.value_counts().max() <= zone and y.station.value_counts().max() <= cap
    assert len(np.unique(np.load(p / "cells.npy")[y.id])) == 100 * len(y)
    y["site"] = ["N%02d" % (j + 1) for j in range(len(y))]
    y.to_csv(q / (name + ".csv"), index=False)
    rec = dict(
        case=name,
        kind=objective,
        metric=target,
        variants=len(f),
        choices=n,
        iterations=iteration + 1,
        rows=len(groups),
        bound=-res.mip_dual_bound,
        attained=-res.fun,
        gap=res.mip_gap,
        count=len(y),
        spacing=pdist(xy[pick]).min(),
        nodes=y.station.nunique(),
        value=y.node_npv.sum(),
        corrected=y.safe.sum(),
        positive=(y.node_npv > 0).sum(),
        worst=y.node_npv.min(),
        score=y.mean_score.mean(),
        wales=sum(y.nation == "Wales"),
    )
    print(rec, flush=True)
    records.append(rec)
    pd.DataFrame(records).to_csv(q / "certificates.csv", index=False)
    return y


if __name__ == "__main__":
    # The regional limit is a tunable diversification policy. Find the first cap
    # at which 20 individually solvent sites can be selected.
    y = solve("recommended", zone=6, extra="safe>0")
    assert len(y) == 20 and y.safe.min() > 0
    solve("four_positive", extra="safe>0")
    solve("five_positive", zone=5, extra="safe>0")
    solve("margin10", zone=6, extra="safe>10")
    solve("wider_positive", positions="n7_250", zone=6, extra="safe>0")
    solve("setback", positions="n6_500", zone=6)
    solve("single", cap=1, zone=6, extra="safe>0")
    solve("higher_score", score=3.25, zone=6, extra="safe>0")
    solve("four_all")
    solve("six_all", zone=6)
    solve("wind_floor", zone=6, extra="safe>0", target="precaution")

    # Necessity tests apply to alternatives with fixed nearest station assignments.
    # A value of 19 establishes a bound under these filters, not a national shortage.
    weakest = y.loc[y.safe.idxmin()]
    m["clear_weak"] = np.hypot(m.row - weakest.row, m.col - weakest.col)
    m["weak_delta"] = m.safe - weakest.safe
    m["tail_safe"] = m.safe - 4.38 * m.cf * (72.24 - 67.60) * (A - (1 - 1.076**-20) / 0.076)
    solve("higher_minimum", zone=6, extra="weak_delta>0.000001")
    solve("away_weak", zone=6, extra="safe>0 and clear_weak>20")
    solve("tail_positive", zone=6, target="tail_safe", extra="tail_safe>0")
    for station in ["Creyke Beck", "Blyth 66kV", "Fourstones", "Osbaldwick"]:
        solve("omit_" + station.split()[0], zone=6, extra="safe>0 and station!=" + repr(station))
    # Financial and energy crossovers must use the same prices, unit convention and loss rule.
    comp = pd.read_csv(p / "portfolio.csv")
    tn, sn = 4.38 * y.cf.sum(), 4.38 * y.loc[y.nation == "Scotland", "cf"].sum()
    tp, sp = 4.38 * comp.cf.sum(), 4.38 * comp.loc[comp.nation == "Scotland", "cf"].sum()

    def threshold(npv_m, twh, scot_twh):
        return 0.005 + (npv_m / (72.24 * A) - 0.005 * twh) / scot_twh

    pd.Series(
        {
            "zero_N": threshold(y.node_npv.sum(), tn, sn),
            "equal_P": threshold(y.node_npv.sum() - comp.node_npv.sum(), tn - tp, sn - sp),
            "uniform": y.node_npv.sum() / (72.24 * A * tn),
        }
    ).to_csv(q / "loss_thresholds.csv")

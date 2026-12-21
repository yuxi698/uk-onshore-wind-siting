"""Constrained exchanges in the connected catalogue.
Keep all sixteen line-profitable reference projects. Replacement IDs mark freed slots.
The certificate is the sum of station-group maxima when their leaders can coexist.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy import ndimage
from config import OUT
from scipy.spatial.distance import cdist

p = OUT / "final"
d = pd.read_csv(p / "catalogue.csv", low_memory=False)
cells = np.load(p / "cells.npy")
c = d[d.site.notna()].sort_values("site").copy()
A = (1 - 1.076**-25) / 0.076
fixed = c[c.npv > 0].copy()
removed = c[c.npv <= 0].copy()
assert list(removed.site) == ["C11", "C12", "C15", "C18"]


def check(s):
    assert len(s) == 20 and s.zone.value_counts().max() <= 4
    assert pdist(s[["row", "col"]]).min() >= 20
    assert s.same_nation.min() == 100
    pix = cells[s.id]
    assert len(np.unique(pix)) == 2000
    for loc in pix:
        r, x = np.unravel_index(loc, (1230, 660))
        m = np.zeros((np.ptp(r) + 1, np.ptp(x) + 1), bool)
        m[r - r.min(), x - x.min()] = True
        assert ndimage.label(m)[1] == 1
    return pix


def winners(t, k=4, objective="node_npv"):
    return (
        t.sort_values([objective, "mean_score", "id"], ascending=[False, False, True])
        .drop_duplicates("station")
        .head(k)
        .copy()
    )


pool = d[
    (d.nation.isin(["England", "Wales"]))
    & (d.zone != "Unassigned")
    & (d.same_zone == 100)
    & (d.same_nation == 100)
    & (d.old_clearance >= 20)
]
eligible = pool[
    (pool.npv > 0)
    & (pool.node_npv > 0)
    & (pool.complete_A == 100)
    & (pool.complete_C == 100)
    & (pool.mean_score >= 3)
].copy()
slot = {"Harker": "R11", "Creyke Beck": "R12", "Rassau": "R15", "Walpole (_A)": "R18"}


def labelled(t):
    t = t.copy()
    t["site"] = t.station.map(slot)
    assert t.site.nunique() == 4
    return t


r = labelled(winners(eligible)).sort_values("site")
selected = pd.concat([fixed, r]).sort_values("site")
selected["number"] = selected.site.str[1:].astype(int)
selected = selected.sort_values("number").reset_index(drop=True)
m = check(selected)
assert abs(r.node_npv.sum() - eligible.groupby("station").node_npv.max().sum()) < 1e-5
assert pdist(selected[["row", "col"]]).min() >= 20
np.savez_compressed(p / "final_cells.npz", cells=m, site=selected.site.to_numpy(str))
# Test the suitability floor, growth rule, route allowance and station-screen threshold.
tests = []
for tag, s in [
    ("Main", eligible),
    ("AHP growth", eligible[eligible.alpha == 0]),
    ("Blend growth", eligible[eligible.alpha == 0.5]),
    ("Wind growth", eligible[eligible.alpha == 1]),
    ("Score 3.1", eligible[eligible.mean_score >= 3.1]),
    ("Score 3.2", eligible[eligible.mean_score >= 3.2]),
    ("Score 3.25", eligible[eligible.mean_score >= 3.25]),
    ("No shared node with retained sites", eligible[~eligible.station.isin(fixed.station)]),
    ("Zero peat", eligible[eligible.peat == 0]),
    ("Mean slope at most 5.71 degrees", eligible[eligible.slope <= np.degrees(np.arctan(0.10))]),
]:
    s = winners(s)
    if len(s) == 4:
        check(pd.concat([fixed, s]))
    tests.append(
        dict(
            rule=tag,
            slots=len(s),
            npv4=s.node_npv.sum() if len(s) == 4 else np.nan,
            avg_index=s.mean_score.mean(),
            ids=" ".join(map(str, s.id)),
        )
    )
pd.DataFrame(tests).to_csv(p / "search_sensitivity.csv", index=False)
# At most one location per station is an exchange-only rule. Release it and the new
# quality guardrails to test a fifth replacement under the original regional caps.
f15 = c[c.node_npv > 0]
fifth = d[
    (d.nation.isin(["England", "Wales"]))
    & (d.clear15 >= 20)
    & (d.node_npv > 0)
    & (d.npv > 0)
    & (d.same_zone == 100)
    & (d.same_nation == 100)
]

unused = fifth[cdist(fifth[["row", "col"]], r[["row", "col"]]).min(axis=1) >= 20]
print("slot 5 unrestricted", len(unused), len(unused[unused.mean_score >= 3]))
h = unused.nlargest(1, "node_npv").copy()
h["site"] = "H20"
h.to_csv(p / "reserve.csv", index=False)
check(pd.concat([f15, r, h]))


# Benchmark and sensitivity use a common price, year-end cash flows and a 25-year horizon.
def ann(rate, n=25):
    return (1 - (1 + rate) ** (-n)) / rate


def value(
    t,
    station=True,
    route=1.25,
    price=72.24,
    yr=25,
    tail=67.60,
    rate=0.076,
    construction=1300,
    benefit=0.0,
    yield_ratio=1.0,
    loss=None,
    extra=0.0,
    kmname="km2",
    wind="cf",
):
    cf = t[wind].to_numpy()
    line = t[kmname].to_numpy() * route if station else t.line_km.to_numpy()
    K = (80 + 316 + construction) * 0.5 + 2.08 * line + extra
    e = 4380 * cf * yield_ratio
    if loss is not None:
        e = e * np.where(t.nation == "Scotland", 1 - loss, 0.995)
    B = ann(rate)
    pv = K + (19.95 + benefit * 0.0005) * B + 15.95 / (1 + rate) ** 25
    revenue = e * price / 1000
    n = revenue * B + e * (tail - price) * (B - ann(rate, yr)) / 1000 - pv
    lcoe = pv * 1000 / (e * B)
    return (
        dict(
            energy=e.sum() / 1000,
            capex=K.sum() / 1e3,
            revenue=revenue.sum() / 1000,
            npv=n.sum() / 1000,
            lcoe=pv.sum() * 1000 / (e.sum() * B),
            positive=sum(n > 0),
            gap=np.maximum(-n / B, 0).sum(),
            avg_score=t.mean_score.mean(),
            scot=e[t.nation == "Scotland"].sum() / 1e3,
            avg_route=line.mean(),
        ),
        n,
        lcoe,
    )


def evaluate(t):
    t = t.copy()
    t["route_km"] = 1.25 * t.km2
    t["capex_m"] = 848 + t.route_km * 2.08
    t["gen_gwh"] = 4380 * t.cf
    t["rev_m"] = t.gen_gwh * 0.07224
    _, n, lcoe = value(t)
    assert abs(n - t.node_npv).max() < 1e-5
    t["lcoe"] = lcoe
    t["break_cf"] = t.cf * lcoe / 72.24
    t["route_limit"] = t.route_km + t.node_npv / 2.08
    t["long_npv"] = value(t, route=1.5)[1]
    t["tail_npv"] = value(t, yr=20)[1]
    t["windA_npv"] = value(t, wind="cf_A")[1]
    t["windC_npv"] = value(t, wind="cf_C")[1]
    t["community_npv"] = value(t, benefit=5000)[1]
    return t


t = evaluate(selected)
old = evaluate(c)
old.to_csv(p / "original.csv", index=False)
t.to_csv(p / "portfolio.csv", index=False)
eligible.groupby("station").agg(
    alternatives=("id", "size"),
    best_node=("node_npv", "max"),
    max_score=("mean_score", "max"),
    best_low=("downside", "max"),
).to_csv(p / "certificate.csv")
cases = [
    ("GSP", {}),
    ("Line", dict(station=False)),
    ("Direct", dict(route=1.0)),
    ("Longer", dict(route=1.5)),
    ("GSP 1 km", dict(kmname="km1")),
    ("GSP 5 km", dict(kmname="km5")),
    ("Low price", dict(price=67.60)),
    ("20+5", dict(yr=20)),
    ("Yield -10%", dict(yield_ratio=0.9)),
    ("Local fund", dict(benefit=5000)),
    ("Reinforce", dict(extra=50)),
    ("Discount 5%", dict(rate=0.05)),
    ("Discount 8.9%", dict(rate=0.089)),
    ("High build", dict(construction=1700)),
    ("B6 stress", dict(loss=0.28)),
    ("20+5 stress", dict(loss=0.28, yr=20)),
    ("Brief price", dict(price=103 / 1.3)),
]
res = []
for label, df in [("C", c), ("P", t), ("Fifth", pd.concat([f15, r, h]))]:
    for name, kw in cases:
        res.append(dict(portfolio=label, case=name, **value(df, **kw)[0]))
    e = df.cf.to_numpy() * 4380
    K = (1000 + 0.295 * df.km2.to_numpy() * 1.25) / 1.30
    N = e * (0.103 / 1.3) * ann(0.05) - K
    res.append(
        dict(
            portfolio=label,
            case="All brief",
            energy=e.sum() / 1000,
            capex=K.sum() / 1e3,
            revenue=e.sum() * 0.103 / 1300,
            npv=N.sum() / 1000,
            lcoe=1000 * K.sum() / (e.sum() * ann(0.05)),
            positive=(N > 0).sum(),
        )
    )
b = pd.DataFrame(res)
b.to_csv(p / "portfolios.csv", index=False)
# All three historical regional comparators retain their original, connected masks.
# Output depends on geography and yields only. No line-cost proxy enters the crossing.
y = pd.read_csv(OUT / "baseline" / "policies.csv").iloc[:3]
g = pd.DataFrame(
    [
        dict(
            label="P",
            T=t.gen_gwh.sum() / 1000,
            S=t.loc[t.nation == "Scotland", "gen_gwh"].sum() / 1000,
        )
    ]
    + [dict(label=z.case, T=z.energy_twh, S=z.output_scot) for z in y.itertuples()]
)
g["delivery28"] = 0.995 * g["T"] - 0.275 * g.S
g["parity_with_P"] = 0.005 + 0.995 * (g["T"] - g["T"][0]) / (g.S - g.S[0]).where(
    (g.S - g.S[0]).abs() > 1e-8
)
g.to_csv(p / "delivery.csv", index=False)
# Paired simulations. Share the common financial factors, wind shock and 16 unchanged site shocks.
rng = np.random.default_rng(7)
N = 10000
build, dev, rate, price = [
    rng.triangular(*x, (N, 1))
    for x in [(1000, 1300, 1700), (40, 80, 210), (0.065, 0.076, 0.089), (67.6, 72.24, 92.0)]
]
ym = rng.normal(1, 0.05, (N, 1))
errors = rng.normal(0, 0.05, (N, 24))
ix = np.arange(20)
ix[[10, 11, 14, 17]] = np.arange(20, 24)


def sims(u, indices):
    e = 4380 * np.clip(ym * u.cf.to_numpy() + errors[:, indices], 0.05, 0.65)
    pv = (
        (build + dev + 316) * 0.5
        + 2.08 * u.route_km.to_numpy()
        + 19.95 * ann(rate)
        + 15.95 / (1 + rate) ** 25
    )
    n = e * ann(rate) * price / 1e3 - pv
    flat = e * ann(rate) * 0.07224 - pv
    return n, flat, pv * 1e3 / (ann(rate) * e)


s, flat, lc = sims(t, ix)
s0, flat0, _ = sims(old, np.arange(20))
t["positive_share"] = (s > 0).mean(0)
t["fixed_share"] = (flat > 0).mean(0)
t["L05"], t["L95"] = np.quantile(lc, [0.05, 0.95], axis=0)
t.to_csv(p / "portfolio.csv", index=False)
mc = pd.DataFrame(
    {
        k: u.sum(1) / 1000
        for k, u in [
            ("P", s),
            ("C", s0),
            ("difference", s - s0),
            ("Pfixed", flat),
            ("Cfixed", flat0),
            ("diff_fixed", flat - flat0),
        ]
    }
)
mc.to_csv(p / "paired_draws.csv", index=False)
tab = mc.quantile([0.05, 0.5, 0.95]).T
tab["positive"] = (mc > 0).mean()
tab.to_csv(p / "simulation.csv")
audit = dict(
    centres=len(d) // 3,
    variants=len(d),
    clear=len(pool),
    eligible=len(eligible),
    unique_centres=len(eligible.drop_duplicates(["row", "col"])),
    unique_layouts=len(np.unique(cells[eligible.id], axis=0)),
    new_score=r.mean_score.mean(),
    old_score=removed.mean_score.mean(),
    change=r.node_npv.sum() - removed.node_npv.sum(),
    spacing=pdist(t[["row", "col"]]).min(),
    min_centroid=pdist(t[["east", "north"]]).min(),
    ni=len(d.query("nation=='Northern Ireland' and alpha==0")),
    ni_positive=len(d.query("nation=='Northern Ireland' and alpha==0 and npv>0")),
    ni_zero_charge=int(
        (
            d.query("nation=='Northern Ireland' and alpha==0").cf * 4380 * 0.07224 * A
            > 848 + 19.95 * A + 15.95 / 1.076**25
        ).sum()
    ),
)
pd.Series(audit).to_csv(p / "audit.csv")
print(pd.Series(audit).round(3))
print(
    t[t.site.str.startswith("R")][
        [
            "site",
            "area",
            "station",
            "id",
            "cf",
            "line_km",
            "km2",
            "npv",
            "node_npv",
            "long_npv",
            "windC_npv",
            "mean_score",
            "old_clearance",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
print(
    b.query("portfolio=='P'")[
        ["case", "energy", "capex", "revenue", "npv", "lcoe", "positive", "gap"]
    ]
    .round(3)
    .to_string(index=False)
)
print(tab.round(4), g.round(4))

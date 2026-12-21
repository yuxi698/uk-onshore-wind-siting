"""Reprice geography, test the English transfer and exhibit feasible point patterns."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.optimize import brentq
from wind_model import to_height, capacity_factor, NEW_HUB, fleet_class, fleet_cf
from config import ROOT, OUT

p = OUT / "final"
q = OUT / "recommended"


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


t = evaluate(pd.read_csv(q / "recommended.csv"))
t["number"] = np.arange(1, 21)
old = pd.read_csv(p / "portfolio.csv")
c = pd.read_csv(p / "original.csv")
exp = pd.read_csv(ROOT / "exposure.csv")
prior = old.merge(exp, on="id")
prior.to_csv(q / "previous.csv", index=False)
assert t.station.nunique() == 16 and t.safe.min() > 0 and not (t.nation == "Wales").any()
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
for label, df in [("C", c), ("P", old), ("N", t), ("Z4", pd.read_csv(q / "four_all.csv"))]:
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
b.to_csv(q / "portfolios.csv", index=False)

# Translate the three alternative physical wind fields with identical pricing.
for variant in ["cf", "cf_A", "cf_C"]:
    print(variant, value(t, wind=variant)[0])
y = pd.read_csv(OUT / "baseline" / "policies.csv").iloc[:3]
g = pd.DataFrame(
    [
        dict(
            label=k,
            T=z.gen_gwh.sum() / 1000,
            S=z.loc[z.nation == "Scotland", "gen_gwh"].sum() / 1000,
        )
        for k, z in [("N", t), ("P", old)]
    ]
    + [dict(label=v.case, T=v.energy_twh, S=v.output_scot) for v in y.itertuples()]
)
g["delivery28"] = 0.995 * g["T"] - 0.275 * g.S
g["parity_with_N"] = 0.005 + 0.995 * (g["T"] - g["T"][0]) / (g.S - g.S[0]).where(
    (g.S - g.S[0]).abs() > 1e-8
)
g.to_csv(q / "delivery.csv", index=False)
rng = np.random.default_rng(7)
N = 10000
build, dev, rate, price = [
    rng.triangular(*x, (N, 1))
    for x in [(1000, 1300, 1700), (40, 80, 210), (0.065, 0.076, 0.089), (67.6, 72.24, 92.0)]
]
ym = rng.normal(1, 0.05, (N, 1))

# The same spatial innovation field is evaluated at both sets of centroids.
xy = pd.concat([t, old])[["east", "north"]].to_numpy()
D = squareform(pdist(xy))
innovation = rng.normal(size=(N, len(xy)))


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


results = []
for scale in [0, 30, 100]:
    kernel = (D == 0).astype(float) if scale == 0 else np.exp(-D / scale)
    errors = 0.05 * innovation @ np.linalg.cholesky(kernel + np.eye(len(xy)) * 1e-10).T
    s, flat, lc = sims(t, np.arange(20))
    s0, flat0, _ = sims(old, np.arange(20, 40))
    mc = pd.DataFrame(
        {
            k: u.sum(axis=1) / 1000
            for k, u in [
                ("N", s),
                ("P", s0),
                ("difference", s - s0),
                ("Nfixed", flat),
                ("Pfixed", flat0),
                ("diff_fixed", flat - flat0),
            ]
        }
    )
    tab = mc.quantile([0.05, 0.5, 0.95]).T
    tab["positive"] = (mc > 0).mean()
    tab["scale"] = scale
    results.append(tab)
    if scale == 30:
        t["positive_share"] = (s > 0).mean(0)
        t["fixed_share"] = (flat > 0).mean(0)
        t["L05"], t["L95"] = np.quantile(lc, [0.05, 0.95], axis=0)
        mc.to_csv(q / "paired_draws.csv", index=False)
pd.concat(results).to_csv(q / "simulation.csv", index_label="series")
cells = np.load(p / "cells.npy")[t.id]
np.savez_compressed(q / "final_cells.npz", cells=cells, site=t.site.to_numpy(dtype=str))
t.to_csv(q / "portfolio.csv", index=False)
print("Separation", pdist(t[["east", "north"]]).min(), "high", t.high.sum())
print("overlap", len(np.intersect1d(cells, np.load(p / "final_cells.npz")["cells"])))
# Independent operators' flag register. A delay defers all but the £40m already committed per site.
nd = pd.read_csv(ROOT / "node_evidence.csv")
z = (
    t.groupby("station")
    .agg(sites=("site", ",".join), mw=("site", lambda a: len(a) * 500), npv_m=("node_npv", "sum"))
    .reset_index()
    .merge(nd, on="station", validate="one_to_one")
)
for delay in [3, 5, 10]:
    z[f"delay{delay}_m"] = (z.npv_m + 0.08 * z.mw) / (1.076**delay) - 0.08 * z.mw
z.to_csv(q / "stations.csv", index=False)
# Farthest-first thinning of a fixed lattice. A shared spacing check includes neighbouring projects.
patterns = pd.read_csv(ROOT / "positions.csv")
layouts = []
for row in t.itertuples():
    opts = patterns[patterns.id == row.id]
    assert len(opts) == row.n6_250 and opts.uprn_m_capped.min() >= 250
    options = opts[opts.rotor_clear].sort_values(["y", "x"]).copy().reset_index(drop=True)
    if layouts:
        separation = cdist(options[["x", "y"]], pd.concat(layouts)[["x", "y"]]).min(axis=1)
        options = options[separation >= 600].reset_index(drop=True)
    points = options[["x", "y"]].to_numpy()
    assert len(points) >= 119
    dists = squareform(pdist(points))
    pick = [np.argmin(((points - [1000 * row.east, 1000 * row.north]) ** 2).sum(axis=1))]
    for _ in range(118):
        pick.append(dists[pick].min(axis=0).argmax())
    layouts.append(options.iloc[pick])
layout = pd.concat(layouts)
print("Layout spacing", pdist(layout[["x", "y"]]).min())
assert pdist(layout[["x", "y"]]).min() >= 600
layout.to_csv(q / "layout.csv", index=False)
# Fixed English transfer set. One scalar from training farms outside the 50 km buffer.
train = pd.read_csv(ROOT / "farm_samples.csv")
eng = pd.read_csv(ROOT / "english_sample.csv")
eng["observed"] = 100 * eng.mwh / eng.mw / 8760
dist = cdist(train[["east", "north"]], eng[["east", "north"]]) / 1000
train = train.loc[dist.min(1) > 50].copy()
assert len(eng) == 21 and eng.ref.is_unique


def speed(z):
    return z[["v0", "v1", "v2", "v3"]].to_numpy()


def forecast(z, alpha):
    return 100 * capacity_factor(to_height(speed(z), 10, NEW_HUB) * alpha).mean(1)


null = train.observed.mean()
beta = brentq(lambda alpha: forecast(train, alpha).mean() - null, 0.3, 3)
eng["predicted"] = forecast(eng, beta)
eng["null"] = null
eng["fleet"] = np.mean(
    [100 * fleet_cf(v, 10, fleet_class(eng.turbine.to_numpy()), 1.098) for v in speed(eng).T],
    axis=0,
)
eng["block"] = (eng.east // 100000) * 100 + eng.north // 100000
eng.to_csv(q / "english.csv", index=False)
checks = []
for endpoint in ["observed", "longterm"]:
    for model in ["null", "predicted", "fleet"]:
        error = eng[model] - eng[endpoint]
        checks.append(
            dict(
                endpoint=endpoint,
                model=model,
                train=len(train),
                n=len(error),
                min_sep=dist[dist.min(1) > 50].min(),
                beta=beta,
                obs=eng[endpoint].mean(),
                pred=eng[model].mean(),
                mae=error.abs().mean(),
                bias=error.mean(),
                rmse=np.sqrt((error**2).mean()),
                r=eng[model].corr(eng[endpoint]) if model != "null" else np.nan,
            )
        )
w = pd.DataFrame(checks)
print(w.round(3).to_string(index=False))
w.to_csv(q / "transfer.csv", index=False)
# Block bootstrap of paired improvement. Sample whole occupied English squares.
gain = (eng.observed - null).abs() - (eng.observed - eng.predicted).abs()
h = gain.groupby(eng.block).agg(["sum", "size"]).to_numpy()
idx = np.random.default_rng(42).integers(0, len(h), size=(10000, len(h)))
num, den = h[idx].sum(axis=1).T
pcts = np.quantile(num / den, [0.025, 0.975])
pd.Series(dict(blocks=len(h), gain=gain.mean(), low=pcts[0], high=pcts[1])).to_csv(
    q / "bootstrap.csv"
)

# Transfer the signed English discrepancy only as a stress. It is not a bias correction for new designs.
eng["national"] = 25.0
signed = (eng.predicted - eng.observed).mean()
adj = t.copy()
adj.loc[adj.nation == "England", "cf"] -= signed / 100
a1, n1, _ = value(adj)
print("English stress", a1, "losses:", t.site[n1 < 0].tolist())
test = t[["site", "nation", "cf", "node_npv"]].copy()
test["stress_cf"] = adj.cf
test["stress_m"] = n1
test["delay5_m"] = (t.node_npv + 40) / 1.076**5 - 40
test.to_csv(q / "stress_sites.csv", index=False)
fixed = (
    ((eng.national - eng.observed).abs() - (eng.predicted - eng.observed).abs())
    .groupby(eng.block)
    .agg(["sum", "size"])
    .to_numpy()
)
num, den = fixed[idx].sum(axis=1).T
print(
    "National benchmark",
    abs(eng.national - eng.observed).mean(),
    np.quantile(num / den, [0.025, 0.975]),
)
pd.DataFrame(
    [
        dict(case="English transfer", **a1),
        dict(case="Seasonal", **value(t, wind="cf_A")[0]),
        dict(case="Atlas", **value(t, wind="cf_C")[0]),
    ]
).to_csv(q / "stress.csv", index=False)
pd.Series(
    dict(
        mae=abs(eng.national - eng.observed).mean(),
        lo=np.quantile(num / den, 0.025),
        hi=np.quantile(num / den, 0.975),
    )
).to_csv(q / "national_null.csv")

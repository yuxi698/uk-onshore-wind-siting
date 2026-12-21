"""Test price covariance and Scottish export stress on common settlement periods."""

import numpy as np
import pandas as pd
from config import OUT, ROOT

q = OUT / "evidence"
t = pd.read_csv(OUT / "recommended/portfolio.csv")
d = pd.read_csv(ROOT / "settlement.csv")
d["utc"] = pd.to_datetime(d.utc, utc=True)
assert d.utc.is_unique
A = (1 - 1.076**-25) / 0.076
T = A - (1 - 1.076**-20) / 0.076


def metrics(year, label, df, w):
    price = df.Price.to_numpy()
    cp = np.average(price, weights=w)
    return dict(
        year=year,
        series=label,
        n=len(price),
        mean=price.mean(),
        capture=cp,
        ratio=cp / price.mean(),
        corr=np.corrcoef(w, price)[0, 1],
        negative=np.mean(price < 0),
        energy_negative=np.sum(w[price < 0]) / w.sum(),
    )


out = []
for y, sub in d[d.Volume > 0].groupby(d.utc.dt.year):
    for name in ["sw", "ew", "total"]:
        out.append(metrics(y, name, sub, sub[name].to_numpy()))
z = np.load(q / "profiles.npz")
t0 = pd.DatetimeIndex(z["utc"]).tz_localize("UTC")
index = pd.date_range(t0[0], periods=17520, freq="30min")
p = d.set_index("utc").reindex(index)
assert len(p) == 17520 and p.Price.notna().all()
mw = np.repeat(z["net"], 2, axis=0)
ok = p.Volume.to_numpy() > 0
s = t.nation.eq("Scotland").to_numpy()
for name, ix in [("N", np.ones(20, bool)), ("N North", s), ("N South", ~s)]:
    out.append(metrics(2025, name, p[ok], mw[ok][:, ix].sum(axis=1)))
prices = p.Price.to_numpy()[ok]
cp = prices @ mw[ok] / mw[ok].sum(axis=0)
ratio = cp / prices.mean()
# Normalise the market mean to the benchmark to isolate covariance from the price level.
normal = 72.24 * ratio
cash = t[["site", "gen_gwh", "node_npv"]].copy()
cash["capture"] = cp
cash["ratio"] = ratio
cash["normalised"] = normal
cash["merchant"] = t.node_npv + (normal - 72.24) * t.gen_gwh * A / 1000
cash["tail"] = t.node_npv + (normal - 72.24) * t.gen_gwh * T / 1000
cash["breakeven_mean"] = t.lcoe / ratio
cash.to_csv(q / "price_sites.csv", index=False)
# Annual cash required to cover a present-value shortfall. Eligible energy is
# held at benchmark MWh. This is a levelised gap, without a CfD settlement rule.
gaps = []
for key in ["node_npv", "merchant", "tail"]:
    net = cash[key].to_numpy()
    for years, factor in [(20, A - T), (25, A)]:
        for rule, shortfall in [
            ("pooled", max(0.0, -net.sum())),
            ("separate", np.maximum(-net, 0).sum()),
        ]:
            gaps.append(
                dict(
                    revenue=key,
                    years_paid=years,
                    rule=rule,
                    loss_m=shortfall,
                    annual_m=shortfall / factor,
                    gbp_per_total_mwh=shortfall / factor * 1000 / cash.gen_gwh.sum(),
                    projects_in_deficit=int((net < 0).sum()),
                )
            )
pd.DataFrame(gaps).to_csv(q / "support.csv", index=False)
pd.DataFrame(out).to_csv(q / "prices.csv", index=False)
print(pd.DataFrame(out).round(4).to_string(index=False))
print(
    "Merchant",
    cash.merchant.sum(),
    sum(cash.merchant > 0),
    "tail",
    cash["tail"].sum(),
    sum(cash["tail"] > 0),
    "required",
    sum(t.gen_gwh * t.lcoe) / sum(t.gen_gwh * ratio),
)
# Resample paired days in calendar order within each day. A moving seven-day block wraps at year end.
daily = pd.DataFrame(
    {
        "p": p.Price.where(ok),
        "v": np.where(ok, mw.sum(1), 0),
        "r": np.where(ok, mw.sum(1) * p.Price, 0),
    },
    index=p.index,
)
daily["n"] = ok.astype(int)
tot = daily.resample("D").sum().to_numpy()
rng = np.random.default_rng(2026)
boot = []
for _ in range(100):
    idx = (rng.integers(0, 365, (100, 53, 1)) + np.arange(7)) % 365
    pr, v, r, n = tot[idx.reshape(100, -1)[:, :365]].sum(1).T
    boot.extend(r * n / (v * pr))
bs = pd.Series(dict(low=np.quantile(boot, 0.025), high=np.quantile(boot, 0.975)))
bs.to_csv(q / "capture_interval.csv")
print(bs)
# Boundary dispatch stress, never a direct connection capacity estimate. Existing excess is excluded.
valid = p[["Limit_MW", "Flow_MW"]].notna().all(axis=1).to_numpy()
margin = (p.Limit_MW - p.Flow_MW).to_numpy()[valid]
a = []
for name, mask in [("Geography", s), ("Include Eccles", s | t.station.eq("Eccles").to_numpy())]:
    injections = mw[valid][:, mask].sum(axis=1)
    for inc in [0, 1000, 2000, 4000]:
        for share in [0.5, 1.0] if inc == 0 else [1.0]:
            excess = np.maximum(share * injections - np.maximum(margin + inc, 0), 0)
            frac = excess.sum() / injections.sum()
            lost = frac * t.gen_gwh[mask].sum() / 1000
            a.append(
                dict(
                    group=name,
                    additional_mw=inc,
                    share=share,
                    periods=len(margin),
                    already_at_limit=(margin <= 0).mean(),
                    exposed=(margin < share * injections - inc).mean(),
                    loss=frac,
                    lost_twh=lost,
                    net_twh=t.gen_gwh.sum() / 1000 - lost,
                    stress_m=t.node_npv.sum() - lost * 72.24 * A,
                )
            )
g = pd.DataFrame(a)
print(g.round(4).to_string(index=False))
g.to_csv(q / "boundary.csv", index=False)
# Compare nearest-point and station risks against project value, without treating export limits as capacity.
access = pd.read_csv(ROOT / "haul.csv")
lay = pd.read_csv(q / "layout.csv")
assert len(access.merge(lay, on=["site", "x", "y"], validate="one_to_one")) == 2380
access["haul"] = (access.spur_m + access.network_m) / 1000
birds = pd.read_csv(ROOT / "spa_check.csv")
assert birds.km.min() > 1 and birds.qualifying.notna().all()
local = (
    access.groupby("site")
    .agg(
        spur=("spur_m", "median"), haul=("haul", "median"), p90=("haul", lambda x: x.quantile(0.90))
    )
    .reset_index()
)
local = local.merge(pd.read_csv(ROOT / "residents.csv"), on="site").merge(
    birds.groupby("site").first().reset_index()[["site", "spa_name", "km"]], on="site"
)
local["harrier"] = local.site.isin(
    birds.loc[(birds.km <= 2) & birds.qualifying.str.contains("Hen harrier"), "site"]
)
assert local.hh500.sum() == 0
local.to_csv(q / "context.csv", index=False)
print(
    "SPA within 2",
    sum(local.km <= 2),
    "median haul",
    access.haul.median(),
    "median spur",
    access.spur_m.median(),
)
print(pd.read_csv(q / "wake.csv").iloc[[15, 19]][["npv_point_cf", "point_cf"]])

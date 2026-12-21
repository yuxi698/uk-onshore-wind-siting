"""Use settlement dates to compare delivery at peak demand and coincident losses.

The solar series is an embedded-fleet proxy. The SCOTEX experiment assumes
non-compensated spill and fixed network flows, not endogenous redispatch.
"""

from config import OUT, ROOT
import numpy as np
import pandas as pd

q = OUT / "comparison"
q.mkdir(exist_ok=True)
t = pd.read_csv(OUT / "recommended/portfolio.csv")
z = np.load(OUT / "evidence/profiles.npz")
dates = pd.date_range(pd.Timestamp(z["utc"][0], tz="UTC"), periods=17520, freq="30min")
j = (
    pd.read_csv(ROOT / "settlement.csv", parse_dates=["utc"])
    .set_index("utc")
    .loc[dates]
    .reset_index()
)
d = pd.read_csv(ROOT / "neso_2025.csv")
assert sorted(d.groupby("SETTLEMENT_DATE").size().unique()) == [46, 48, 50]
df = j.merge(
    d,
    left_on=["SettlementDate", "SettlementPeriod"],
    right_on=["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"],
    validate="one_to_one",
    how="inner",
    sort=False,
)
assert len(df) == 17520 and pd.DatetimeIndex(df.utc).equals(dates)
mw = np.repeat(z["net"], 2, axis=0)
assert np.allclose(mw.sum(0) / 2000, t.gen_gwh)
wind = mw.sum(1)
sun = (df.EMBEDDED_SOLAR_GENERATION / df.EMBEDDED_SOLAR_CAPACITY).to_numpy()
nd = df.ND.to_numpy()
gross = nd + df.EMBEDDED_SOLAR_GENERATION.to_numpy() + df.EMBEDDED_WIND_GENERATION.to_numpy()
mix = pd.DataFrame(dict(wind=wind / 10000, solar=sun, net=nd, adjusted=gross), index=dates)
out = []
for name, frame in [
    ("half_hour", mix),
    ("winter_day", mix.resample("D").mean().loc[lambda x: x.index.month.isin([12, 1, 2])]),
]:
    for load in ["net", "adjusted"]:
        for fraction in [1, 0.1, 0.05, 0.01]:
            n = int(np.ceil(len(frame) * fraction))
            peak = frame.nlargest(n, load)
            out.append(
                dict(
                    scale=name,
                    load=load,
                    share=fraction,
                    n=n,
                    threshold_mw=peak[load].min(),
                    wind=peak.wind.mean(),
                    solar=peak.solar.mean(),
                    wind_p05=peak.wind.quantile(0.05),
                    both_low=((peak.wind < 0.1) & (peak.solar < 0.1)).mean(),
                )
            )
tab = pd.DataFrame(out)
tab.to_csv(q / "peak.csv", index=False)
print(tab.round(4).to_string(index=False))
# Compare timing at the same annual output and the same price index.
# 2030 generic costs are simple DESNZ Annex A inputs, in real 2024 GBP per MWh.
prices = df.Price.to_numpy()
traded = df.Volume.to_numpy() > 0
assert np.isfinite(prices[traded]).all()
nominal = prices[traded].mean()
lcoe = np.average(t.lcoe, weights=t.gen_gwh)
study = wind.sum() / 2e6
rows = []
for label, profile, cost in [("portfolio", wind / 10000, lcoe), ("solar_proxy", sun, 60)]:
    factor = profile.mean()
    ratio = np.average(prices[traded], weights=profile[traded]) / nominal
    rows.append(
        dict(
            series=label,
            profile_cf=factor,
            gw_for_same_energy=study / (8.76 * factor),
            lcoe=cost,
            capture_ratio=ratio,
            value=72.24 * ratio,
            margin=72.24 * ratio - cost,
            required_mean=cost / ratio,
        )
    )
table = pd.DataFrame(rows)
# Timing comparison only. Embedded-fleet CF is distinct from the DESNZ
# reference project CF (12%). There is no cost curve for a new solar fleet.
high = mix.nlargest(876, "adjusted")
table["peak_05_gw"] = table.gw_for_same_energy * high[["wind", "solar"]].mean().to_numpy()
table["equal_energy_shortfall_m"] = -table.margin * study
table["reference_lcoe"] = [58.0, 60.0]
table["reference_margin"] = table.value - table.reference_lcoe
table["reference_solar_gw"] = [np.nan, study / (8.76 * 0.12)]
assert np.allclose(table.peak_05_gw, [4.43115, 2.56394], atol=0.0001)
assert (
    abs(table.equal_energy_shortfall_m.iloc[0] - table.equal_energy_shortfall_m.iloc[1] - 98.0316)
    < 0.001
)
table.to_csv(q / "technology.csv", index=False)
print(table.round(4))
# Apply the two risks to the same MWh before annualising. Zero-volume and
# incomplete grid intervals are left out of every row, including the control.
ok = traded & df.Limit_MW.notna().to_numpy() & df.Flow_MW.notna().to_numpy()
price = prices[ok] * 72.24 / prices[ok].mean()
x = wind[ok]
gap = (df.Limit_MW - df.Flow_MW).to_numpy()[ok]
A = (1 - 1.076**-25) / 0.076
test = []
for name, mask in [
    ("Scotland", t.nation.eq("Scotland")),
    ("Eccles included", t.nation.eq("Scotland") | t.station.eq("Eccles")),
]:
    north = mw[ok][:, mask].sum(axis=1)
    for headroom in [-1, 0, 1000, 2000, 4000]:
        spill = (
            np.zeros_like(x)
            if headroom < 0
            else np.maximum(0.5 * north - np.maximum(gap + headroom, 0), 0)
        )
        y = x - spill
        sales = study * price.dot(y) / x.sum()
        flat = study * 72.24 * y.sum() / x.sum()
        revenue0 = study * 72.24
        test.append(
            dict(
                group=name,
                extra_mw=headroom,
                n=len(y),
                delivered_twh=study * y.sum() / x.sum(),
                loss_pct=100 * spill.sum() / x.sum(),
                capture=np.average(price, weights=y),
                spill_price=np.average(price, weights=spill) if spill.sum() else np.nan,
                annual_m=sales,
                fixed_m=t.node_npv.sum() + (flat - revenue0) * A,
                merchant_m=t.node_npv.sum() + (sales - revenue0) * A,
                interaction_m=study * A * spill.dot(72.24 - price) / x.sum(),
            )
        )
joint = pd.DataFrame(test)
joint.to_csv(q / "joint.csv", index=False)
assert np.allclose(
    joint.merchant_m,
    joint.fixed_m + joint.merchant_m.iloc[0] - t.node_npv.sum() + joint.interaction_m,
)
print(joint.round(3).to_string(index=False))

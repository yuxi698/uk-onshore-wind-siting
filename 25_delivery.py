"""Compare wind and solar at peak demand and stress the Scottish export boundary.

Energy is measured in TWh, costs in GBP/MWh and cash flows in GBP millions.
Each hourly wind value covers two consecutive half-hour settlement periods.
"""

import numpy as np
import pandas as pd

from config import OUT, ROOT

PERIODS = 365 * 48
WIND_MW = 10_000
BENCHMARK = 72.24
SOLAR_LCOE = 60.0
ANNUITY = (1 - 1.076**-25) / 0.076
UNCONSTRAINED = -1  # Historical CSV convention for the control row.


def align_periods(portfolio):
    """Join by local settlement day and period, preserving UTC order across clock changes."""
    with np.load(OUT / "evidence/profiles.npz") as profiles:
        dates = pd.date_range(
            pd.Timestamp(profiles["utc"][0], tz="UTC"), periods=PERIODS, freq="30min"
        )
        wind_mw = np.repeat(profiles["net"], 2, axis=0)
    market = pd.read_csv(ROOT / "settlement.csv", parse_dates=["utc"]).set_index("utc")
    demand = pd.read_csv(ROOT / "neso_2025.csv")
    assert set(demand.groupby("SETTLEMENT_DATE").size()) == {46, 48, 50}
    periods = (
        market.loc[dates]
        .reset_index()
        .merge(
            demand,
            left_on=["SettlementDate", "SettlementPeriod"],
            right_on=["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"],
            validate="one_to_one",
            sort=False,
        )
    )
    assert pd.DatetimeIndex(periods.utc).equals(dates)
    assert np.allclose(wind_mw.sum(axis=0) / 2000, portfolio.gen_gwh)
    return periods, wind_mw


def demand_profiles(periods, wind_mw):
    """Add embedded output back to national demand before ranking peak periods."""
    solar = periods.EMBEDDED_SOLAR_GENERATION
    gross = periods.ND + solar + periods.EMBEDDED_WIND_GENERATION
    return pd.DataFrame(
        {
            "wind": wind_mw.sum(axis=1) / WIND_MW,
            "solar": (solar / periods.EMBEDDED_SOLAR_CAPACITY).to_numpy(),
            "net": periods.ND.to_numpy(),
            "adjusted": gross.to_numpy(),
        },
        index=pd.DatetimeIndex(periods.utc),
    )


def peak_comparison(profiles):
    daily = profiles.resample("D").mean()
    winter = daily[daily.index.month.isin([12, 1, 2])]
    rows = []
    for scale, frame in [("half_hour", profiles), ("winter_day", winter)]:
        for load in ("net", "adjusted"):
            for share in (1, 0.1, 0.05, 0.01):
                peak = frame.nlargest(int(np.ceil(len(frame) * share)), load)
                rows.append(
                    dict(
                        scale=scale,
                        load=load,
                        share=share,
                        n=len(peak),
                        threshold_mw=peak[load].min(),
                        wind=peak.wind.mean(),
                        solar=peak.solar.mean(),
                        wind_p05=peak.wind.quantile(0.05),
                        both_low=((peak.wind < 0.1) & (peak.solar < 0.1)).mean(),
                    )
                )
    return pd.DataFrame(rows)


def equal_energy(portfolio, profiles, prices, traded, energy_twh):
    """Scale embedded solar to annual wind energy. Keep the DESNZ reference case separate."""
    mean_price = prices[traded].mean()
    wind_lcoe = np.average(portfolio.lcoe, weights=portfolio.gen_gwh)
    rows = []
    for label, profile, cost in [
        ("portfolio", profiles.wind.to_numpy(), wind_lcoe),
        ("solar_proxy", profiles.solar.to_numpy(), SOLAR_LCOE),
    ]:
        factor = profile.mean()
        ratio = np.average(prices[traded], weights=profile[traded]) / mean_price
        rows.append(
            dict(
                series=label,
                profile_cf=factor,
                gw_for_same_energy=energy_twh / (8.76 * factor),
                lcoe=cost,
                capture_ratio=ratio,
                value=BENCHMARK * ratio,
                margin=BENCHMARK * ratio - cost,
                required_mean=cost / ratio,
            )
        )
    table = pd.DataFrame(rows)
    peak = profiles.nlargest(int(np.ceil(0.05 * len(profiles))), "adjusted")
    table["peak_05_gw"] = table.gw_for_same_energy * peak[["wind", "solar"]].mean().to_numpy()
    table["equal_energy_shortfall_m"] = -table.margin * energy_twh
    # DESNZ 2030 generic costs in 2024 GBP/MWh. Reference solar capacity factor is 12%.
    table["reference_lcoe"] = [58.0, SOLAR_LCOE]
    table["reference_margin"] = table.value - table.reference_lcoe
    table["reference_solar_gw"] = [np.nan, energy_twh / (8.76 * 0.12)]
    assert np.allclose(table.profile_cf * table.gw_for_same_energy * 8.76, energy_twh)
    assert np.allclose(table.value + table.equal_energy_shortfall_m / energy_twh, table.lcoe)
    return table


def joint_stress(portfolio, periods, wind_mw, prices, traded, energy_twh):
    """Price only delivered energy. Every case uses the same complete settlement periods."""
    complete = traded & periods[["Limit_MW", "Flow_MW"]].notna().all(axis=1).to_numpy()
    price = prices[complete] * BENCHMARK / prices[complete].mean()
    generated = wind_mw.sum(axis=1)[complete]
    gap = (periods.Limit_MW - periods.Flow_MW).to_numpy()[complete]
    baseline_npv = portfolio.node_npv.sum()
    baseline_revenue = energy_twh * BENCHMARK
    scottish = portfolio.nation.eq("Scotland")
    rows = []
    for group, mask in [
        ("Scotland", scottish),
        ("Eccles included", scottish | portfolio.station.eq("Eccles")),
    ]:
        northern = wind_mw[complete][:, mask].sum(axis=1)
        for extra_mw in (UNCONSTRAINED, 0, 1000, 2000, 4000):
            # Existing flows are fixed. Half of the northern output seeks export.
            if extra_mw == UNCONSTRAINED:
                spill = np.zeros_like(generated)
            else:
                available = np.maximum(gap + extra_mw, 0)
                spill = np.maximum(0.5 * northern - available, 0)
            delivered = generated - spill
            sales = energy_twh * price.dot(delivered) / generated.sum()
            flat = baseline_revenue * delivered.sum() / generated.sum()
            rows.append(
                dict(
                    group=group,
                    extra_mw=extra_mw,
                    n=len(delivered),
                    delivered_twh=energy_twh * delivered.sum() / generated.sum(),
                    loss_pct=100 * spill.sum() / generated.sum(),
                    capture=np.average(price, weights=delivered),
                    spill_price=np.average(price, weights=spill) if spill.sum() else np.nan,
                    annual_m=sales,
                    fixed_m=baseline_npv + (flat - baseline_revenue) * ANNUITY,
                    merchant_m=baseline_npv + (sales - baseline_revenue) * ANNUITY,
                    interaction_m=energy_twh
                    * ANNUITY
                    * spill.dot(BENCHMARK - price)
                    / generated.sum(),
                )
            )
    joint = pd.DataFrame(rows)
    assert np.allclose(
        joint.merchant_m,
        joint.fixed_m + joint.merchant_m.iloc[0] - baseline_npv + joint.interaction_m,
    )
    return joint


def main():
    output = OUT / "comparison"
    output.mkdir(exist_ok=True)
    portfolio = pd.read_csv(OUT / "recommended/portfolio.csv")
    periods, wind_mw = align_periods(portfolio)
    profiles = demand_profiles(periods, wind_mw)
    prices = periods.Price.to_numpy()
    traded = periods.Volume.to_numpy() > 0
    assert np.isfinite(prices[traded]).all()
    energy_twh = wind_mw.sum(axis=1).sum() / 2e6
    for name, results in [
        ("peak", peak_comparison(profiles)),
        ("technology", equal_energy(portfolio, profiles, prices, traded, energy_twh)),
        ("joint", joint_stress(portfolio, periods, wind_mw, prices, traded, energy_twh)),
    ]:
        results.to_csv(output / f"{name}.csv", index=False)
        print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

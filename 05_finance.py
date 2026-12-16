"""Step 5 - financial viability (research question 3): CAPEX, revenue, NPV, LCOE, and what they depend on.

All money is in real 2024 pounds, so the discount rate is a real rate too. Cost inputs come from DESNZ,
"Electricity Generation Costs 2025" (Annex A, onshore wind commissioning in 2030, medium case) and the price from
the illustrative Contracts for Difference round (AR7a, February 2026). Every assumption sits in the ASSUME dictionary.

Four analyses:
  1. each of the 20 base sites, and the portfolio, under the base assumptions;
  2. one-at-a-time sensitivity of the portfolio;
  3. Monte Carlo: costs, price, discount rate and yield drawn together 10,000 times -> probability of a positive NPV;
  4. the regional trade-off: portfolios with 0 to 20 Scottish sites, seen by the investor (NPV) and by the
     system (energy actually delivered after grid curtailment north of the Scotland-England boundary).

Outputs: tables/05_finance_sites.csv, 05_finance_portfolio.csv, 05_portfolios.csv, 05_frontier.csv, 05_mc_summary.csv,
         05_mc_sites.csv, 05_assumptions.csv; figures/fig9_finance.png, figures/fig10_tradeoff.png
"""
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from config import FIG, TAB
from style import AQUA, BLUE, INK, INK2, ORANGE, bar_axes, plt, setup_style

sys.stdout.reconfigure(encoding="utf-8")
setup_style()

ASSUME = dict(
    capacity_mw=500,
    lifetime_yrs=25,                 # brief's example; planning consents are typically 20-25 years (DESNZ assumes 35 technically)
    discount_rate=0.076,             # DESNZ medium hurdle rate for onshore wind (real, pre-tax)
    predevelopment_gbp_per_kw=80,    # DESNZ 2025, medium
    construction_gbp_per_kw=1300,    # DESNZ 2025, medium, commissioning 2030
    infrastructure_gbp_per_kw=316,   # DESNZ 2025: £16.3m for the 51.6 MW reference plant (on-site works and substation)
    grid_line_gbp_m_per_km=2.08,     # Mott MacDonald / IET (2025): 400 kV overhead line, 15 km case
    fixed_om_gbp_per_mw_yr=18_400,   # DESNZ 2025
    insurance_gbp_per_mw_yr=3_800,   # DESNZ 2025
    network_gbp_per_mw_yr=17_700,    # DESNZ 2025: connection and use-of-system charges (flat national assumption)
    decommissioning_gbp_per_mw=31_900,   # DESNZ 2025, medium, paid in the final year
    price_gbp_per_mwh=72.24,         # AR7a onshore wind strike price in 2024 prices (constant-price benchmark)
    merchant_price_gbp_per_mwh=67.6,     # scenario only, not an observed annual capture price
    usd_per_gbp=1.30,                # illustrative exchange rate, used for brief comparisons
)
# share of potential wind output turned down because of network constraints in 2025/26 (NESO, "The Balancing Act", Nov 2026)
CURTAILMENT = {"Scotland": 0.28, "England": 0.005, "Wales": 0.005, "Northern Ireland": 0.0}
# indicative locational transmission charge (£/kW/yr), NESO Final TNUoS Tariffs 2026/27, intermittent generator
TNUOS = {"north_scotland": 27.14, "south_scotland": 15.52, "north_england": 4.38, "wales_midlands": -0.36, "south_west": -3.95,
         "south_east": -0.27}
# Monte Carlo ranges: (low, mode, high) of a triangular distribution
MC = dict(construction_gbp_per_kw=(1000, 1300, 1700), predevelopment_gbp_per_kw=(40, 80, 210), discount_rate=(0.065, 0.076, 0.089),
          price_gbp_per_mwh=(67.6, 72.24, 92.0))
MC_CF_COMMON_SD = 0.05        # year-to-year and model-wide error of yield (relative)
MC_CF_SITE_SD = 0.05          # site-specific error of the capacity factor (absolute; the farm-level check has a 5-point mean error)
N_MC, SEED = 10_000, 7


def calc_NPV(annual_revenue, lifetime_yrs, CAPEX, dis=0.05, OPEX=0, end_cost=0):
    """Coursework helper, extended with an optional end-of-life cost: NPV = -CAPEX + sum of discounted net cash flows."""
    flows = [(annual_revenue - OPEX) / (1 + dis) ** t for t in range(1, lifetime_yrs + 1)]
    return sum(flows) - CAPEX - end_cost / (1 + dis) ** lifetime_yrs


def calc_LCOE(capex, opex, annual_generation, lifetime, discount_rate, end_cost=0):
    """Coursework helper: (CAPEX + discounted OPEX) / discounted generation, in money per MWh."""
    df = np.array([1 / (1 + discount_rate) ** t for t in range(1, lifetime + 1)])
    return (capex + (opex * df).sum() + end_cost * df[-1]) / (annual_generation * df).sum()


def irr(capex, net_annual, lifetime, end_cost=0):
    lo, hi = -0.5, 1.0
    for _ in range(80):                                   # bisection on the discount rate that makes NPV zero
        mid = (lo + hi) / 2
        if calc_NPV(net_annual, lifetime, capex, mid, 0, end_cost) > 0:
            lo = mid
        else:
            hi = mid
    return mid


def payback(capex, net_annual, rate, lifetime, end_cost=0):
    """First year in which cumulative discounted net cash flow covers the CAPEX (NaN if never)."""
    cum = np.cumsum([net_annual / (1 + rate) ** t for t in range(1, lifetime + 1)])
    cum[-1] -= end_cost / (1 + rate)**lifetime
    hit = np.nonzero(cum >= capex)[0]
    return float(hit[0] + 1) if len(hit) else np.nan


def tnuos_zone(row):
    if row.nation == "Scotland":
        return "north_scotland" if row.region == "Scotland (north)" else "south_scotland"
    if row.nation == "Wales" or row.region in ("West Midlands (England)", "East Midlands (England)"):
        return "wales_midlands"
    if row.region in ("North East (England)", "North West (England)", "Yorkshire and The Humber"):
        return "north_england"
    if row.region == "South West (England)":
        return "south_west"
    return "south_east"


def evaluate(sites, **over):
    """Per-site finance table under the base assumptions, with any of them overridden by keyword."""
    a = dict(ASSUME, **{k: v for k, v in over.items() if k in ASSUME})
    mw = a["capacity_mw"]
    cf = sites.capacity_factor * over.get("cf_factor", 1.0)
    gen = mw * 8760 * cf                                                          # MWh per year, before grid curtailment
    capex_plant = mw * 1000 * (a["predevelopment_gbp_per_kw"] + a["construction_gbp_per_kw"] + a["infrastructure_gbp_per_kw"])
    capex_grid = sites.grid_km * a["grid_line_gbp_m_per_km"] * 1e6
    capex = capex_plant + capex_grid
    network = a["network_gbp_per_mw_yr"]
    if over.get("locational_tnuos"):
        network = sites.apply(tnuos_zone, axis=1).map(TNUOS) * 1000              # £/kW/yr -> £/MW/yr
        network = network.where(sites.nation != "Northern Ireland", a["network_gbp_per_mw_yr"])
    opex = np.broadcast_to(mw * (a["fixed_om_gbp_per_mw_yr"] + a["insurance_gbp_per_mw_yr"] + network), len(sites))
    revenue = gen * a["price_gbp_per_mwh"]
    decom = mw * a["decommissioning_gbp_per_mw"]
    r, n = a["discount_rate"], a["lifetime_yrs"]
    out = pd.DataFrame(dict(
        site=sites.site, area=sites.area, nation=sites.nation, capacity_factor=cf, generation_gwh=gen / 1e3,
        delivered_gwh=gen / 1e3 * (1 - sites.nation.map(CURTAILMENT)),
        capex_plant_m=capex_plant / 1e6, capex_grid_m=capex_grid / 1e6, capex_m=capex / 1e6, opex_m_yr=opex / 1e6, revenue_m_yr=revenue / 1e6))
    out["npv_m"] = [calc_NPV(rv, n, cx, r, ox, decom) / 1e6 for rv, cx, ox in zip(revenue, capex, opex)]
    out["lcoe"] = [calc_LCOE(cx, ox, g, n, r, decom) for cx, ox, g in zip(capex, opex, gen)]
    out["irr_pct"] = [100 * irr(cx, rv - ox, n, decom) for rv, cx, ox in zip(revenue, capex, opex)]
    out["payback_yrs"] = [payback(cx, rv - ox, r, n, decom) for rv, cx, ox in zip(revenue, capex, opex)]
    return out


def portfolio(t, label):
    lc = float((t.lcoe * t.generation_gwh).sum() / t.generation_gwh.sum())       # generation-weighted
    return dict(case=label, scottish_sites=int((t.nation == "Scotland").sum()), capex_bn=round(t.capex_m.sum() / 1e3, 2),
                generation_twh=round(t.generation_gwh.sum() / 1e3, 1), delivered_twh=round(t.delivered_gwh.sum() / 1e3, 1),
                revenue_bn_yr=round(t.revenue_m_yr.sum() / 1e3, 2), npv_bn=round(t.npv_m.sum() / 1e3, 2), lcoe=round(lc, 1),
                lcoe_delivered=round(float((t.lcoe * t.generation_gwh).sum() / t.delivered_gwh.sum()), 1),
                sites_with_positive_npv=int((t.npv_m > 0).sum()), mean_cf_pct=round(100 * t.capacity_factor.mean(), 1))


# ------------------------------------------------------------------ 1. base case
sites = pd.read_csv(TAB / "04_sites.csv")
base = evaluate(sites)
base.round({key:(4 if key=="capacity_factor" else 2) for key in base.select_dtypes(include="number")}).to_csv(TAB / "05_finance_sites.csv", index=False)
print(base.round(1).to_string(index=False))
pd.DataFrame([dict(assumption=k, value=v) for k, v in ASSUME.items()]).to_csv(TAB / "05_assumptions.csv", index=False)

# ------------------------------------------------------------------ 2. one-at-a-time sensitivity
cases = [
    ("Base case (CfD strike £72.24, 7.6%, 25 yr)", {}),
    ("Low price £67.6/MWh", dict(price_gbp_per_mwh=ASSUME["merchant_price_gbp_per_mwh"])),
    ("Brief's price: US$103/MWh (£79.2)", dict(price_gbp_per_mwh=103 / ASSUME["usd_per_gbp"])),
    ("Price £92/MWh (upper scenario)", dict(price_gbp_per_mwh=92.0)),
    ("Discount rate 5% (brief)", dict(discount_rate=0.05)),
    ("Discount rate 8.9% (DESNZ high)", dict(discount_rate=0.089)),
    ("Construction cost low (£1,000/kW)", dict(construction_gbp_per_kw=1000)),
    ("Construction cost high (£1,700/kW)", dict(construction_gbp_per_kw=1700)),
    ("Capacity factor −10%", dict(cf_factor=0.9)),
    ("Capacity factor +10%", dict(cf_factor=1.1)),
    ("Lifetime 35 years (DESNZ)", dict(lifetime_yrs=35)),
    ("Locational network charges (TNUoS 2026/27)", dict(locational_tnuos=True)),
]
port = pd.DataFrame([portfolio(evaluate(sites, **kw), label) for label, kw in cases])
port.to_csv(TAB / "05_finance_portfolio.csv", index=False)
print(port.drop(columns=["scottish_sites", "delivered_twh", "lcoe_delivered"]).to_string(index=False))
b = port.iloc[0]
merchant = ASSUME["merchant_price_gbp_per_mwh"]
gap = base.lcoe - merchant
topup = (gap.clip(lower=0) * base.generation_gwh / 1e3).sum()
print("break-even price of the portfolio: £%.1f/MWh | sites above the merchant price: %d, top-up £%.0fm/yr (£%.1f/MWh over all output)" % (
    b.lcoe, int((gap > 0).sum()), topup, topup * 1e3 / base.generation_gwh.sum()))
print("base case: CAPEX £%.1fbn (US$%.1fbn), grid share %.1f%%, generation %.1f TWh/yr" % (
    b.capex_bn, b.capex_bn * ASSUME["usd_per_gbp"], 100 * base.capex_grid_m.sum() / base.capex_m.sum(), b.generation_twh))

# ------------------------------------------------------------------ 3. Monte Carlo (closed-form annuity, all sites at once)
rng = np.random.default_rng(SEED)
n_s, a = len(sites), ASSUME
draw = {k: rng.triangular(*v, N_MC) for k, v in MC.items()}
cf = np.clip(sites.capacity_factor.to_numpy()[None, :] * rng.normal(1, MC_CF_COMMON_SD, (N_MC, 1)) + rng.normal(0, MC_CF_SITE_SD, (N_MC, n_s)), 0.05, 0.65)
gen = a["capacity_mw"] * 8760 * cf
capex = a["capacity_mw"] * 1000 * (draw["predevelopment_gbp_per_kw"] + draw["construction_gbp_per_kw"] + a["infrastructure_gbp_per_kw"])[:, None] \
    + sites.grid_km.to_numpy()[None, :] * a["grid_line_gbp_m_per_km"] * 1e6
opex = a["capacity_mw"] * (a["fixed_om_gbp_per_mw_yr"] + a["insurance_gbp_per_mw_yr"] + a["network_gbp_per_mw_yr"])
r = draw["discount_rate"][:, None]
annuity = (1 - (1 + r) ** -a["lifetime_yrs"]) / r
decom = a["capacity_mw"] * a["decommissioning_gbp_per_mw"] * (1 + r) ** -a["lifetime_yrs"]
npv = (gen * draw["price_gbp_per_mwh"][:, None] - opex) * annuity - capex - decom
lcoe = (capex + opex * annuity + decom) / (gen * annuity)
pn = npv.sum(axis=1) / 1e9
mc_sites = pd.DataFrame(dict(site=sites.site, nation=sites.nation, prob_positive_npv_pct=(100 * (npv > 0).mean(axis=0)).round(1),
                             npv_p5_m=np.percentile(npv, 5, axis=0) / 1e6, npv_median_m=np.median(npv, axis=0) / 1e6,
                             npv_p95_m=np.percentile(npv, 95, axis=0) / 1e6, lcoe_p5=np.percentile(lcoe, 5, axis=0),
                             lcoe_median=np.median(lcoe, axis=0), lcoe_p95=np.percentile(lcoe, 95, axis=0))).round(1)
mc_sites.to_csv(TAB / "05_mc_sites.csv", index=False)
plc = (lcoe * gen).sum(axis=1) / gen.sum(axis=1)
mc_sum = pd.DataFrame([dict(draws=N_MC, prob_portfolio_npv_positive_pct=round(100 * float((pn > 0).mean()), 1), npv_p5_bn=round(float(np.percentile(pn, 5)), 2),
                            npv_median_bn=round(float(np.median(pn)), 2), npv_p95_bn=round(float(np.percentile(pn, 95)), 2),
                            lcoe_p5=round(float(np.percentile(plc, 5)), 1), lcoe_median=round(float(np.median(plc)), 1),
                            lcoe_p95=round(float(np.percentile(plc, 95)), 1),
                            sites_with_prob_above_50pct=int((mc_sites.prob_positive_npv_pct > 50).sum()))])
mc_sum.to_csv(TAB / "05_mc_summary.csv", index=False)
print(mc_sites[["site", "nation", "prob_positive_npv_pct", "lcoe_p5", "lcoe_median", "lcoe_p95"]].to_string(index=False))
print(mc_sum.T.to_string(header=False))
rank = {k: abs(np.corrcoef(v, pn)[0, 1]) for k, v in draw.items()}
print("rank of drivers in the Monte Carlo (|correlation| with portfolio NPV):", {k: round(v, 2) for k, v in sorted(rank.items(), key=lambda kv: -kv[1])})

# ------------------------------------------------------------------ 4. alternative portfolios and the Scotland frontier
alts = [("Base: at most four sites per region", sites), ("No regional cap", pd.read_csv(TAB / "04_sites_nocap.csv")),
        ("England and Wales only", pd.read_csv(TAB / "04_sites_ew.csv"))]
ports = pd.DataFrame([portfolio(evaluate(s), label) for label, s in alts])
ports.to_csv(TAB / "05_portfolios.csv", index=False)
print(ports.to_string(index=False))
fs = pd.read_csv(TAB / "04_frontier_sites.csv")
front = pd.DataFrame([dict(portfolio(evaluate(g.reset_index(drop=True)), f"{k} Scottish sites allowed"), scot_max=k) for k, g in fs.groupby("scot_max")])
front = front.drop_duplicates("scottish_sites").reset_index(drop=True)
front.to_csv(TAB / "05_frontier.csv", index=False)
print(front[["scottish_sites", "generation_twh", "delivered_twh", "npv_bn", "lcoe", "lcoe_delivered", "sites_with_positive_npv"]].to_string(index=False))


# Contract duration, line-cost overlap, unpaid curtailment and the full illustrative brief.
# Capital, annual revenue, net present value and levelised cost use GBP throughout.
gen=base.generation_gwh.to_numpy()*1000
r0=a["discount_rate"]
rfx=a["usd_per_gbp"]
A=lambda y: (1-(1+r0)**(-y))/r0
D=base.delivered_gwh.to_numpy()*1000
gap=gen*(base.lcoe.to_numpy()-a["price_gbp_per_mwh"])
loss_pv=(gen-D)*a["price_gbp_per_mwh"]*A(25)
full=evaluate(sites,discount_rate=0.05,price_gbp_per_mwh=103/rfx,predevelopment_gbp_per_kw=0,
    construction_gbp_per_kw=2000/rfx,infrastructure_gbp_per_kw=0,grid_line_gbp_m_per_km=590*500/1e6/rfx,
    fixed_om_gbp_per_mw_yr=0,insurance_gbp_per_mw_yr=0,network_gbp_per_mw_yr=0,decommissioning_gbp_per_mw=0)
tail=base.copy()
tail.npv_m += gen*(merchant-a["price_gbp_per_mwh"])*(A(25)-A(20))/1e6
unpaid=base.copy()
unpaid.npv_m -= loss_pv/1e6
unpaid.generation_gwh=unpaid.delivered_gwh
unpaid.revenue_m_yr=D*a["price_gbp_per_mwh"]/1e6
unpaid.lcoe *= gen/D
more=pd.DataFrame([portfolio(t1,lab) for t1,lab in [
 (tail,"20 years at 72.24 then 5 at 67.6 (revenue column year 1)"),
 (unpaid,"Only delivered MWh paid"),
 (evaluate(sites,grid_line_gbp_m_per_km=0),"No incremental line"),
 (full,"Brief joint case: 5% USD103 USD2m/MW USD590/MW-km no opex or terminal cost")]])
more.to_csv(TAB/"05_extra_cases.csv",index=False)
print(more.to_string(index=False))
print("Annual shortfall to site LCOE at benchmark, GBP million",gap.clip(min=0).sum()/1e6)
print("Uniform unpaid loss at break-even (%)",100*base.npv_m.sum()*1e6/(gen.sum()*a["price_gbp_per_mwh"]*A(25)))
print("Share of postulated lost revenue needed to break even (%)",100*(1-base.npv_m.sum()*1e6/loss_pv.sum()))
print("Base discounted payback for positive projects",base.loc[base.npv_m>0,"payback_yrs"].agg(["min","max"]))
print("NPV positive at fixed base price (%)",100*np.mean((((a["price_gbp_per_mwh"]-lcoe)* (a["capacity_mw"] * 8760 * cf)).sum(axis=1))>0))
print("NPV positive at fixed low price (%)",100*np.mean((((merchant-lcoe)* (a["capacity_mw"] * 8760 * cf)).sum(axis=1))>0))
# ------------------------------------------------------------------ Figure 9: site LCOE and tornado
colr = {"Scotland": BLUE, "England": ORANGE, "Wales": AQUA, "Northern Ireland": "#8a8a8a"}
fig = plt.figure(figsize=(8.5, 5.1))
ax = fig.add_axes([0.05, 0.16, 0.36, 0.74])
srt = base.merge(mc_sites[["site", "lcoe_p5", "lcoe_p95"]]).sort_values("lcoe", ascending=False).reset_index(drop=True)
ax.barh(srt.site, srt.lcoe, color=[colr[n] for n in srt.nation], height=0.66)
ax.hlines(np.arange(len(srt)), srt.lcoe_p5, srt.lcoe_p95, color=INK, linewidth=0.7, zorder=4)
for j, s in srt.iterrows():
    ax.text(s.lcoe_p95 + 1.0, j, f"{s.lcoe:.0f}", va="center", fontsize=7.5, color=INK)
ax.axvline(ASSUME["price_gbp_per_mwh"], color=INK, linewidth=1.0)
ax.axvline(merchant, color=INK, linewidth=1.0, linestyle=(0, (3, 2)))
ax.text(ASSUME["price_gbp_per_mwh"] + 0.6, len(srt) - 0.2, "CfD strike\n£72.24", fontsize=7.5, color=INK, va="bottom")
ax.text(merchant - 0.6, len(srt) - 0.2, "Low\n£67.6", fontsize=7.5, color=INK, va="bottom", ha="right")
bar_axes(ax)
ax.set_xlim(0, max(srt.lcoe_p95.max(), 80) * 1.1)
ax.set_ylim(-0.6, len(srt) + 1.6)
ax.tick_params(labelsize=7.5)
ax.set_xlabel("LCOE (£/MWh) and 5th–95th percentiles")
ax.set_title("Levelised cost of each site", loc="left", fontweight="bold")
ax.legend(handles=[Line2D([], [], marker="s", linestyle="", markersize=6, markerfacecolor=c, markeredgecolor="none", label=n)
                   for n, c in colr.items() if n in set(base.nation)], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=7.5)
ax2 = fig.add_axes([0.665, 0.16, 0.325, 0.74])
sens = port.iloc[1:].copy()
sens["case"]=["Price £67.60","Price £79.23","Price £92","Discount rate 5%","Discount rate 8.9%","Build £1,000/kW","Build £1,700/kW","Yield −10%","Yield +10%","Life 35 years","Zonal charge proxy"]
sens["delta"] = sens.npv_bn - b.npv_bn
sens = sens.sort_values("delta")
ax2.barh(sens.case.str.replace(r" \(.*\)", "", regex=True), sens.delta, color=[ORANGE if d < 0 else BLUE for d in sens.delta], height=0.62)
for j, (_, s) in enumerate(sens.iterrows()):
    ax2.text(s.delta + (0.15 if s.delta >= 0 else -0.15), j, f"{s.npv_bn:+.2f}", va="center", ha="left" if s.delta >= 0 else "right", fontsize=7.5, color=INK)
ax2.axvline(0, color=INK, linewidth=0.8)
bar_axes(ax2)
lim = np.abs(sens.delta).max() * 1.45
ax2.set_xlim(-lim, lim)
ax2.tick_params(labelsize=7.5)
sign = "−" if b.npv_bn < 0 else "+"
ax2.set_xlabel(f"Change in portfolio NPV (£bn) from {sign}£{abs(b.npv_bn):.1f}bn\nlabels show the resulting NPV")
ax2.set_title("Sensitivity to individual assumptions", loc="left", fontweight="bold")
fig.savefig(FIG / "fig9_finance.png")
plt.close(fig)

# ------------------------------------------------------------------ Figure 10: uncertainty and the regional trade-off
fig = plt.figure(figsize=(7.2, 3.9))
ax = fig.add_axes([0.07, 0.16, 0.36, 0.72])
ax.hist(pn, bins=60, color=BLUE, alpha=0.85)
ax.axvline(0, color=INK, linewidth=0.9)
ax.axvline(b.npv_bn, color=ORANGE, linewidth=1.4)
ax.text(b.npv_bn, ax.get_ylim()[1] * 0.97, " base case", color=INK, fontsize=7.5, va="top")
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.set_yticks([])
ax.set_xlabel("Portfolio NPV (£bn)")
ax.set_title(f"NPV is positive in {mc_sum.prob_portfolio_npv_positive_pct[0]:.0f}% of {N_MC:,} draws", loc="left", fontweight="bold", fontsize=9)
x = front.scottish_sites
kb = int((sites.nation == "Scotland").sum())
ax1 = fig.add_axes([0.56, 0.58, 0.42, 0.32])
ax1.plot(x, front.npv_bn, color=BLUE, linewidth=2, marker="o", markersize=3)
ax1.axhline(0, color=INK, linewidth=0.6)
ax1.set_ylabel("NPV (£bn)")
ax1.set_title("NPV before curtailment", loc="left", fontweight="bold", fontsize=9)
ax2 = fig.add_axes([0.56, 0.16, 0.42, 0.28])
ax2.plot(x, front.generation_twh, color="#9a9a9a", linewidth=1.6, marker="o", markersize=3)
ax2.plot(x, front.delivered_twh, color=ORANGE, linewidth=2, marker="o", markersize=3)
ax2.text(x.iloc[3], front.generation_twh.iloc[3] + 0.80, "potential output", fontsize=7.5, color=INK2, ha="center", va="bottom")
ax2.text(x.iloc[3], front.delivered_twh.iloc[3] - 0.85, "after curtailment", fontsize=7.5, color=INK2, ha="center", va="top")
ax2.set_ylim(front.delivered_twh.min() - 0.6, front.generation_twh.max() + 0.6)
ax2.set_ylabel("TWh per year")
ax2.set_xlabel("Scottish sites in the portfolio of 20")
ax2.set_title("Generation and delivery", loc="left", fontweight="bold", fontsize=9)
for axx in (ax1, ax2):
    for sp in ("top", "right"):
        axx.spines[sp].set_visible(False)
    axx.axvline(kb, color=INK, linewidth=0.6, linestyle=(0, (3, 2)))
    axx.set_xticks(range(0, int(x.max()) + 1, 2))
    axx.yaxis.grid(True, color="#e7e7e7", linewidth=0.8)
    axx.set_axisbelow(True)
ax1.text(kb - 0.2, ax1.get_ylim()[1], "Scotland cap = 8", fontsize=7, color=INK2, va="top", ha="right")
fig.savefig(FIG / "fig10_tradeoff.png")
plt.close(fig)
print("saved finance tables and figures 9 and 10")

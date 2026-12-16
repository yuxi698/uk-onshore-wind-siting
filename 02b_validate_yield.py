"""Step 2b - check the calibrated yield model against load factors of individual modern wind farms.

The calibration in step 2 uses one national number. Here the model is tested farm by farm, on large
transmission-connected farms for which NESO publishes annual load factors (higher of metered output and notified
output, so they are close to what the farm could have produced without grid curtailment).

Two versions of the model are compared at each farm:
  "fleet turbine"  - the turbine of the farm's size class, as used for the national calibration (older, smaller rotors);
  "modern turbine" - the low-wind turbine assumed for the new sites.
These farms were built between 2013 and 2024, so the question is which of the two describes recent farms better.

Source of the observations: NESO (2026) "Final Annual Load Factors for 2026/27 TNUoS Tariffs".
Outputs: tables/02b_farm_validation.csv, tables/02b_farm_validation_summary.csv, figures/figA2_farm_validation.png
"""
import sys

import numpy as np
import pandas as pd

from config import CELL, FIG, NX, NY, OUT, TAB, X0, Y1
from style import BLUE, INK, INK2, plt, setup_style
from wind_model import FLEET_CLASSES, NEW_HUB, capacity_factor, fleet_class

sys.stdout.reconfigure(encoding="utf-8")
setup_style()
# farm: load factors (%) for 2022/23, 2023/24, 2024/25; None = omitted. Viking 44.6 is a partial period. The key is searched in the REPD site name.
OBS = {
    "South Kyle": [None, 29.1, 31.1],
    "Douglas West": [47.0, 35.9, 29.4],
    "Kype Muir": [35.1, 31.4, 29.3],
    "Dorenell": [42.6, 39.4, 42.6],
    "Stronelairg": [42.9, 38.3, 41.0],
    "Pen y Cymoedd": [33.7, 37.5, 29.8],
    "Kilgallioch": [38.9, 34.4, 38.3],
    "Twentyshilling": [49.1, 43.6, 47.9],
    "Windy Rig": [53.2, 49.5, 46.9],
    "Halsary": [49.7, 45.6, 47.9],
    "Creag Riabhach": [None, 36.9, 32.4],
    "Whitelee": [28.4, 27.0, 28.1],
    "Viking": [None, None, 44.6],
}
L = np.load(OUT / "layers.npz")
repd = pd.read_pickle(TAB / "repd_clean.pkl")
op = repd[(repd["Technology Type"] == "Wind Onshore") & (repd["Development Status (short)"] == "Operational") & repd.x.notna() & repd.mw.notna()]
rows = []
for farm, lf in OBS.items():
    m = op[op["Site Name"].str.contains(farm, case=False, na=False, regex=False)]
    if m.empty:
        print("not found in REPD:", farm)
        continue
    r = ((Y1 - m.y) // CELL).astype(int).clip(0, NY - 1).to_numpy()
    c = ((m.x - X0) // CELL).astype(int).clip(0, NX - 1).to_numpy()
    cls = fleet_class(pd.to_numeric(m["Turbine Capacity (MW)"], errors="coerce").to_numpy())
    hub = L["hub_B"][r, c]                                    # calibrated mean speed at the hub height of the new turbine
    cf_fleet = [capacity_factor(h * (FLEET_CLASSES[k][2] / NEW_HUB) ** (1 / 7), FLEET_CLASSES[k][1]) for h, k in zip(hub, cls)]
    cf_modern = L["cf_B"][r,c]  # same seasonal integration as for proposed sites
    obs = [x for x in lf if x is not None]
    rows.append(dict(farm=farm, capacity_mw=round(float(m.mw.sum())), year=int(pd.to_datetime(m["Operational"], dayfirst=True, errors="coerce").dt.year.max()),
                     hub_wind_ms=round(float(np.average(hub, weights=m.mw)), 2), observed_pct=round(float(np.mean(obs)), 1),
                     observed_min=min(obs), observed_max=max(obs), years=len(obs),
                     fleet_turbine_pct=round(100 * float(np.average(cf_fleet, weights=m.mw)), 1),
                     modern_turbine_pct=round(100 * float(np.average(cf_modern, weights=m.mw)), 1)))
v = pd.DataFrame(rows)
v.to_csv(TAB / "02b_farm_validation.csv", index=False)
print(v.to_string(index=False))
summ = []
for col, label in (("fleet_turbine_pct", "fleet turbine"), ("modern_turbine_pct", "modern turbine")):
    err = v[col] - v.observed_pct
    summ.append(dict(model=label, farms=len(v), mean_observed=round(v.observed_pct.mean(), 1), mean_modelled=round(v[col].mean(), 1),
                     mean_error_points=round(err.mean(), 1), mean_abs_error_points=round(err.abs().mean(), 1),
                     r=round(float(np.corrcoef(v.observed_pct, v[col])[0, 1]), 2)))
summ = pd.DataFrame(summ)
summ.to_csv(TAB / "02b_farm_validation_summary.csv", index=False)
print(summ.to_string(index=False))

s = summ.iloc[1]
fig, ax = plt.subplots(figsize=(5.6, 5.0))
ax.plot([15, 55], [15, 55], color="#b5b5b5", linewidth=0.8, zorder=1)
ax.errorbar(v.observed_pct, v.modern_turbine_pct, xerr=[v.observed_pct - v.observed_min, v.observed_max - v.observed_pct], fmt="o", color=BLUE,
            markersize=5, ecolor="#9a9a9a", elinewidth=0.8, zorder=3)
for _, f in v.iterrows():
    offsets={"Halsary":(-15,-12),"Whitelee":(-36,6),"Windy Rig":(-35,-13),"Dorenell":(-30,6),"Viking":(9,6),"Stronelairg":(-54,1),"Creag Riabhach":(-55,2),"Kype Muir":(-50,-9),"Kilgallioch":(10,-8),"Douglas West":(14,2),"South Kyle":(-42,-10),"Pen y Cymoedd":(-16,-13)}
    ax.annotate(f.farm,(f.observed_pct,f.modern_turbine_pct),xytext=offsets[f.farm],textcoords="offset points",fontsize=7.5,color=INK,arrowprops=dict(arrowstyle="-",color=INK2,lw=.5))
ax.set_xlim(15, 55)
ax.set_ylim(15, 55)
ax.set_aspect("equal")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.set_xlabel("NESO load factor, available observations (%)\nbars show observed ranges")
ax.set_ylabel("Modelled net capacity factor, modern turbine (%)")
ax.set_title(f"{len(v)} farms: r = {s.r:.2f}, mean error {s.mean_error_points:+.1f} points", loc="left", fontsize=9, color=INK)
fig.savefig(FIG / "figA2_farm_validation.png")
plt.close(fig)

"""Cross the spatial yield assumption with the five-year price tail for the chosen sites.

Money is real GBP millions. A GWh sold at GBP 1/MWh earns GBP 0.001 million.
Hold the capital and fixed operating costs constant between yield cases.
"""

import numpy as np
import pandas as pd

from config import OUT

FIXED = 72.24
TAIL = 67.60
CABLE_COST = 2.08
discount = 1.076 ** -np.arange(1, 26, dtype=float)
years = discount.sum()
last_five = discount[20:].sum()
portfolio = pd.read_csv(OUT / "recommended/portfolio.csv").set_index("site")
wind = pd.read_csv(OUT / "evidence/wake.csv").set_index("site")
assert portfolio.index.equals(wind.index)

tables = []
for label, gwh in [("area", portfolio.gen_gwh), ("rotor_locations", wind.point_cf * 4380)]:
    values = pd.DataFrame(index=portfolio.index)
    values["sampling"] = label
    values["energy_gwh"] = gwh
    initial = (gwh * FIXED / 1000 - 19.95) * years - portfolio.capex_m - 15.95 * discount[-1]
    values["fixed_m"] = initial
    values["tail_m"] = initial + (TAIL - FIXED) * gwh * last_five / 1000
    values["required_tail_gbp_mwh"] = FIXED - initial * 1000 / (gwh * last_five)
    values["max_route_fixed_km"] = portfolio.route_km + initial / CABLE_COST
    values["max_route_tail_km"] = portfolio.route_km + values.tail_m / CABLE_COST
    expected = portfolio.node_npv if label == "area" else wind.npv_point_cf
    np.testing.assert_allclose(initial, expected, rtol=0, atol=1e-4)
    tables.append(values)

result = pd.concat(tables)
result.to_csv(OUT / "evidence/contract.csv")
print(result.loc["N16"].round(4).to_string())

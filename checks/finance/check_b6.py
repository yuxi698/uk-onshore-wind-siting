"""Test D.3 and D.6 when the two Northumberland sites count as north of the B6 boundary.

N07 and N08 stand in England but connect at Eccles, on the Scottish side of B6. The report's
stress groups projects by country. Regroup them by network side and repeat both calculations.
Uses only the standard library and sites.csv.
"""
import argparse
import csv
from itertools import combinations
from pathlib import Path

BASE, RATE = 72.24, 0.076            # GBP/MWh and real discount rate
NORTH, ELSEWHERE = 0.05, 0.005       # unpaid losses in the D.6 stress


def annuity(years):
    return (1 - (1 + RATE) ** -years) / RATE


A20, A25 = annuity(20), annuity(25)
FIXED_COST = 19.95 * A25 + 15.95 / (1 + RATE) ** 25      # GBP million per site, after CAPEX
# Prices reported in D.6 for years 1 to 20. Other sites receive the middle price.
LOW, MIDDLE, HIGH = 67.043, 72.494, 76.175
REPORTED = {**dict.fromkeys(("N01", "N04", "N05", "N06"), LOW),
            **dict.fromkeys(("N02", "N15", "N16", "N17", "N18"), HIGH)}


def load(root):
    with (root / "sites.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 20
    sites = []
    for r in rows:
        energy, cost = float(r["gen_gwh"]) / 1000, float(r["capex_m"]) + FIXED_COST
        sites.append(dict(site=r["site"], station=r["station"], energy=energy, cost=cost,
                          fixed=float(r["node_npv"]) + cost,
                          indexed=float(r["indexed_tail_npv_m"]) + cost,
                          country=r["nation"] == "Scotland",
                          network=r["nation"] == "Scotland" or r["station"] == "Eccles"))
    assert [s["site"] for s in sites if s["network"] and not s["country"]] == ["N07", "N08"]
    return sites


def break_even(sites, group, revenue):
    """Unpaid loss north of the line that removes portfolio NPV with 0.5% lost elsewhere."""
    npv = sum(s[revenue] - s["cost"] for s in sites)
    north = sum(s[revenue] for s in sites if s[group])
    south = sum(s[revenue] for s in sites if not s[group])
    return 100 * (npv - ELSEWHERE * south) / north


def reported_prices(sites, group):
    out = {}
    for s in sites:
        loss = NORTH if s[group] else ELSEWHERE
        price = REPORTED.get(s["site"], MIDDLE)
        out[s["site"]] = (s["indexed"] + s["energy"] * A20 * (price - BASE)) * (1 - loss) - s["cost"]
    return out


def lowest_mean(sites, group, count):
    """Lowest delivered mean at which `count` contract prices keep all twenty sites viable."""
    nodes = {}
    for s in sites:
        loss = NORTH if s[group] else ELSEWHERE
        floor = BASE + (s["cost"] / (1 - loss) - s["indexed"]) / (s["energy"] * A20)
        old = nodes.get(s["station"], (-1e9, 0))
        nodes[s["station"]] = (max(old[0], floor), old[1] + s["energy"] * (1 - loss))
    order = sorted(nodes.values())
    total, best = sum(w for _, w in order), 1e9
    for cut in combinations(range(1, len(order)), count - 1):
        edge = [0, *cut, len(order)]
        best = min(best, sum(order[b - 1][0] * sum(w for _, w in order[a:b])
                             for a, b in zip(edge, edge[1:])) / total)
    return best


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        table = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def main(root, out):
    sites = load(root)
    limits, prices = [], []
    for group, label in (("country", "Scottish sites, as reported"),
                         ("network", "Sites connected north of B6")):
        npv = reported_prices(sites, group)
        weakest = min(npv, key=npv.get)
        limits.append(dict(grouping=label, output_twh=round(sum(s["energy"] for s in sites if s[group]), 4),
                           break_even_fixed_pct=round(break_even(sites, group, "fixed"), 2),
                           break_even_indexed_tail_pct=round(break_even(sites, group, "indexed"), 2),
                           viable_at_reported_prices=sum(v > 0 for v in npv.values()),
                           weakest_site=weakest, weakest_npv_m=round(npv[weakest], 2)))
        for count in (1, 2, 3):
            mean = lowest_mean(sites, group, count)
            prices.append(dict(grouping=label, contract_prices=count, lowest_mean_gbp_mwh=round(mean, 3),
                               within_72_24="yes" if mean <= BASE else "no"))
    a, b = limits
    assert (a["break_even_fixed_pct"], b["break_even_fixed_pct"]) == (13.73, 11.49)
    assert (a["viable_at_reported_prices"], a["weakest_site"], a["weakest_npv_m"]) == (20, "N02", 9.48)
    assert (b["viable_at_reported_prices"], b["weakest_site"], b["weakest_npv_m"]) == (19, "N08", -12.33)
    assert [p["lowest_mean_gbp_mwh"] for p in prices] == [75.5, 72.705, 71.565, 75.5, 73.058, 71.87]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "b6_limits.csv", limits)
    write(out / "b6_prices.csv", prices)
    for r in limits:
        print(f"{r['grouping']}: {r['output_twh']:.2f} TWh, break-even loss {r['break_even_fixed_pct']}%, "
              f"{r['viable_at_reported_prices']} viable at the reported prices "
              f"({r['weakest_site']} at {r['weakest_npv_m']} million GBP).")
    for r in prices:
        print(f"{r['grouping']}, {r['contract_prices']} price(s): {r['lowest_mean_gbp_mwh']} GBP/MWh, "
              f"within 72.24: {r['within_72_24']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path.cwd(), help="Repository root")
    parser.add_argument("--out", type=Path, default=Path("b6_results"), help="Output directory")
    args = parser.parse_args()
    main(args.root, args.out)

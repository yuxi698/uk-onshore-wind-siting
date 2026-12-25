"""Rebuild fixed-price cash flows from the study's archived project rows."""

import argparse
import csv
import io
import math
from pathlib import Path
from zipfile import ZipFile

PRICE = 72.24                    # real GBP per MWh
DISCOUNT = 0.076
LIFE = 25
OPEX = 19.95                     # GBP million per site per year
DECOM = 15.95                    # GBP million per site in year 25
MEMBER = "recommended/portfolio.csv"


def read_rows(root, source):
    path = root / source
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            data = z.read(MEMBER).decode("utf-8-sig")
    else:
        data = path.read_text(encoding="utf-8-sig")
    rows = sorted(csv.DictReader(io.StringIO(data)), key=lambda x: x["site"])
    if [r["site"] for r in rows] != [f"N{i:02d}" for i in range(1, 21)]:
        raise ValueError("Expected each site N01 to N20 exactly once")
    return rows


def series(initial, annual, terminal):
    # The initial expenditure occurs at year 0. Operating flows arrive at year-end.
    undisc = pv = -initial
    path = [(-initial, -initial, undisc, pv)]
    for t in range(1, LIFE + 1):
        flow = annual - (terminal if t == LIFE else 0)
        discount_flow = flow / (1 + DISCOUNT) ** t
        undisc += flow
        pv += discount_flow
        path.append((flow, discount_flow, undisc, pv))
    return path


def first_year(path, column):
    return next((t for t, cash in enumerate(path) if cash[column] >= 0), None)


def summary(site, capex, annual, terminal, path):
    inc = path[LIFE][3] - path[20][3]
    return {
        "site": site, "capex_m": capex, "net_operating_cash_m_per_year": annual,
        "decommissioning_m": terminal, "simple_payback_years": capex / annual,
        "first_undiscounted_year_end": first_year(path, 2),
        "first_discounted_year_end": first_year(path, 3),
        "discounted_balance_year20_m": path[20][3], "npv_m": path[LIFE][3],
        "pv_years21_to_25_m": inc, "last_five_share_of_npv_pct": 100 * inc / path[LIFE][3],
    }


def write(rows, filename):
    with filename.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()})


def check(root, source, out):
    paths, by_site = [], []
    for row in read_rows(root, source):
        capex = float(row["capex_m"])
        # GWh times GBP/MWh divided by 1,000 gives GBP millions.
        net = float(row["gen_gwh"]) * PRICE / 1000 - OPEX
        path = series(capex, net, DECOM)
        if not math.isclose(path[-1][3], float(row["node_npv"]), rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"Independent NPV differs from the GSP benchmark for {row['site']}")
        paths.append(path)
        by_site.append(summary(row["site"], capex, net, DECOM, path))

    initial = math.fsum(r["capex_m"] for r in by_site)
    annual = math.fsum(r["net_operating_cash_m_per_year"] for r in by_site)
    terminal = len(paths) * DECOM
    total = series(initial, annual, terminal)
    portfolio = summary("Portfolio", initial, annual, terminal, total)
    trajectory = []
    for t, (flow, discounted, cumulative, net_pv) in enumerate(total):
        if not math.isclose(net_pv, math.fsum(path[t][3] for path in paths), abs_tol=1e-7, rel_tol=0):
            raise ValueError(f"Site balances do not sum to the portfolio balance at year {t}")
        trajectory.append({
            "year": t, "cash_m": flow, "discounted_cash_m": discounted,
            "undiscounted_balance_m": cumulative, "discounted_balance_m": net_pv,
            "sites_undiscounted_nonnegative": sum(path[t][2] >= 0 for path in paths),
            "sites_discounted_nonnegative": sum(path[t][3] >= 0 for path in paths),
        })
    checks = (first_year(total, 2), first_year(total, 3),
              trajectory[20]["sites_discounted_nonnegative"],
              round(portfolio["last_five_share_of_npv_pct"], 1))
    if checks != (11, 20, 7, 99.3):
        raise ValueError(f"Current inputs differ from the reported benchmark: {checks}")
    out.mkdir(parents=True, exist_ok=True)
    write([portfolio] + by_site, out / "payback_summary.csv")
    write(trajectory, out / "payback_years.csv")
    print(f"Simple payback {initial/annual:.3f} years. First nonnegative year-end {checks[0]}.")
    print(f"Discounted recovery in year {checks[1]} with {checks[2]} sites at break-even or above.")
    print(f"Discounted balance at year 20: GBP {total[20][3]:.3f}m. NPV: GBP {total[-1][3]:.3f}m.")
    print(f"Years 21-25 including decommissioning contribute {checks[3]:.1f}% of NPV.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path.cwd(),
                        help="Repository root (default: working directory)")
    parser.add_argument("--source", type=Path, default=Path("reference.zip"),
                        help="ZIP archive or portfolio.csv relative to root")
    parser.add_argument("--out", type=Path, default=Path("payback_results"),
                        help="Output directory relative to working directory")
    args = parser.parse_args()
    check(args.root, args.source, args.out)

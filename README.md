# Where should the UK add 10 GW of onshore wind?

This repository holds the code, data and results behind the BENV0093 report. The study selects twenty 500 MW survey areas in Great Britain from a UK-wide land screen. The question is whether each project can cover its own costs while respecting land, spacing and network concentration limits. The national screen includes Northern Ireland. Comparable grid supply point (GSP) data cover Great Britain only.

[Twenty sites and cash flows](sites.csv) · [Archived results and figures](reference.zip) · [Source notes](SOURCES.md) · [Further checks](checks/EXTENSIONS.md)

![Proposed survey areas with project NPVs, local footprints and transmission corridors](shortlist.png)

| Geographic choice | Generation, TWh/year | CAPEX, £bn | Revenue, £bn/year | NPV, £bn | LCOE, £/MWh | Positive projects |
|---|---:|---:|---:|---:|---:|---:|
| Initial connected ranking | 29.36 | 18.05 | 2.12 | 0.93 | 69.38 | 15 |
| Four replacements | 30.09 | 18.15 | 2.17 | 1.40 | 68.02 | 19 |
| Proposed allocation | 30.81 | 18.47 | 2.23 | 1.66 | 67.35 | 20 |

All three rows price routes at 1.25 times straight-line distance to a screened GSP and use £72.24/MWh for 25 years. The proposed design allows six sites per zone. Limits of four or five allow at most 18 or 19 individually profitable projects under the new filters, so the financial advantage includes that change in policy. All twenty areas still require consent, on-site measurements, ecology and access surveys, and firm transmission offers.

## Run locally

Extract the project to a new directory. From that directory run the following in a fresh 64-bit Python 3.12 environment.

~~~text
python -m pip install -r requirements.txt
python run.py
python run.py --check
~~~

The calculation runs offline after installation and takes several minutes. It writes to `outputs/`, keeps logs in `outputs/logs` and stops on a failed check. Disconnected spatial weights can occur around islands. Both input archives are checked against their published checksums. `python run.py --check` compares a completed run with the published values through `verify_run.py`. `python run.py --from-step 15` repeats the allocation and everything after it.

`python -m unittest -v test_study` runs small independent examples without a completed run. `python verify_d6.py` repeats Appendix D.6 with the standard library and `sites.csv` alone. Keep any changes to inputs in a separate directory, because the checks expect the published assumptions.

## Where each result comes from

Paths are relative to `outputs/` after a run, except those starting with `checks/` or `results/` and files in the project root. [reference.zip](reference.zip) holds the result tables and figures, without the large arrays and draw-level values. Its folder `initial` has selected tables from `outputs/baseline` and `outputs/tables`. The files `comparison/decisions.csv`, `comparison/planning_*.csv` and `initial/01_existing_summary.csv` in the archive belong to earlier analyses that the report does not use.

| Report | File | What to check |
|---|---|---|
| Figures 1 and 2 | `context/stages.csv`, `context/sensitivity.csv`, `onshore.csv` | 1,509 onshore records. Eight offshore and 25 onshore cells hold half the operating capacity on the 25 km grid. |
| Figure 5 | `checks/patches/results/` | Connected patches of land scoring at least 3.5. |
| Figure 6 and Appendix C | `sites.csv`, `recommended/portfolio.csv` | N01–N20, in £m. |
| Figure 6C and B.6 | `checks/spatial/results/` | Land that every feasible portfolio shares. |
| Table 4 and E.4 | `checks/finance/results/` | The English yield stress, plan by plan. |
| Section 4.6 | `checks/finance/results/payback_summary.csv` | Simple and discounted payback. |
| Tables 5 and D1 | `recommended/portfolios.csv` | Filter `case` to GSP for Table 5. C, P and N have 15, 19 and 20 positive projects. |
| Tables A1 and A2 | `tables/03_ahp_matrix.csv`, `tables/03_ahp_weights.csv`, `baseline/policies.csv` | Weights and the initial search. |
| Table A3 | `robustness/certificates.csv`, `robustness/decisions.csv` | Variants, choices and retained sites by weighting rule. |
| Tables A4 and A5 | `comparison/certificates.csv`, `comparison/ageing.csv` | Ranking quotas and output decline. The last row of the ageing table is break-even. |
| Section 4.2 and A.7 | `checks/rank_limits/results/` | Where a suitability floor starts to cost money or capacity. |
| B.1 to B.3 and Table B1 | `final/original.csv`, `final/portfolio.csv` | C20 has an NPV of £7.67m with the nearest line (`npv`) and −£17.07m with a GSP route (`node_npv`). |
| Table B3 | `recommended/certificates.csv` | For cases labelled count, read the count and bound columns. |
| Tables B4 and B5 | `evidence/context.csv`, `evidence/packing.csv`, `evidence/wake.csv`, `evidence/price_sites.csv`, `evidence/buffer_sensitivity.csv` | Households, birds, roads, spacing, wakes, capture prices and clearance. |
| Table D2 | `recommended/simulation.csv` | Scale 30. Series `difference` gives the 69% result. |
| D.3 | `recommended/loss_thresholds.csv`, `checks/finance/results/b6_limits.csv` | Break-even losses for Scottish sites, and with N07 and N08 added. |
| D.4 and F.5 | `final/routes.csv`, `welsh_crossings.csv`, `ni_screen.csv` | Welsh routes and the Northern Ireland stress test. |
| Table D3 and D.5 | `evidence/prices.csv`, `evidence/price_sites.csv`, `evidence/support.csv` | Capture prices and annual support gaps. |
| Tables D4 and D5 | `verify_d6.py`, `results/` | The script prints Table D4. `rules.csv` gives Table D5 before rounding. |
| E.3 and Table E2 | `final/validation.csv`, `recommended/transfer.csv` | Errors at 45 mostly Scottish farms, then at 21 English farms. |
| E.5 | `evidence/errors.csv` | 79 farm-years, 58 with earlier observations. |
| E.6 | `checks/replay/results/` | The same contract prices in 2023 and 2024. |
| Table F2 | `recommended/stations.csv`, `recommended/certificates.csv` | Cases starting with `omit_` give the maximum number of sites. |

Figure files keep their archive names. Figures A1, A2, B2 and E1 in the report are archive plots A3, A4, B4 and A1. Archive plots B2, B3, D1, D2, E2, E3 and F2 are not in the report.

## Read the outputs

Start with [the 20-row register](sites.csv). It contains the fixed-price benchmark and separate tests of site sampling and market exposure. Project NPVs are in £m.

| Folder | Contents |
|---|---|
| `context` | The planning register by stage and nation, missing data and grid tests |
| `tables`, `baseline` | Land screen, weights, and the initial ranking (C01–C20) |
| `final` | The four-site exchange (R labels), farm validation and Welsh routes |
| `recommended` | The proposed allocation (N01–N20), fixed-price finance and simulations |
| `robustness` | Alternative weights. The `pass_285` case requires eligibility in at least 285 of 300 draws. |
| `comparison` | TOPSIS and ageing tests, survey grid offsets (`mesh.csv`, `repair.csv`), solar at peak demand (`peak.csv`, `technology.csv`), and export limits combined with market prices (`joint.csv`) |
| `evidence` | The final turbine layout, wakes, access, market prices and English farm-years. `boundary.csv` shows export exposure with and without the two sites that connect at Eccles. |

The layout under `evidence` is final. The one under `recommended` is an earlier step on the original lattice. In `joint.csv`, an `extra_mw` of −1 is the control without the boundary constraint.

### Units and field names

* **node_npv** is the GSP benchmark in £m. **npv** in the portfolio tables is the line-only diagnostic. In portfolios.csv the aggregate NPV is in £bn. **km2** is distance in km to the nearest GSP within 2 km of a qualifying line. **route_km** includes the route allowance.
* Capacity factors are fractions. Annual output is in GWh. LCOE is £/MWh. The financial model uses 500 MW per project. Each layout represents 119 machines at 4.2 MW, or 499.8 MW.
* For flat cell ID i, row = i // 660 and column = i % 660. British National Grid cell centres in metres are 1,000 × (column + 0.5) east and 1,230,000 − 1,000 × (row + 0.5) north. Site east/north fields are in km. Layout x/y fields are in metres.
* onshore.csv leaves missing capacities and coordinates blank. [location_audit.csv](location_audit.csv) records how five projects without coordinates were handled.

### Order of the scripts

1. Stage 01 cleans the planning register. Stages 03–09 score the land, grow connected footprints and appraise the initial ranking. Scripts 00 and 02 built the archived land layers. They need the course wind file and separately licensed data, so a normal run skips them.
2. Stages 10–14 list the candidate footprints, validate the wind model and test the four-site exchange and Welsh routes.
3. Stage 15 solves the full allocation with HiGHS via SciPy. Stage 16 prices each project and tests the wind model in England. Stage 17 draws the first maps.
4. Stages 18–21 place turbines, estimate wakes and test market prices and export limits.
5. Stage 22 audits the planning register. Stages 23–25 and 27–29 run the preference, ranking, ageing, peak demand, grid offset and contract tests.
6. The `optional_` scripts rebuild the archived household, bird, road and threshold summaries from licensed data. See [SOURCES.md](SOURCES.md).

The optimisation certificate covers the finite candidate list. Checks after the allocation refine only the selected sites. Each price, yield and curtailment stress is a separate counterfactual, so do not add their losses. Stage 25 combines price and export losses on a common sample.

Supported by National Energy SO Open Data. [SOURCES.md](SOURCES.md) lists every source and licence.

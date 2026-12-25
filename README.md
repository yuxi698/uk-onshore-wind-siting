# Where should the UK add 10 GW of onshore wind?

This study selects twenty survey areas in Great Britain from a UK-wide land screen. The question is whether each 500 MW project can cover its own costs while respecting land, spacing and network concentration limits. The national screen includes Northern Ireland. Comparable grid supply point data cover Great Britain only.

[View the twenty sites and cash flows](sites.csv) · [Download the results](reference.zip) · [Read the source notes](SOURCES.md)

![Proposed survey areas with project NPVs, local footprints and transmission corridors](shortlist.png)

| Geographic choice | Generation, TWh/year | CAPEX, £bn | Revenue, £bn/year | NPV, £bn | LCOE, £/MWh | Positive projects |
|---|---:|---:|---:|---:|---:|---:|
| Initial connected ranking | 29.36 | 18.05 | 2.12 | 0.93 | 69.38 | 15 |
| Four replacements | 30.09 | 18.15 | 2.17 | 1.40 | 68.02 | 19 |
| Proposed allocation | 30.81 | 18.47 | 2.23 | 1.66 | 67.35 | 20 |

All three rows price routes at 1.25 times straight-line distance to a screened grid supply point (GSP) and use £72.24/MWh for 25 years. The proposed design allows six sites per zone. Limits of four or five allow at most 18 or 19 individually profitable projects under the new filters. The financial advantage includes that change in policy.

The household and bird screens led to revised turbine positions within the same twenty footprints. Of 2,380 initial coordinates, 52 recur in the same project. The refined geometry has 2,380 machines with a minimum spacing of 632 m. Eight preliminary positions intersected The Wash SPA. None remain inside it. Special Protection Areas can affect birds well beyond their boundaries.

### From grid cells to turbine centres

The post-allocation test uses 1,221 located wind projects. Of 2,380 positions passing household and bird screens, 69 entered the separation ring of a rated project. Four more failed after a capacity proxy was introduced and another seventeen after allowing a full rotor radius. The algorithm kept 2,290 points fixed and moved 90 in their own footprints. Minimum clearance beyond the adopted exclusion is 0.98 m. Surveyed boundaries are essential at that tolerance. [See the assumptions](SOURCES.md#existing-wind-and-grid-thresholds).

The weakest project, N16, needs an average £68.95/MWh during years 21–25 at site-mean wind or £71.15/MWh using turbine locations. At a £67.60/MWh tail the latter loses £4.81m. Both cases fix the first twenty years at £72.24/MWh.

Under the 2025 generation pattern, simulated output earns 88.05% of the average APXMIDP index price. At a time-average £72.24/MWh, the resulting real NPV is £1.41bn if only years 21–25 are indexed and −£1.28bn if all years are indexed. This test isolates timing and does not forecast future prices.

The weakest project has a £4.46m margin at the footprint mean and £1.47m under turbine-level sampling. An extra 2.15 km of overhead line would absorb the footprint-based margin. With unpaid losses of 0.5% outside Scotland, the portfolio breaks even at 13.73% Scottish curtailment. All twenty areas require consent, on-site measurements, ecology and access surveys, and firm transmission offers.

The full-market case leaves an annual gap of £115.50m across the portfolio or £138.90m if each project must break even separately. The calculation discounts constant annual payments at 7.6% over 25 years. In **outputs/evidence/support.csv**, years_paid is the duration of the hypothetical payment, with 25 years of generation in every case. The rate per MWh uses total portfolio generation even for the separate rule. Actual support payments would depend on the contract terms and future market prices.

## Unpaid curtailment and contract prices

With market prices in years 21–25 and a 0.5% unpaid loss at every site, the portfolio keeps £1.29bn of NPV while N16, N17 and N18 fall below zero. A higher contract price at Creyke Beck and Osbaldwick, offset by a lower price elsewhere, makes all twenty positive. If Scottish losses rise to 5%, no two price levels cover every project at a delivered mean of £72.24/MWh. Three do. These prices are fitted to the stress itself and do not forecast an auction.

Run `python verify_d6.py` from the project root to repeat the tests. It needs only the standard library and `sites.csv`. [Method and tables](results/README.md).

## Further tests

[Four additional checks](checks/EXTENSIONS.md) cover connected high-scoring land, ranking thresholds, land shared by every feasible portfolio, and the same contract prices in 2023 and 2024. They run on the archived inputs from the project root. Each folder under `checks/` holds its script, results and source credits.

## Existing wind capacity

[Map of onshore projects by stage](register.png) · [Matched density maps](density.png) · [Project coordinates and capacities](onshore.csv)

The onshore file retains 1,509 distinct REPD IDs, including 90 records without rated capacity and five without coordinates. Empty fields are missing values. Stages 01 and 09 supply exploratory comparisons. Use stage 22 for the report maps. The stage 22 map shows all 1,504 located records with a separate overlay for two documented centres and two indicative proxies. [See the location sources](location_audit.csv). The resulting 1,508 points can overlap. UK planned capacity with a known rating totals 18.53 GW, including 7.50 GW with consent awaiting construction. Project phases and repowering make these gross figures unsuitable for estimating net additions.

The 25 km grid contains all operating points, including those in coastal cells. Eight offshore cells and 25 onshore cells hold half the corresponding national capacity. The ordering holds across 12 combinations of origin and size, and when adding construction projects. Relative to occupied cells, those counts represent 25% offshore and 10% onshore. The smaller offshore count coexists with greater concentration within the occupied onshore grid. Both results survive all 12 grid definitions. The registered points do not map the land or sea area leased.

## How preferences affect selection

For fixed footprints, all 300 perturbations admit the original 20 choices. The optimum under the union of eligible variants limits what any draw can earn. The original portfolio reaches that value. Giving half the weight to population and landscape together changes two footprints, reducing NPV by £10.03m. The alternatives share 89 and 91 of the original 100 cells. The detailed checks for the baseline layouts do not carry over to these altered boundaries.

## Evidence from British studies

On the same physical and financial screens, AHP and TOPSIS retain the same twenty choices when each admits 8,895 variants. With a tighter quota of 7,281, the upper bounds fall to seventeen sites under AHP and nineteen under TOPSIS. For the original twenty, an annual production decline of 0.85% erases the fixed-price portfolio NPV. Re-optimising for a 0.5% decline admits at most twelve positive projects. The historical UK decline is a sensitivity assumption.

Using the 2025 embedded solar profile, an equal-energy comparison requires 34.26 GW of solar or 10 GW of proposed wind. Over the 876 half-hours of highest adjusted demand, average power is 2.56 GW and 4.43 GW respectively. Neither figure measures firm capacity. The generic PV LCOE and the wind portfolio cost have different scopes. Using the generic onshore wind cost reverses the apparent ranking.

Use the [reference archive](reference.zip) for the figures and the following tables in comparison/. The same tables are rebuilt in outputs/comparison/.

| File | Question |
|---|---|
| rank_audit.csv, rankings.csv, certificates.csv | How much does changing a ranking method or a threshold matter? |
| ageing.csv | How fast can annual generation decline before fixed-price NPV reaches zero? |
| decisions.csv, planning_country.csv | Do national associations between project size and permission persist by country? |
| mesh.csv, repair.csv | Do placement order and survey grid origin affect the layout? |
| peak.csv, technology.csv | What would the alternative solar profile supply in the same high-demand periods? |
| joint.csv | What happens when export constraints and market prices coincide? In extra_mw, −1 is the control without the boundary constraint. |

## Run locally

Extract the project to a new directory. From that directory run the following in a fresh 64-bit Python 3.12 environment. Tests used Windows and the pinned dependencies.

~~~text
python -m pip install -r requirements.txt
python run.py
python run.py --check
~~~

The calculation runs offline after installation and takes several minutes. It creates outputs/logs and stops on a failed check. Disconnected spatial weights can occur around islands. Use the check command alone for an existing complete run. To repeat the allocation and subsequent analysis after a completed upstream run, use `python run.py --from-step 15`. Both input archives are checked against their published checksums. To reproduce the snapshot, start with a clean directory.

## Checking the report

The two connection assumptions explain why the first shortlist has four or five loss-making sites. C20 has an NPV of £7.67m using the nearest line and −£17.07m using a route to the grid supply point. The four-site exchange retains C20. The proposed allocation reopens all twenty places.

| Report item | File relative to the project root | What to check |
|---|---|---|
| Appendix B.1 | `outputs/final/original.csv` | Compare `npv` and `node_npv` for C20 in £m. |
| Table 5 | `outputs/recommended/portfolios.csv` | Filter `case` to GSP. C, P and N have 15, 19 and 20 positive projects. |
| Figure 6 and Appendix C | `sites.csv` | Match N01–N20 against `outputs/recommended/portfolio.csv`. |
| Section 4.5 | `outputs/evidence/layout.csv` | Each footprint contains 119 revised positions. |
| Appendix D.2 | `outputs/recommended/simulation.csv` | Select series `difference` and scale 30 for the paired 69% result. |
| Table A5 | `outputs/comparison/ageing.csv` | The final row gives the annual decline at break-even. |
| Tables D4 and D5 | `verify_d6.py` and `results/rules.csv` | The script prints Table D4. The file gives Table D5 before rounding. |
| Appendix D.6, three prices | `results/three_prices.csv` | Under scenario `asymmetric` all twenty NPVs are positive. N02 is lowest at £9.48m. |

Figure labels in this guide follow the archive file names. In the report dated 25 December 2026, Figures A1, A2, B2 and E1 are archive plots A3, A4, B4 and A1. Archive plots B2, B3, D1, D2, E2, E3 and F2 are not reproduced there. The archive folder **initial** holds the tables from **outputs/baseline**.

Use `python -m unittest -v test_study` for small, independent examples before running the study. The full `python run.py --check` command calls the subject-specific checks in `verify_run.py`. It compares rounded public values with fresh outputs. These checks expect the published assumptions. Keep any changes to inputs in a separate experiment directory.

## Read the outputs

* **outputs/context** contains Figures 1, 2 and F2, onshore.csv, the four UK nations by development stage, missing-data audit and grid tests. For each grid, half_cells is the smallest number of cells needed to reach 50% of MW. The east and north shifts are fractions of cell width. The grid tables identify cells by their south-west corner.
* **outputs/robustness** contains Figure A3, draws.csv, preferences.csv and six fixed-catalogue allocation tests. Compare variants by catalogue ID. The two substitute footprints are identified in substitutions.csv. Pass thresholds are evaluated before rounding. The pass_285 case requires eligibility under at least 285 of 300 draws. The mean_score column of the pass and union solutions stores the corresponding order statistic.


Start with [the 20-row register](sites.csv). It contains the original financial benchmark and separate tests of site sampling and market exposure. All project NPVs in this register are in £m. **outputs/evidence/layout.csv** is the refined layout. The earlier layout under outputs/recommended is an intermediate check on the original lattice. Both are illustrative.

| File under outputs/evidence | Interpretation |
|---|---|
| before_buffer.csv, relocations.csv | Starting points and an audit trail for each of the 90 moves |
| buffer_sensitivity.csv | Four independently restarted clearance scenarios in Appendix B.11 |
| contract.csv | Financial results at two spatial scales, including N16 tail prices |
| layout.csv and packing.csv | Final positions and spacing within each footprint |
| context.csv | Occupied postcode exposure, nearest bird designation and road network measures |
| wake.csv | Directional array losses, power-curve estimates and the turbine-level sampling sensitivity |
| validation_panel.csv and errors.csv | 79 complete English farm-years and 58 tests using earlier years for calibration |
| prices.csv, capture_interval.csv and price_sites.csv | Observed and simulated capture ratios, seven-day block resampling and fixed or indexed returns |
| boundary.csv | SCOTEX exposure with and without two Northumberland sites assigned to Eccles |
| figures/ | Figures 7, 10, B2, D1 and E3 for the updated analysis |

## Find the results

Use **outputs/recommended** for the land allocation and the fixed-price benchmark. The public reference archive contains the same result tables and report figures including the individual exclusion map (F1), precomputed from the full GIS inputs. It omits large intermediate arrays, draw-level values and some alternative allocations. Extract it separately from any live run.

| File under outputs/recommended | Contents |
|---|---|
| portfolio.csv | N01–N20 with WGS84 coordinates, resource, network proxy, exposure and finances |
| portfolios.csv | Common pricing scenarios for the initial (C), four-change (P), proposed (N) and four-per-zone (Z4) sets |
| certificates.csv | Feasible project counts, solver bounds, filtering choices and separation |
| final_cells.npz and layout.csv | Twenty disjoint 100-cell footprints and the preliminary lattice positions |
| stations.csv | TEC name checks, operator information and deferral scenarios |
| simulation.csv and paired_draws.csv | Joint spatial errors, 10,000 paired cash flows and results by correlation scale |
| delivery.csv and loss_thresholds.csv | Three regional and financial comparisons under curtailment |
| english.csv, transfer.csv and bootstrap.csv | English transfer observations, errors and block-resampled performance |
| stress.csv and stress_sites.csv | Alternate wind fields and an English common-error scenario |
| figures/ | Selection charts and earlier comparisons. Use the evidence figures above for the final layout and price test |

**outputs/final** contains the earlier four-change comparison and its upstream candidate catalogue. The C and R labels there identify the initial and replacement projects. **outputs/baseline** documents the original land selection. The new N labels are ordered by decreasing footprint northing.

### Reproduction sequence

1. Stage 01 describes the planning register. Stages 03–04 score suitable land. Stages 07–09 enforce connectivity and test sensitivity. The default run starts with processed national layers.
2. Stage 10 grows three alternatives at each viable centre. Stage 11 performs buffered spatial validation. Stages 12–14 compare a four-site exchange and analyse Welsh route avoidance.
3. Stage 15 solves the full binary allocation and counterfactuals with HiGHS via SciPy. For cases labelled count, read the count and bound columns. Financial values of an arbitrary partial selection are not maximised. For profit cases, the objective is in £m and the certificate covers the enumerated alternatives only.
4. Stage 16 prices each project, checks point spacing across sites and tests transfer to England. Stage 17 draws the initial portfolio charts.
5. Stage 18 places turbines on the filtered 100 m grid. Stage 19 tests matched annual generation, calculates Jensen wakes and forms capped half-hourly profiles from hourly winds. Stage 20 estimates price and transfer exposure. Stage 21 draws the updated figures. The final check includes site membership, cash flows, spacing, transfer errors, capture values and export stress.
6. Stage 22 reconciles the wind records and national statistics. Stage 23 uses the stage 15 solver with alternative weights and the original eligible land, project positions test and cash flows.

7. Stage 24 compares selection rules and asset ageing. Stage 25 aligns power, demand, prices and export limits. Stage 26 analyses British planning decisions. Stage 27 samples the siting mesh and retries spacing conflicts. Stage 28 produces Figures A4, B3 and D2. Stage 29 recalculates term and route break-even conditions for both spatial yield assumptions.

The optimisation certificate covers the finite initial catalogue. Post-allocation checks refine only the selected sites. The fixed price, adjusted wind yield, market exposure and export stresses are separate counterfactuals. Stage 25 combines price and export losses on a common sample. Adding the losses independently would overstate damage in the Scottish half-export case by £486m.

### Units and assumptions

* **node_npv** is the GSP benchmark in £m. The field **npv** in the full portfolio table is the line-only diagnostic. In portfolios.csv the aggregate NPV is in £bn. **km2** is distance in km to the nearest GSP within 2 km of a qualifying line. **route_km** includes the route allowance.
* Capacity factors are fractions. Annual output is in GWh. LCOE is £/MWh. The financial model uses 500 MW per project. Each layout represents 119 machines at 4.2 MW, or 499.8 MW.
* For flat cell ID i, row = i // 660 and column = i % 660. British National Grid cell centres in metres are 1,000 × (column + 0.5) east and 1,230,000 − 1,000 × (row + 0.5) north. Site east/north fields are in km. Layout x/y fields are in metres.
* The December 2026 input snapshot contains aggregated land indicators. Inputs and reproduction limits are documented in [SOURCES.md](SOURCES.md). Supported by National Energy SO Open Data.



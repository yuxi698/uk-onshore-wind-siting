# Can a ranking rule exclude a viable 10 GW portfolio?

Use Python with NumPy, SciPy and pandas. No GIS installation, live network connection or prior pipeline run is needed. From the top of [the archived repository](https://github.com/yuxi698/uk-onshore-wind-siting/tree/7bd3a6c9eeee3e74c7e543faab67ff891ac44188), run the following command after extracting the supplement.

```sh
python checks/rank_limits/check_rank_limits.py
```

Alternatively, run the script from its own directory and pass `--root /path/to/uk-onshore-wind-siting`. Leave Python assertions enabled. The optional `--out` selects a different output directory.

## Scope

The calculation uses the 8,951 financially positive, otherwise eligible variants archived in `reference.zip` under `comparison/rankings.csv`. It takes membership of that initial pool and its two scores as given. Using `inputs.zip`, `reference.zip` and `exposure.csv`, the script reconstructs the search centres and 100-cell footprints for these variants. It checks country, zone, three wind screens, turbine count, GSP assignment, benchmark profitability and agreement with the published AHP scores. No Welsh variant is present in this pool. The original Welsh route adjustment is therefore implicit in pool membership. See stages 03, 08, 10, 15 and 24 for the original pipeline and `SOURCES.md` for input attribution.

Each test orders the same pool by descending score, then ascending catalogue ID. Quota counts variants before merging choices that have identical spatial constraints. The question concerns the largest achievable number of projects, capped at twenty. Witness portfolios demonstrate feasibility, without seeking a maximum financial return. Cost assumptions and clearances refer to the initial screen. Subsequent detailed engineering checks apply only to the original twenty.

## Proof and output guide

1. Within each zone and named station, a centre set of diameter at most 20 km permits one project. Otherwise the station cap bounds its count at two. Add the bounds within each zone and cap each sum at six. This relaxes conflicts across groups, so the sum is an upper bound. In `station_bounds.csv` these regional bounds sum to twenty, attained by the published allocation. Any allocation of twenty must fill every regional bound, including four in Yorkshire and The Humber.
2. Yorkshire has just two eligible station names. Its 2,076 variants yield 739 distinct centre and station pairs at 702 distinct centres. For each pair, `yorkshire.csv` reports the first admitted variant and its one-based national quota under each method. The `row` and `col` indices refer to the search grid. In British National Grid kilometres the centre has easting col + 0.5 and northing 1229.5 − row.
3. Test every pair of sufficiently separated centres within Osbaldwick (645 pairs) against every such pair at Creyke Beck (25,254 pairs). Four cross-distances must also exceed 20 km. Only eleven groups survive. In `quartets.csv` the four keys point to `yorkshire.csv`. The largest entry quota of the four is the earliest quota at which that combination becomes available. Its minimum over all eleven gives a necessary national quota.
4. Full portfolios in `ahp_witness.csv` and `topsis_witness.csv` attain those lower bounds. The script checks disjoint cells, centre distances, regional limits, station limits and positive NPVs. Removing the last variant leaves nineteen feasible projects. In `thresholds.csv` the first quotas for twenty are 8,509 for AHP and 8,716 for TOPSIS. The latter allows nineteen throughout the gap because the archived strict TOPSIS allocation already provides nineteen at 7,281. Use the quota or unrounded scores for replication.
5. The greatest minimum squared centre distance across the eleven groups is 405 square kilometres. Requiring more than 20.125 km eliminates all eleven. The archived strict TOPSIS allocation still supplies nineteen profitable sites with centre spacing above 20.39 km and all AHP scores above three. These are sensitivity results for this discrete catalogue. Centre distance is a project-selection rule and does not measure turbine clearance or site safety.

Codex assisted with the design, implementation and checks of this supplementary test.

## Counts between the two endpoints

Run `python checks/rank_limits/strict.py` from the repository root to reproduce the interval starting at 7,281 admitted variants. This optional extension uses the same source files. The archived strict allocations already reach all five bounds outside the East of England and Yorkshire and The Humber. Those five zones therefore account for fifteen projects. Walpole supplies the first candidate in the East of England. In Yorkshire, every triple must combine two mutually compatible choices at one GSP with a single choice at the other. The calculation checks both possible directions and uses the earliest entry of a complete quartet from the main test.

| Admitted variants | AHP maximum | TOPSIS maximum |
|---|---:|---:|
| 7,281–7,285 | 17 | 19 |
| 7,286–7,917 | 18 | 19 |
| 7,918–8,508 | 19 | 19 |
| 8,509–8,715 | 20 | 19 |
| 8,716–8,951 | 20 | 20 |

`strict.csv` gives the first admissible triple and the Walpole entry point. `steps.csv` supplies the lower endpoints for each plateau. `step_witnesses.csv` verifies the intermediate allocations, and the full-size witnesses come from the main test. The bounds apply to the archived finite catalogue and the stated zone and station limits.

## Where the suitability floor starts to bind

Run `python checks/rank_limits/floors.py` from the repository root. It takes about a minute. For each mean AHP floor it solves the twenty-site allocation on the archived pool with the same zone, station and spacing limits. When twenty projects cannot fit it reports the largest feasible number, and `npv_m` is blank because that solution does not maximise value.

| Floor | Variants | Projects | NPV, £m |
|---:|---:|---:|---:|
| none to 3.09 | 8,951 to 8,671 | 20 | 1,662.978 |
| 3.10 | 8,599 | 20 | 1,662.316 |
| 3.11 | 8,527 | 20 | 1,659.888 |
| 3.12 | 8,428 | 19 | |
| 3.15 | 8,061 | 19 | |
| 3.20 | 7,706 | 18 | |
| 3.25 | 7,281 | 17 | |

The same twenty sites stay optimal up to 3.09. The results apply to this finite catalogue. Claude assisted with this check.

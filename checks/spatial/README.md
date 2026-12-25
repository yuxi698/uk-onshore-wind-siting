# Which land is hard to replace?

From the root run `python checks/spatial/land.py`. The sibling directory `rank_limits/` supplies the footprint reconstruction. Use `--root PATH` for an alternative repository and `--out PATH` to write tables elsewhere. Keep Python assertions enabled.

## A certificate for the common land

The retained catalogue has 8,895 variants. Each portfolio uses twenty individually profitable projects with 100 cells each. Centres must be more than 20 km apart. A named station can serve at most two projects and a zone at most six.

1. Upper-bound the number of projects at each station within each zone by one if the centre diameter is at most 20 km and by two otherwise. Cap each zone sum at six. Since the zone bounds sum to twenty, every full portfolio attains every zone bound.
2. In the zones with no slack, intersect the footprints at each station forced to take a single project. The union of these intersections contains 423 cells. Enumerate all valid four-centre choices for Yorkshire and The Humber. Eleven combinations survive, with 432 combinations of footprints. The intersection of the 432 unions adds 249 cells.
3. Each row of `witness.csv` contains twenty original variant IDs. The script verifies all eight portfolios from their IDs, including disjoint footprints, then checks that their intersection contains exactly the same 672 cells. These witnesses rule out any additional compulsory cell. No assumption about how frequently each portfolio occurs is necessary.

## A test outside the catalogue

In the recommended portfolio remove one of the 672 cells at a time. Keep the other nineteen projects, the original search centre and the other 99 cells fixed. Try every unused cell in the same 10 km disc. Require edge connectivity, the original country and zone, the three wind masks, mean AHP score at least 3, the same nearest named station and a positive fixed-price site NPV under the initial screening calculation. Choose the passing replacement with highest site NPV, breaking ties by ascending cell index.

The original 600 m screening lattice has at least 135 points at every site. Losing a 1 km square can remove at most four. The test therefore retains at least 119 positions under that screen. Detailed engineering, micrositing, route costs, habitat checks and the full hourly model would need to be revisited before selecting any revised footprint.

- `cell_tests.csv` gives one row per removal. A blank replacement means that no single exchange passed. Cell IDs are zero-based indices, row times 660 plus column. The British National Grid cell centre in km is (column + 0.5, 1229.5 − row).
- `fixed_layout` indicates a successful swap in which all original turbine centres remain within the site. This does not certify blade clearance or planning consent.
- `site_summary.csv` includes all twenty sites. Of the 672 tests, 512 pass and 65 retain the original turbine centres. The recorded choices use 33 distinct cells. Each test starts from the original layout. The replacement cells cannot be counted again for simultaneous losses.
- The largest connected block at N01 contains exactly 100 eligible cells. At N20 the 86 successes draw on just two distinct feasible replacements. The script checks both statements.
- To regenerate the data map in Figure 6C, run `python checks/spatial/panel.py` with matplotlib installed. Each 21 by 21 km window is centred on the original search point and north is up. Grey marks other cells in the recommended footprints, teal marks successful swaps and orange marks failed swaps.

See [source notes](../../SOURCES.md). Contains Ordnance Survey data © Crown copyright and database right 2026. Supported by National Energy SO Open Data.

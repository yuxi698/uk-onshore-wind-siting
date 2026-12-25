# Annual wind, price and export tests for Appendices D.6 and E.6

## Reproduction

Use the dependencies in the [wind study](https://github.com/yuxi698/uk-onshore-wind-siting) at commit [7bd3a6c](https://github.com/yuxi698/uk-onshore-wind-siting/tree/7bd3a6c9eeee3e74c7e543faab67ff891ac44188). Keep this directory at `checks/replay/` under the repository root. Run `python checks/replay/replay.py` from that root. Alternatively run from this directory with `python replay.py --root /path/to/uk-onshore-wind-siting --out /path/to/results`. No online requests or prior GIS run are required. Keep Python assertions enabled.

The script reads the existing `sites.csv`, `hourly.npz`, `settlement.csv`, `inputs.zip` and `reference.zip`. It uses the archived recommended portfolio and final layout, together with the E-141/4200 power curve. It rebuilds 36 directional wake sectors including cross-project interactions, applies the 500 MW cap and verifies all 20 published 2025 capture prices to within £0.00001/MWh.

## Additional inputs

- `era5_2023.npz` and `era5_2024.npz` hold UTC hourly 100 m speed in m/s and direction in degrees for N01–N20. The archive contains 18 distinct locations. The 2023 query used the ERA5 coordinates in the original `weather_cells.csv`. The 2024 query used the coordinates in `sites.csv`. Both sets of queries returned the same 2024 hourly observations at all 20 sites. Use the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) with model era5, hourly wind_speed_100m and wind_direction_100m, wind_speed_unit ms and GMT. For the grid-coordinate queries choose nearest cell and elevation nan. Weather data by Open-Meteo.com under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Contains modified Copernicus Climate Change Service information 2026 from [ERA5 single levels](https://doi.org/10.24381/cds.adbb2d47). Neither the European Commission nor ECMWF is responsible for any use of this information.
- `market2023.csv.gz` aligns [Elexon APXMIDP](https://data.elexon.co.uk/bmrs/api/v1/balancing/pricing/market-index?from=2023-01-01&to=2023-01-05&format=csv) price in £/MWh and volume with [NESO day-ahead SCOTEX limits and flows](https://www.neso.energy/data-portal/day-ahead-constraint-flows-and-limits) in MW. Use APXMIDP startTime in UTC. Parse the SCOTEX local timestamps as Europe/London, discard repeated, ambiguous and nonexistent times, then convert to UTC. The same transformation exactly matches the existing 2024 and 2025 SCOTEX columns, including missing values. Contains BMRS data © Elexon Limited copyright and database right 2026 under the [BMRS data licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/). Supported by National Energy SO Open Data.

## Model and checks

Each replay repeats one weather and pricing year over the project horizon with all original real costs fixed. A year always represents 8,760 hours even in the leap year. The first 20 years use the D.6 contract prices fitted to 2025. The last five use the contemporaneous market profile normalised to an arithmetic mean of £72.24/MWh. Zero-volume and missing prices are excluded. Negative prices remain. Annual energy uses all weather hours. Settlement periods that meet the quality checks determine the delivered fraction and capture value separately for each site.

- In `frozen_scale`, fit one factor per project to its reported capacity factor in 2025 after clipping at rated output. Reuse those factors in 2023 and 2024. This tests yield and timing together.
- In `timing_only`, fit the factor again for each year so every project keeps its original annual energy. This isolates the timing effect.
- In `uniform_loss`, deduct 0.5% of output everywhere. In `scottish_loss`, deduct 5% in Scotland and 0.5% in England. Positive-volume samples have 17,500, 17,567 and 17,509 observations in 2023, 2024 and 2025.
- The `export` cases follow stage 25 for Scottish projects and retain 0.5% unpaid loss in England. Assume half of new Scottish generation seeks export. Available capacity is the positive part of the day-ahead limit less scheduled flow plus the specified extra MW. Share any excess proportionally across Scottish projects in that half-hour. These comparisons use the 16,514, 17,206 and 17,409 periods with complete prices, flows and limits. No line costs are added for the hypothetical headroom. These data cannot establish actual curtailment or a need for network reinforcement.

## Reading the results

The output `results/annual.csv` summarises all scenarios and `results/site_year.csv` reports the 20 constituent projects. NPV is in £ million. Uniform pricing always pays £72.24/MWh in the first 20 years. Frozen pricing retains the three D.6 levels and memberships across the replays. Its delivered mean may change. Adjusted pricing shifts all three levels by the same amount to restore the benchmark delivered mean within each replay. The script verifies equal aggregate discounted revenue under adjusted and uniform pricing.

The extra capacity threshold in MW is the minimum associated with a non-negative NPV for every project under frozen prices. In export rows it is blank when even unrestricted Scottish exports fail. It is inapplicable in proportional-loss rows. A strictly positive NPV defines a profitable site.

The two earlier years test transfer of the fitted 2025 specification retrospectively. Their annual yields are simulated. These are conditional comparisons and give no probability of future success. Codex assisted with the analysis, implementation and checks.

## Annual energy and timing

Use `results/attribution.csv` for the controls in E.6. In the Scottish stress case take each site's discounted revenue before deducting costs and multiply it by the ratio of target to original annual MWh. This accounting exercise keeps all capture prices fixed. In `portfolio_total` one multiplier restores portfolio energy to 30.807606 TWh. In `each_site` separate multipliers restore the site's reference energy. The label `observed_weather` indicates simulated generation based on historical reanalysis. These tests do not alter the actual weather data. The separate `timing_only` simulation re-fits the output scale before applying the capacity cap, which can shift capture prices slightly.

## Comparison with aggregate generation

The files `wind_2023.csv.gz` and `wind_2024.csv.gz` contain [Elexon actual aggregated generation per type](https://bmrs.elexon.co.uk/actual-aggregated-generation-per-type) in MW from the [BMRS API](https://data.elexon.co.uk/bmrs/api/v1/generation/actual/per-type?from=2024-01-01T00:00Z&to=2024-01-08T00:00Z). The BMRS attribution and licence above apply. The optional `retrieve_holdout.py` retrieves raw weather, generation and market index data from the providers. Run it from a separate empty folder with the full path to the repository's sites.csv. These online data can change and the archived inputs suffice to rerun all tests.

In `results/fleet.csv` the proposed fleet's simulated production before the new curtailment stresses is compared with GB onshore generation where an APXMIDP trade and an onshore observation both exist. Coverage is 17,429 periods in 2023 and 17,487 in 2024. Pearson correlations of 0.851 and 0.853 indicate similar aggregate timing. The second row for each year omits simultaneous zeros in reported onshore and offshore output. The real fleet and proposed sites differ in location, technology and exposure to existing constraints. This comparison cannot establish the yield of any individual project.

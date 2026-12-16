# UK onshore wind siting

This project screens the UK for twenty 500 MW wind projects. It combines a 1 km suitability index, a land requirement of 100 km² per project and discounted cash flows. The locations are search areas for further investigation. A second selection tests whether the full area can form one edge-connected parcel.

## Run the analysis

Download **Code → Download ZIP**, extract the repository and open a terminal in the extracted folder. Use a fresh Python 3.12 environment. The scripts were tested on Windows with Python 3.12.9. The input archive is part of the repository. No login, API key or separate data download is required for the default run.

```text
python -m pip install -r requirements.txt
python run.py
```

The first run checks the SHA-256 digest of [inputs.zip](inputs.zip) and extracts missing files. Each stage writes a log in outputs/. The runner stops at the first error. A complete run on the reference machine takes a few minutes. On another machine, font substitution and small numerical differences around tied scores may occur. To recheck the completed run, use `python run.py --check`.

[Download the reference results](results.zip) for the maps, tables, selection masks and summary logs. Unzip these in a separate folder to compare with a new run. The main tables are 04_sites.csv, 05_finance_portfolio.csv, 05_extra_cases.csv, 06_footprints.csv and 07_connected.csv in outputs/tables.

| Stage | Calculation | Expected result |
|---|---|---|
| [01](01_explore_existing.py) | Existing wind and spatial autocorrelation | 785 operating onshore entries, global Moran's I 0.247 |
| [02b](02b_validate_yield.py) | Compare the seasonal modern-turbine model with twelve farms | Mean absolute error 5.2 percentage points |
| [03](03_ahp_suitability.py) | Column-normalised AHP and suitability | 35,598 eligible cells, 4,697 scoring at least 3.5 |
| [04](04_select_sites.py) | Greedy 10 km neighbourhood selection and alternatives | 11 English, 8 Scottish and 1 Welsh centre |
| [04b](04b_robustness.py) | 300 perturbed matrices and TOPSIS | 18.8 nearby matches on average at 20 km |
| [05](05_finance.py) | Portfolio valuation and 10,000 simulations | NPV £2.37bn, LCOE £65.12/MWh before curtailment |
| [06](06_audit.py) | Independent cash flow and footprint checks | 2,000 distinct cells. Median largest connected block 57 km² |
| [07](07_connected.py) | Edge-connected alternative | 20 connected sites. NPV £1.78bn |

## What the data support

The default run starts with a frozen, processed screen. It regenerates the REPD maps, farm comparison, indices, locations, finance, sensitivity tests and connected layout. The original national screening and wind preparation in [02](02_build_criteria.py) is included for inspection. Its reference tables and Figures 3, 4 and A1 are supplied with the results. The raw course wind file, original protected area polygons and individual exclusion rasters are excluded. Rebuilding the raw layers requires independently obtained inputs, including the course wind dataset and an authorised protected-area extract. Do not run 00 or 02 for normal reproduction.

* Coordinates use British National Grid (EPSG:27700). Each cell is 1 km square. The grid origin is 0 m east, 1,230,000 m north, with row numbers increasing southwards.
* The compact model archive holds the combined eligibility masks, scores, required environmental summaries, wind variants and existing farm samples. Continuous fields outside the relevant eligible cells or farm samples may be zero-filled for file size. Use the appropriate eligibility mask. The reduced archive cannot be used to relax the original exclusions.
* Table 04_sensitivity reports grid distance from the search centre to a rasterised line. Financial estimates use footprint centroid to vector line. Site IDs are local to each portfolio. Compare row and column when matching across portfolios.
* Selection is greedy. The regional limits are a diversification choice. A nearby match need not have the original footprint. The 300 draws use seed 42 and the financial draws use seed 7. The accelerated order statistic is checked against full threshold convolution for the first three draws.
* Base valuation assumes all potential net energy is paid at a fixed benchmark. Alternatives include a 20-year price with a five-year lower-price tail, payment on delivered energy only and a full illustrative cost case. These are scenarios, independent of any particular connection offer.

## Input provenance

* [DESNZ Renewable Energy Planning Database](https://www.gov.uk/government/publications/renewable-energy-planning-database-quarterly-extract), Q3 2026. Selected fields only. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
* [ONS Open Geography](https://geoportal.statistics.gov.uk/), UK countries and ITL1, 2025. Contains OS data © Crown copyright and database right 2025. [Natural Earth](https://www.naturalearthdata.com/), 1:10m roads and admin-1, public domain.
* Transmission geometries and voltage tags derived from the supplied extract, © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under ODbL 1.0. Aerodromes also use OpenStreetMap. [Turbine curves](https://openenergyplatform.org/database/tables/windturbinelibrary) from the Open Energy Platform turbine library via windpowerlib, ODbL 1.0.
* Seasonal 5 km course wind inputs and [Global Wind Atlas](https://doi.org/10.1175/BAMS-D-21-0075.1), DTU and World Bank, CC BY 4.0. Derived hub-height wind and capacity factors. [DUKES](https://www.gov.uk/government/statistics/renewable-sources-of-energy-chapter-6-digest-of-united-kingdom-energy-statistics-dukes) Table 6.3 and [NESO annual load factors](https://www.neso.energy/industry-information/charging/tnuos-charges) provide calibration and checks.
* Copernicus DEM GLO-90, [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) and [WorldPop](https://www.worldpop.org/) R2025A, 2025, UK. Derived slope, land cover and settlement indicators. GB peat sources are NatureScot, Natural England and DataMapWales. Green Belt uses [Planning Data](https://www.planning.data.gov.uk/dataset/green-belt).
* UNEP-WCMC and IUCN (2026), [Protected Planet](https://www.protectedplanet.net/), World Database on Protected Areas, UK polygon service consulted December 2026, Cambridge, UK. Only combined analytical results and suitability indicators are provided. Original data remain subject to the [provider's terms](https://www.protectedplanet.net/en/legal).
* [DESNZ Electricity Generation Costs 2025](https://www.gov.uk/government/publications/electricity-generation-costs-2025), [AR7a results](https://assets.publishing.service.gov.uk/media/698a0dc06da2dee8230a9c3a/contracts-for-difference-AR7a.pdf) and [NESO balancing outturn](https://www.neso.energy/news/balancing-act-part-2-outturn) inform financial scenarios.

The analysis is for non-commercial academic use. Source datasets retain their own terms. AI assistance was used in code review, implementation, verification and documentation.


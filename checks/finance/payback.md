# Payback at the fixed benchmark

Use Python 3.10 or later. The script uses only the standard library. From the folder containing this script, run

```sh
python check_payback.py /path/to/uk-onshore-wind-siting --out payback_results
```

The script reads `recommended/portfolio.csv` inside the repository's `reference.zip`. To use a local pipeline run, add `--source outputs/recommended/portfolio.csv`. The optional root defaults to the current working directory.

Appendix C assumes initial investment in year zero and 25 equal years of output at £72.24/MWh. Each site pays £19.95m annually and £15.95m for decommissioning at the end of year 25. All amounts are real and pre-tax. The script rebuilds each site's NPV at 7.6% and compares it with the archived GSP value.

- `payback_summary.csv` gives the portfolio and each site. Simple payback divides initial investment by net annual operating cash. Negative balances at year 20 can make the final five years account for more than 100% of an individual site's NPV.
- `payback_years.csv` gives the portfolio cash flows and number of sites with nonnegative cumulative balances at each year-end. Column names ending in `_m` denote millions of pounds.

Simple payback is 10.11 years. With year-end receipts the undiscounted balance first turns positive in year 11. Discounting moves that point to year 20, when the portfolio has recovered its investment by £10.97m but only seven sites have done so individually. Years 21–25 contribute £1,652.01m of the £1,662.98m portfolio NPV (99.34%), including decommissioning.

OpenAI Codex prepared and tested this calculation.

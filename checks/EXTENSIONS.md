# Additional checks for the UK onshore wind study

Run `python verify_d6.py` from the repository root to check Appendix D.6 with `sites.csv`. Its outputs are in `results/`. The checks below have their own subdirectories. They leave the baseline data unchanged and run independently of D.6.

Work from the repository root and keep `inputs.zip`, `reference.zip`, `exposure.csv`, `sites.csv`, `hourly.npz` and `settlement.csv` in place. Use Python with NumPy, SciPy, pandas and pyproj. Keep assertions enabled. No network access, licensed source layers or full GIS rebuild are needed to run these checks against the archived data.

```sh
python checks/patches/patches.py
python checks/rank_limits/check_rank_limits.py
python checks/rank_limits/strict.py
python checks/rank_limits/floors.py
python checks/spatial/land.py
python checks/replay/replay.py
python -B checks/finance/check_shortfalls.py . --out checks/finance/results
python -B checks/finance/check_payback.py . --out checks/finance/results
python -B checks/finance/check_b6.py . --out checks/finance/results
```

Each script rewrites results inside its own directory. Use the module notes for assumptions, output columns, replication options and source credits.

| Report | Question | Where to check |
|---|---|---|
| Figure 5 | How much high-scoring land forms usable sites? | [Land patches](patches/README.md), especially `bounds.csv` |
| A.7 and Table A4 | Which method first admits twenty profitable projects? | [Rank limits](rank_limits/README.md), especially `steps.csv` and `thresholds.csv` |
| Section 4.2 and A.7 | When does a suitability floor start to cost money or capacity? | [Rank limits](rank_limits/README.md) and `floors.csv` |
| Figure 6C, A.6 and B.6 | Which cells recur in every catalogue portfolio? Can local changes avoid them? | [Shared land](spatial/README.md) and `site_summary.csv` |
| Table 4 and E.4 | Does keeping more projects profitable reduce support if English yields fall short? | [Financial checks](finance/README.md), especially `comparison.csv` and `weakest_k.csv` |
| Section 4.6 | When does the portfolio recover its capital? | [Payback](finance/payback.md) and `payback_summary.csv` |
| D.3 and D.6 | What changes if N07 and N08 count as north of the B6 boundary? | [Financial checks](finance/README.md), `b6_limits.csv` and `b6_prices.csv` |
| E.6 | Do the same prices work in other wind and market years? | [Annual replay](replay/README.md) and `attribution.csv` |

The 3.5 screen applies to each cell in the fragmentation test. For the baseline study a footprint needs a mean of at least 3.0. Rank tests begin with 8,951 otherwise admissible variants. The shared-land result uses the 8,895 that pass the baseline AHP floor. Redesigns explicitly relax membership in that catalogue. All results concern modelled screening decisions.

See [source notes](../SOURCES.md) and the individual directories for attribution. Codex assisted with research design, implementation, testing and reporting.

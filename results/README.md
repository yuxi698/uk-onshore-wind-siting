# Appendix D.6 calculation checks

`verify_d6.py` in the project root reproduces the investment and pricing tests for the 20 selected sites. It runs offline with Python 3.10 or newer using the standard library.

## Reproduce

From the project root, run `python verify_d6.py` with assertions enabled. Use `python verify_d6.py --write` to regenerate the three tables in this folder. The final line confirms that all checks passed.

## Inputs and assumptions

The inputs come from the [site register](../sites.csv). It has 20 sites sharing 16 grid supply points. Figures are in 2024 real pounds with the 2023 line cost proxy described in Appendix C. Monetary totals are discounted £ million and contract prices are £/MWh.

The model discounts costs at 7.6% for 25 years. The first 20 years have a contract price. The final five years use the indexed revenue pattern in D.5, except in the 25-year fixed benchmark. The check reconstructs the indexed tail from the fixed and full-market cases. A uniform unpaid output loss reduces revenue in every year without reducing costs. Local price capture stays fixed. The break-even bound on reselection uses the earlier Table B3 result as an input. This script checks the implication of that result without rerunning the spatial solver.

## Tables and interpretation

- [`rules.csv`](rules.csv) compares uniform pricing and three two-price rules. The full search covers 32,767 distinct partitions of the 16 nodes. It maximises the smallest tolerable uniform loss. Sorting node price floors supplies an independent check. The discounted transfer counts increases only, offset by cuts elsewhere.
- [`projects.csv`](projects.csv) gives individual prices and net present values for each rule. Base losses are 0.5% everywhere. The Scottish stress raises losses in Scotland to 5%, holding England at 0.5%. The English yield stress subtracts 1.58278 percentage points from English capacity factors at 0.5% losses everywhere. The turbine yield diagnostic uses Table B4. All are illustrative scenarios.
- [`three_prices.csv`](three_prices.csv) gives the minimum-cost floors under the Scottish stress and a feasible three-price schedule. The two-band test checks all 15 cuts in sorted node floors and independently enumerates 32,767 groupings. Three bands require 105 pairs of cuts. The common uplift to the three levels spends the remaining revenue equally per delivered MWh. It gives one feasible allocation. The last two scenarios keep these groups and price gaps, with a common price adjustment.

In each scenario the adjustment restores a delivered mean of £72.24/MWh. This controls for total payments within that scenario and uses its realised generation. The frozen columns show the alternative of applying the original price levels without adjustment. Displayed prices are rounded in the PDF. The calculations use unrounded levels. Positive means NPV strictly above zero.

These tests reuse the selected sites and assumed yields. They do not verify physical connection rights, actual auction participation, future curtailment or subsidy expenditure. Codex assisted with the scenario design, implementation and checks, as acknowledged in Appendix F.7 of the report.

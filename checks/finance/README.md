# Financial checks for 20 onshore wind projects

Prepared with OpenAI Codex for BENV0093. These supplementary checks read the archived data without modifying the project.

## Reproduce the checks

From the repository root, run

```sh
python -B checks/finance/check_shortfalls.py . --out rerun/shortfalls
python -B checks/finance/check_payback.py . --out rerun/payback
python -B checks/finance/check_b6.py . --out rerun/b6
```

The results in `results/` are the reference outputs. The payback and B6 calculations use only the Python standard library. The shortfall calculation requires NumPy, pandas, SciPy and the existing `checks/rank_limits/check_rank_limits.py`. Keep the default floating-point precision. Run times depend on the computer.

## Where each result appears

| Report | File | Interpretation |
| --- | --- | --- |
| 4.5, Table 4 | comparison.csv | Compare the first two rows under the unrounded English stress. |
| 4.6 | payback_summary.csv and payback_years.csv | See [payback.md](payback.md) for real, pre-tax cash flows at the fixed benchmark. |
| 5 | stages.csv | Annual deficits by proposed survey phase, before any pooling. |
| E.4 | portfolios.csv and weakest_k.csv | Site-level cash shortfalls, catalogue IDs and all eleven upper bounds. |
| E.4 | local_counterexample.csv | Apply a loss at Eccles only to test the scope of the claim. |
| D.3 and D.6 | b6_limits.csv and b6_prices.csv | Compare Scottish sites with all sites connected north of B6. |

## What changes the decision?

Holding 10 GW fixed, the proposed portfolio minimises the combined annual shortfall of individual projects for any common absolute reduction in English capacity factors, within the archived B.6 screen. A different allocation can increase the number of profitable projects at the E.4 stress, but the remaining deficits are larger.

| Portfolio at the E.4 stress | Positive NPVs | Total NPV (£m) | Individual shortfalls (£m/year) |
| --- | ---: | ---: | ---: |
| Proposed, using footprint yields | 11 | 1,054.25 | 19.61 |
| Maximise positive NPVs, then total NPV, using footprint yields | 12 | 1,011.29 | 22.43 |

The second plan replaces N07–N09. At Eccles, two sites clear zero. The loss at Blyth increases from £17.13m to £48.32m in present value. This explains why annual support increases by £2.82m even though one more site is profitable. Both portfolios have positive total NPV. Full sharing of surpluses would therefore leave no aggregate deficit in this scenario.

The comparison assumes a fixed £72.24/MWh for 25 years, real discounting at 7.6%, and a 500 MW rating for every project. For each negative NPV, divide its absolute value by the 25-year annuity factor to obtain a hypothetical level annual payment. Profitable projects retain their surpluses. These figures are distinct from the full market exposure case in D.5.

## Why the minimum holds

1. The 8,895 baseline-positive variants have mean AHP of at least 3.0. With at most six projects per zone, two per named station and centre separation above 20 km, the zone bounds sum to 20. Every full portfolio must attain all bounds, including exactly 11 English sites. Two of these use Eccles, leaving no Scottish project at that station.
2. At each equivalent centre, zone and station, retain the variant with the largest baseline NPV. A common additive loss preserves that ordering. Enumerate all 68,983 compatible Eccles–Eccles–Blyth triples and 11 compatible Yorkshire quartets. Set the four remaining English choices to their station maxima at Bicker Fen, Fourstones, Harker and Walpole. Ignoring conflicts across groups relaxes the problem. The 758,813 combinations bound the alternatives from above and need not all be feasible. Both reported plans are checked against the full placement constraints and distinct cells.
3. Sort the 11 English baseline NPVs from smallest to largest. Let S(k) be the sum of the k smallest, with S(0) = 0. The proposed plan attains the upper bound for every k from 1 to 11. See results/weakest_k.csv.
4. For any common NPV loss t per English project, the total discounted shortfall equals max over k of [k × t − S(k)]. The maximising k includes exactly the projects with negative post-stress NPV, up to ties at zero. Maximising all S(k) therefore minimises the total shortfall for every t. Each lost capacity-factor percentage point reduces each English NPV by £34.963m. Scottish NPVs are unaffected and positive throughout.
5. At the unrounded E.4 stress, the relaxed set admits at most three profitable English projects. The alternative attains three alongside nine Scottish sites. It maximises English NPV at that count, and minimises shortfalls among those plans. The original Scottish component is optimal given the reported B.6 baseline optimum. Every admissible Scottish component in a full portfolio could accompany the original English sites, as the script verifies from distances and station assignments.

## Which side of the B6 boundary?

N07 and N08 stand in Northumberland but connect at Eccles, on the Scottish side of B6. The report groups its curtailment stress by country and then adds these two sites. With 0.5% lost elsewhere, the fixed-price portfolio breaks even at 13.73% unpaid loss across the nine Scottish sites, or 11.49% across all eleven sites connected north of B6. At 5% loss across the wider group, the three contract prices in D.6 leave N08 £12.33m short. Three refitted prices still cover all twenty sites, at a delivered mean of £71.870/MWh. Two would need £73.058/MWh, above the £72.24/MWh benchmark.

## Where the result stops

- The English stress comes from 21 held-out farms. The comparison uses their mean prediction error of 1.5827774 percentage points. This tests a scenario and does not establish a bias of that size at all new sites.
- With the original plan at 1.58 points, 12 sites clear zero. At full precision N08 loses about £19,263 in present value. Sampling the existing plan at final turbine locations also gives 12 profitable sites at full precision. These counts depend on precision and spatial sampling. The alternative has only been tested at the B.6 screening stage. It needs fresh layout, habitat and access checks.
- The proof fixes eligibility, routes, costs and prices. It does not cover proportional losses, new candidate generation or different shocks at different sites. For example, applying the loss only to English Eccles sites makes N08 lose money while all 20 in the alternative stay positive.
- If 10 GW is relaxed, at most 13 projects can all remain profitable at the E.4 shock. Nine Scottish, two English Eccles and two Yorkshire projects attain that upper bound. This is a separate 6.5 GW scenario.
- The first 17 sites are survey priorities. Awards remain conditional. At the unrounded E.4 stress, N08, N09, N11, N14, N19 and N20 in that tranche are below zero. Check local yield before committing. N08 is borderline.

## Inputs and outputs

The shortfall calculation reads inputs.zip, reference.zip, exposure.csv and sites.csv at the repository root. It calls the existing rank-limits data, bounds and verify functions. Columns ending in `_m` are in millions of pounds. Capacity-factor shocks use percentage points. Rounding tests hold both portfolios fixed. The final turbine-location calculation is available only for the original selection.

## Reproduction environment

Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0. The input SHA-256 checksums are recorded in inputs.sha256.

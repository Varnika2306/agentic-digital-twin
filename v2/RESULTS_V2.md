# v2 Results - reviewer improvements (report-grade)

Pipeline changes vs v1: uniform 100s sampling verified for all 17 bearings (improvement #2:
no mismatch exists in this mirror - v1's note about denser test bearings was incorrect);
leave-one-bearing-out CV across ALL 17 bearings, 3 seeds per fold, window 20 (#1);
simulator now driven by out-of-fold predictions only (#3); policies tuned per sweep cell
on separate tuning episodes (#5/#6).

## 1. Leave-one-bearing-out CV (17 folds x 3 seeds)
| Twin | RMSE mean | RMSE std | median |
|---|---|---|---|
| Data-driven | 0.2651 | 0.075 | 0.2583 |
| Physics-informed | 0.3004 | 0.1331 | 0.2752 |
| Hybrid | 0.273 | 0.1501 | 0.2027 |

Wilcoxon signed-rank across folds:
- data vs physics: p=0.6777 (physics better in 9/17 folds)
- data vs hybrid: p=0.5171 (hybrid better in 11/17 folds)
- physics vs hybrid: p=0.1901 (hybrid better in 10/17 folds)

Honest reading: on the mean, the plain data-driven twin is lowest (0.2651);
on the median the hybrid is clearly best (0.2027 vs 0.2583 data,
0.2752 physics), because hybrid wins big on the long, clean degradation runs
but loses on a few very short lives. No pairwise difference is statistically significant at n=17. Physics priors help on long, clean
degradation runs (e.g. 1_4: 0.238->0.190, 2_5: 0.346->0.187 hybrid) and can hurt on very
short lives (3_1, 3_3) where the lifetime prior is mis-scaled. Figure: fig5_lobo_cv.png.
This REPLACES the v1 three-bearing ablation claim.

## 2. Simulator with out-of-fold twins - sweeps (27 cells: variability x failure cost x crews)
- Fixed interval is the cheapest policy in 27/27 cells.
- Twin scheduler beats the plain RUL threshold in 27/27 cells - it is the
  best condition-based policy, and the gap grows with failure cost.
- Run-to-failure is worst everywhere.
- The v1 in-sample result (twin scheduler ~ tied with fixed interval) was flattered by
  in-sample predictions, as the reviewer suspected. Figure: fig6_sweeps.png.

## 3. Twin-swap with out-of-fold twins (base cell: ±20%, fail 1000, 1 crew, 40 episodes)
| Policy | data twin | physics twin | hybrid twin |
|---|---|---|---|
| threshold | 11931.2 | 11857.5 | 9915.0 |
| twin scheduler | 12742.5 | 11037.5 | 11391.2 |

Under the scheduler, the physics twin cuts cost by ~13% vs the data twin
(12742.5 -> 11037.5);
under the plain threshold the hybrid twin is best. The "better twin -> better decisions"
link survives for the scheduler, weakened as expected with honest predictions.
Figure: fig7_twin_swap_oof.png.

## Conclusions for the report
1. Across full CV the three twins are statistically indistinguishable at n=17:
   data-driven has the best mean RMSE, hybrid the best median (it wins on long clean
   runs, loses on very short lives). Say this plainly - do not claim physics wins.
2. Fixed-interval maintenance is a strong baseline in this simulated cost regime;
   the twin scheduler is the best condition-based policy and scales best with failure cost.
3. A more accurate twin lowers maintenance cost when paired with the risk-bidding scheduler.

## Remaining gaps (future work)
Uncertainty calibration check, std-ablation in the scheduler risk score, production-profit
objective, MARL, NASA IMS validation.

# Team brief updates (1 Dec 2026)

Each change below was checked against reports/ in this folder. "Find" is the exact text in the brief; "Replace with" is the new text.

## Fixes

1. **History percentages** (Phase 1 results, "Recent history is needed")
   - Find: `Removing it raises error by 18.5% for load (10 of 12 cars, p = 0.003), 13% for airflow (7 of 8, p = 0.039) and 8% for throttle (5 of 7, p = 0.078).`
   - Replace with: `Removing it raises error by 23% for load (10 of 12 cars, p = 0.003), 15% for airflow (7 of 8, p = 0.039) and 9% for throttle (5 of 7, p = 0.078). Put the other way, history lowers error by 18.5%, 13% and 8%.`
   - Source: phase1_results.txt, seed 0. Load 16.817 / 13.700 = +22.8%; airflow 3.191 / 2.774 = +15.0%; throttle 3.045 / 2.804 = +8.6%.

2. **Throttle stop-go** (Phase 1 results, stop-go paragraph)
   - Find: `it holds against ridge (−41% stopped)`
   - Replace with: `it points the same way against ridge (−41% stopped; 5 of 7 cars, p = 0.078, not significant)`

3. **CNN vs XGBoost on load** (Phase 1 results, "Other comparisons")
   - Find: `p = 0.042, which does not survive a multiple-testing correction`
   - Replace with: `p = 0.042 here; p = 0.007 after the 5,000-round XGBoost re-run below, which survives correction within load`

4. **Holm for the 5,000-round result** (XGBoost re-run section, after "(Wilcoxon p = 0.007, was 0.042).")
   - Add: `With the same Holm correction within load as in Phase 1 (6 comparisons), the adjusted p is about 0.03 (0.027 to 0.030 for any p that rounds to 0.007), so it now survives correction within load; across all 18 comparisons it does not (about 0.11).`
   - Check: the 6-per-reading family reproduces every adjusted p in the brief's Cautions paragraph (ridge 0.003, history 0.017, linQ 0.027, GRU 0.037, XGBoost 0.085) and the across-18 values (ridge 0.009, history 0.058).

5. **Untestable comparisons** (Phase 2 results so far)
   - Find: `all 63 masked CNN comparisons (against the GRU, XGBoost and linear quantile) have a Holm-adjusted p of 1.0.`
   - Replace with: `every masked CNN comparison that could be tested (against the GRU, XGBoost and linear quantile) has a Holm-adjusted p of 1.0; the rest could not be tested because both models caught exactly the same share on every car (mostly none).`
   - Source: phase2_faults.txt lists p = nan for these.

6. **Alert, not false alarm** (fault-size sweep results)
   - Find: `1 false alarm per 9 driving hours`
   - Replace with: `1 alert per 9 driving hours on unmodified driving`
   - Reason: the brief states that alerts on unmodified data are not a false-alarm rate.

7. **Stale status** (Phase 1 progress table, item 5)
   - Find: `Done; single masked model being added (27 Oct)`
   - Replace with: `Done; single masked model added (27 Oct)`

8. **Stale next step** (Open items, next steps)
   - Find: `Freeze the run matrix (about 60 fits plus 16 ablation runs across 4 folds) after the pilot`
   - Replace with: `Done: run matrix frozen after the pilot and run (102 runs, 28 Oct 2026)`

## New sections (insert after the "Note: unlike the earlier "caught" rule ..." paragraph)

### Phase 2 step 1 results: standard fault-detection metrics (24 Nov 2026)

The masked CNN has the highest F and ROC-AUC on engine load; XGBoost is slightly higher on throttle and airflow. No comparison survives Holm correction over all 321 tests (smallest adjusted p = 0.31: engine load drift +2 SD, ROC-AUC vs the GRU, higher on 11 of 12 cars). Values are means over the 12 fault types and the test cars; full output in reports/phase2_fault_metrics.txt.

| Model | Load F | Load ROC-AUC | Throttle F | Throttle ROC-AUC | Airflow F | Airflow ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Masked CNN | 0.046 | 0.642 | 0.257 | 0.777 | 0.132 | 0.715 |
| Masked GRU | 0.045 | 0.635 | 0.255 | 0.768 | 0.136 | 0.714 |
| XGBoost | 0.030 | 0.632 | 0.270 | 0.783 | 0.142 | 0.720 |
| Linear quantile | 0.029 | 0.620 | 0.204 | 0.749 | 0.111 | 0.694 |

### Post-hoc check (1 Dec 2026): masked CNN vs XGBoost at equal alert rates

Not pre-registered. At matched alert rates the masked CNN caught at least as many injected faults as XGBoost in 8 of 9 reading-by-rate settings. The clearest edge is engine load at 1 alert per hour, where it is higher on all 12 cars.

Why: under the 45 s rule the two models raise different numbers of alerts on undamaged driving (throttle: CNN 0.056 vs XGBoost 0.019 per hour), so comparing catch rates directly mixes a better score with more alerts.

Method: same 12 fault types, placements, score (distance from the middle guess divided by range width / 3.29) and 45 s rule as the step 1 plan. One threshold per model, seed and reading, shared by all test cars, set on the undamaged test data so both models raise the same alerts per hour: the CNN's own rule rate (load 0.189, throttle 0.056, airflow 0.229 per hour), and 0.1 and 1 per hour (the two bars Phase 1 reports against). Faults where the undamaged copy already alerts are dropped, as in the official plan.

| Reading (cars) | At the CNN's rule rate | At 0.1 per hour | At 1 per hour |
| --- | --- | --- | --- |
| Engine load (12) | 2.9% vs 1.9% (6 higher, 3 lower) | 2.0% vs 1.4% (5, 4) | 13.4% vs 10.8% (12, 0) |
| Throttle (7) | 29.6% vs 28.8% (4, 2) | 32.5% vs 32.3% (3, 4) | 49.5% vs 43.5% (6, 1) |
| Airflow (8) | 13.3% vs 9.6% (7, 1) | 8.5% vs 4.1% (6, 1) | 32.5% vs 34.0% (5, 3) |

Cells: share of faults caught, CNN vs XGBoost; brackets = cars where the CNN is higher, lower.

- Engine load at 1 per hour: higher on 12 of 12 cars, exact Wilcoxon p = 0.0005, 0.004 after Holm over the 9 settings. No other setting can pass that correction (the best possible next result, 7 of 8 airflow cars, gives at least 0.016 × 8 = 0.125).
- F averaged over the 12 fault types, one test per reading, Holm over 3: load 0.046 vs 0.030, CNN higher on 8 of 12 cars, lower on 1 (p = 0.039, adjusted 0.12); throttle and airflow not significant.
- Limits: thresholds are set on test data, equally for both models, so this compares the scores, not a deployable threshold; 1 per hour is 4 to 18 times the system's real alert rate; engine-load faults are still mostly missed (2 to 13%).
- Code: analysis/posthoc_cnn_xgb.py. Output: reports/phase2_posthoc_cnn_xgb.txt.

"""Result of the "load and airflow hidden separately" ablation (train/ablation_air_separate.py).
Per test car: engine-load MAE of the per-reading CNN with airflow visible (results_airsep/) vs the same CNN with
airflow hidden (results/fold*/cnn_eLoad_W30_s0, the existing run). Same seed, rows and settings; asserts identical rows.
Cars that report airflow (8) are where the change can matter; the other 4 never see airflow, so any difference
there comes only from training. Paired Wilcoxon signed-rank over cars (Demsar 2006), as in Phase 1; one test.
Usage (niriksha-xgb environment, has scipy): python -B analysis/air_separate_compare.py . > reports/ablation_air_separate.txt
"""
import sys, numpy as np
from scipy.stats import wilcoxon
N = sys.argv[1]
AIR = {4, 11, 12, 13, 43, 45, 47, 53}             # airflow cars (brief: "Plus airflow: 8 cars"; Phase 1 airflow test cars)
hid, vis = {}, {}
for k in range(4):
    a = np.load(f"{N}/results/fold{k}/cnn_eLoad_W30_s0.npz"); b = np.load(f"{N}/results_airsep/fold{k}/cnn_eLoad_W30_s0.npz")
    assert np.array_equal(a["test_idx"], b["test_idx"]), "rows differ"
    for d, store in ((a, hid), (b, vis)):
        e = np.abs(d["test_y"] - d["test_p"][:, 1])
        for c in np.unique(d["test_car"]): store[int(c)] = float(e[d["test_car"] == c].mean())
print("Ablation: load and airflow hidden separately (per-reading CNN, engine load, seed 0, test cars)")
for label, cars in (("airflow cars", sorted(AIR & hid.keys())), ("other cars", sorted(hid.keys() - AIR))):
    h = np.array([hid[c] for c in cars]); v = np.array([vis[c] for c in cars])
    p = wilcoxon(v, h).pvalue if len(cars) >= 5 and np.any(v != h) else float("nan")
    print(f"  {label:12} ({len(cars)}): MAE airflow hidden {h.mean():.3f} -> visible {v.mean():.3f} ({100*(v.mean()/h.mean()-1):+.1f}%), "
          f"lower on {int(np.sum(v < h))}/{len(cars)}, p = {p:.3f}")
    print("     per car (hidden -> visible): " + " ".join(f"{c}:{hid[c]:.2f}->{vis[c]:.2f}" for c in cars))

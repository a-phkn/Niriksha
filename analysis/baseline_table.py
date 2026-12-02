"""Baseline comparison table (planned in the team brief): one row per model, per reading, test cars, mean over cars.
  raw MAE         : as Phase 1 (mean over cars of each car's error; seeds averaged within a car)
  scaled MAE      : MAE divided by the reading's SD on the fold's training cars (warm-up excluded), the same SD the
                    fault sizes use; the brief's "scaled by each reading's spread on training cars" (Hewamalage et al. 2022)
  coverage, width : of the pooled (pre-registered) calibrated 90% range, as Phase 1
  interval score  : Gneiting & Raftery 2007, alpha = 0.1: width + 20*(below by) + 20*(above by), as Phase 1
  alerts per hour : taken from reports/alert_rate_models.txt (median test car)
Checks: CNN load raw MAE 13.725, coverage 0.878, interval score 81.97, width 57.84 (Phase 1). Ridge has no range.
Reads results only. Run with any Python that has NumPy:  /opt/anaconda3/bin/python -B analysis/baseline_table.py .
"""
import re, sys, numpy as np
N = sys.argv[1]; sys.path.insert(0, N + "/train"); import train as T
X, seg, car, warm, tune = T.load()
MODELS = {"Masked CNN": ("results", "mcnn", [0, 1, 2]), "Masked GRU": ("results", "mgru", [0, 1, 2]),
          "XGBoost (5,000 rounds)": ("results_xgb5000", "xgb", [0]), "Linear quantile": ("results", "linq", [0, 1, 2]),
          "Ridge": ("results", "ridge", [0, 1, 2])}
TG = {"eLoad": "Engine load", "tPos": "Throttle", "maf": "Airflow"}
def cq(s): n = len(s); return np.quantile(s, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")
ar = open(f"{N}/reports/alert_rate_models.txt").read()
alerts = {m: re.search(rf"{m}\s+\(\d seeds?\): median ([\d.]+)/h", ar).group(1) for m in ("masked CNN", "masked GRU", "XGBoost", "linear quantile")}
AKEY = {"Masked CNN": "masked CNN", "Masked GRU": "masked GRU", "XGBoost (5,000 rounds)": "XGBoost", "Linear quantile": "linear quantile"}
print("Baseline comparison table, test cars, mean over cars (seeds averaged within each car)")
for tg, label in TG.items():
    print(f"\n{label}")
    print(f"  {'model':24} {'raw MAE':>8} {'scaled':>7} {'coverage':>9} {'width':>7} {'int. score':>10} {'alerts/h, all 3 readings (median car)':>40}")
    for m, (root, name, seeds) in MODELS.items():
        per = {}
        for k in range(4):
            trc, _, _ = T.fold_cars(k); sd = float(np.nanstd(X[np.isin(car, trc) & ~warm, T.SIG.index(tg)]))
            for s in seeds:
                d = np.load(f"{N}/{root}/fold{k}/{name}_{tg}_W30_s{s}.npz"); y, P, c = d["test_y"], d["test_p"], d["test_car"]
                rng = P.shape[1] == 3; mid = P[:, 1] if rng else P[:, 0]
                if rng:
                    q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2])); lo, hi = P[:, 0] - q, P[:, 2] + q
                for cc in np.unique(c):
                    r = c == cc; e = np.abs(y[r] - mid[r]).mean(); v = [e, e / sd]
                    if rng:
                        w = hi[r] - lo[r]; v += [np.mean((y[r] >= lo[r]) & (y[r] <= hi[r])), w.mean(),
                                                  np.mean(w + 20 * np.maximum(lo[r] - y[r], 0) + 20 * np.maximum(y[r] - hi[r], 0))]
                    per.setdefault(int(cc), []).append(v)
        v = np.mean([np.mean(x, 0) for x in per.values()], 0)
        cells = f"{v[0]:8.3f} {v[1]:7.3f}" + (f" {v[2]:9.3f} {v[3]:7.2f} {v[4]:10.2f}" if len(v) > 2 else f" {'-':>9} {'-':>7} {'-':>10}")
        print(f"  {m:24} {cells} {alerts.get(AKEY.get(m), '-'):>40}")

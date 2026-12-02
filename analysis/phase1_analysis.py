"""Niriksha Phase 1 analysis: test cars only (each car is a test car in exactly one fold)."""
import numpy as np, json, os, sys
from scipy.stats import wilcoxon
R = sys.argv[1]; SEEDS = [0, 1, 2]
TG = {"eLoad": "Load (% pts)", "tPos": "Throttle (% pts)", "maf": "Airflow (g/s)"}
BINS = [(-1, 0.5, "stopped"), (0.5, 10, "crawl"), (10, 40, "moderate"), (40, 999, "higher")]
MODELS = {"mCNN": ("mcnn", 30, SEEDS), "mGRU": ("mgru", 30, SEEDS), "XGBoost": ("xgb", 30, [0]),
          "linQ": ("linq", 30, SEEDS), "ridge": ("ridge", 30, [0]),
          "mCNN s0": ("mcnn", 30, [0]), "mCNN noHist s0": ("mcnn", 1, [0]), "sepCNN s0": ("cnn", 30, [0])}
def f(fold, name, tg, w, s): return np.load(f"{R}/fold{fold}/{name}_{tg}_W{w}_s{s}.npz")
def isc(y, lo, hi, a=0.1): return (hi - lo) + (2 / a) * np.maximum(lo - y, 0) + (2 / a) * np.maximum(y - hi, 0)
res = {}   # res[tg][model][car] = dict
for tg in TG:
    res[tg] = {m: {} for m in MODELS}
    for fold in range(4):
        ref = f(fold, "mcnn", tg, 30, 0)
        rows_ok = True
        for m, (name, w, seeds) in MODELS.items():
            per_seed = []
            for s in seeds:
                d = f(fold, name, tg, w, s)
                if not (np.array_equal(d["test_idx"], ref["test_idx"]) and np.array_equal(d["cal_idx"], ref["cal_idx"])): rows_ok = False
                P, y, c, sp = d["test_p"], d["test_y"], d["test_car"], d["test_speed"]
                med = P[:, 1] if P.shape[1] == 3 else P[:, 0]; e = np.abs(y - med)
                out = {"mae": {}, "reg": {}, "cov_raw": {}, "cov_cqr": {}, "is_raw": {}, "is_cqr": {}, "w_cqr": {}}
                if P.shape[1] == 3:   # CQR (Romano et al. 2019) fitted on the fold's calibration cars
                    Pc, yc = d["cal_p"], d["cal_y"]; sc = np.maximum(Pc[:, 0] - yc, yc - Pc[:, 2]); n = len(sc)
                    q = np.quantile(sc, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")
                    lo, hi = P[:, 0] - q, P[:, 2] + q
                for k in np.unique(c):
                    r = c == k; out["mae"][k] = e[r].mean()
                    out["reg"][k] = {nm: (e[r & (sp > a) & (sp <= b)].mean() if (r & (sp > a) & (sp <= b)).sum() > 100 else np.nan) for a, b, nm in BINS}
                    if P.shape[1] == 3:
                        out["cov_raw"][k] = np.mean((y[r] >= P[r, 0]) & (y[r] <= P[r, 2])); out["cov_cqr"][k] = np.mean((y[r] >= lo[r]) & (y[r] <= hi[r]))
                        out["is_raw"][k] = isc(y[r], P[r, 0], P[r, 2]).mean(); out["is_cqr"][k] = isc(y[r], lo[r], hi[r]).mean(); out["w_cqr"][k] = (hi[r] - lo[r]).mean()
                per_seed.append(out)
            for k in per_seed[0]["mae"]:
                agg = lambda key: np.mean([ps[key][k] for ps in per_seed]) if per_seed[0][key] else np.nan
                res[tg][m][int(k)] = {"fold": fold, "mae": agg("mae"), "mae_seeds": [ps["mae"][k] for ps in per_seed],
                    "reg": {nm: np.nanmean([ps["reg"][k][nm] for ps in per_seed]) for _, _, nm in BINS},
                    **{key: agg(key) for key in ("cov_raw", "cov_cqr", "is_raw", "is_cqr", "w_cqr")}}
        print(f"[check] {tg} fold {fold}: every model scored on identical calibration and test rows: {rows_ok}")
pass

def cmp(tg, a, b, key="mae"):
    cars = sorted(res[tg][a]); x = np.array([res[tg][a][k][key] for k in cars]); y = np.array([res[tg][b][k][key] for k in cars])
    better = int(np.sum(x < y - 0.005)); worse = int(np.sum(x > y + 0.005)); p = wilcoxon(x, y).pvalue if len(cars) >= 5 and np.any(x != y) else np.nan
    return f"{a} vs {b}: mean {x.mean():.3f} vs {y.mean():.3f} ({100*(x.mean()/y.mean()-1):+.1f}%), better on {better}/{len(cars)} cars, worse on {worse}, Wilcoxon p = {p:.3f}"
for tg, lab in TG.items():
    cars = sorted(res[tg]["mCNN"]); print(f"\n===== {lab}: {len(cars)} test cars {cars}")
    for m in MODELS: print(f"  {m:15} mean per car {np.mean([res[tg][m][k]['mae'] for k in cars]):7.3f}   " + " ".join(f"{k}:{res[tg][m][k]['mae']:.2f}" for k in cars))
    sd = [np.std(res[tg]["mCNN"][k]["mae_seeds"]) for k in cars]; print(f"  seed spread of mCNN per car (SD over 3 seeds): median {np.median(sd):.3f}, max {np.max(sd):.3f}")
    print("  -- comparisons (paired by car, two-sided Wilcoxon signed-rank; exploratory)")
    for a, b in [("mCNN", "ridge"), ("mCNN", "linQ"), ("mCNN", "XGBoost"), ("mCNN", "mGRU"), ("mCNN s0", "mCNN noHist s0"), ("mCNN s0", "sepCNN s0"), ("mCNN", "sepCNN s0")]:
        print("    " + cmp(tg, a, b))
    print("  -- H1 by speed regime, mean per car (mCNN vs ridge | vs linQ)")
    for _, _, nm in BINS:
        a = np.array([res[tg]["mCNN"][k]["reg"][nm] for k in cars]); 
        for ref in ("ridge", "linQ"):
            b = np.array([res[tg][ref][k]["reg"][nm] for k in cars]); ok = ~np.isnan(a) & ~np.isnan(b)
            p = wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 else np.nan
            print(f"    {nm:9} vs {ref:5}: {a[ok].mean():6.2f} vs {b[ok].mean():6.2f} ({100*(a[ok].mean()/b[ok].mean()-1):+5.1f}%), better on {int(np.sum(a[ok]<b[ok]))}/{ok.sum()} cars, p = {p:.3f}")
    print("  -- H2 coverage of the 90% range per test car: raw -> after CQR (mean over seeds)")
    for m in ("mCNN", "mGRU", "XGBoost", "linQ"):
        cr = np.array([res[tg][m][k]["cov_raw"] for k in cars]); cc = np.array([res[tg][m][k]["cov_cqr"] for k in cars])
        closer = int(np.sum(np.abs(cc - .9) < np.abs(cr - .9) - 1e-9)); p = wilcoxon(np.abs(cr - .9), np.abs(cc - .9)).pvalue
        print(f"    {m:8} mean {cr.mean():.3f} -> {cc.mean():.3f}; closer to 90% on {closer}/{len(cars)} cars (p = {p:.3f}); cars within 85-95% after: {int(np.sum((cc>=.85)&(cc<=.95)))}; min after {cc.min():.2f} (car {cars[int(np.argmin(cc))]}); interval score {np.mean([res[tg][m][k]['is_raw'] for k in cars]):.2f} -> {np.mean([res[tg][m][k]['is_cqr'] for k in cars]):.2f}; width after {np.mean([res[tg][m][k]['w_cqr'] for k in cars]):.2f}")
        print("             per car after CQR: " + " ".join(f"{k}:{res[tg][m][k]['cov_cqr']:.2f}" for k in cars))

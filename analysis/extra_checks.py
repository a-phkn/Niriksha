"""Niriksha extra checks (28 Oct 2026): fewer readings, stop-go error relative to spread, car 53 throttle scale.
Usage (project folder): python -B analysis/extra_checks.py"""
import numpy as np, json, sys
from scipy.stats import wilcoxon
R = "results"; sys.path.insert(0, "train"); import train as T
print("--- fewer readings: masked CNN, same rows, mean over 3 seeds, per test car (full -> reduced)")
for tg, red, lab in [("eLoad", "noThr", "load without throttle"), ("maf", "noThr", "airflow without throttle"), ("tPos", "noMaf", "throttle without airflow")]:
    full, redu, cars = [], [], []
    for k in range(4):
        for s in (0, 1, 2):
            A = np.load(f"{R}/fold{k}/mcnn_{tg}_W30_s{s}.npz"); B = np.load(f"{R}/fold{k}/mcnn-{red}_{tg}_W30_s{s}.npz")
            ia = np.isin(A["test_idx"], B["test_idx"]); assert np.array_equal(A["test_idx"][ia], B["test_idx"])
            y = A["test_y"][ia]; c = A["test_car"][ia]; ea = np.abs(y - A["test_p"][ia][:, 1]); eb = np.abs(y - B["test_p"][:, 1])
            for cc in np.unique(c):
                if int(cc) not in cars: cars.append(int(cc)); full.append([]); redu.append([])
                i = cars.index(int(cc)); full[i].append(ea[c == cc].mean()); redu[i].append(eb[c == cc].mean())
    a = np.array([np.mean(x) for x in full]); b = np.array([np.mean(x) for x in redu]); p = wilcoxon(a, b).pvalue if len(a) >= 5 else float("nan")
    print(f"  {lab:26} {a.mean():.2f} -> {b.mean():.2f} ({100*(b.mean()/a.mean()-1):+.0f}%), worse on {int(np.sum(b>a))}/{len(a)} cars, p={p:.3f} | " + " ".join(f"{t}:{x:.2f}->{y:.2f}" for t, x, y in zip(cars, a, b)))
print("--- error relative to spread by speed regime (MAE / SD of the reading in that regime, per test car, seed 0)")
bins = [(-1, 0.5, "stopped"), (0.5, 10, "crawl"), (10, 40, "moderate"), (40, 999, "higher")]
for tg in ["eLoad", "tPos", "maf"]:
    acc = {m: {b[2]: [] for b in bins} for m in ("mcnn", "ridge", "linq")}; sdv = {b[2]: [] for b in bins}
    for k in range(4):
        for m in acc:
            d = np.load(f"{R}/fold{k}/{m}_{tg}_W30_s0.npz"); y = d["test_y"]; P = d["test_p"]; c = d["test_car"]; sp = d["test_speed"]
            e = np.abs(y - (P[:, 1] if P.shape[1] == 3 else P[:, 0]))
            for cc in np.unique(c):
                for a_, b_, nm in bins:
                    r = (c == cc) & (sp > a_) & (sp <= b_)
                    if r.sum() > 100:
                        s = y[r].std(); acc[m][nm].append(e[r].mean() / s)
                        if m == "mcnn": sdv[nm].append(s)
    print(f"  {tg:5} " + " | ".join(f"{nm}: spread {np.mean(sdv[nm]):.2f}, CNN {np.mean(acc['mcnn'][nm]):.2f} ridge {np.mean(acc['ridge'][nm]):.2f} linQ {np.mean(acc['linq'][nm]):.2f}" for _, _, nm in bins))
print("--- car 53 throttle scale vs other throttle cars")
X, seg, car, warm, tune = T.load()
for c in [1, 4, 12, 35, 37, 43, 53]:
    r = (car == c) & ~np.isnan(X[:, 2]); t = X[r, 2]; mv = X[r, 3] > 10
    print(f"  car {c:2}: throttle p5/p50/p95 {np.percentile(t,5):5.1f}/{np.percentile(t,50):5.1f}/{np.percentile(t,95):5.1f}; exactly 0: {np.mean(t==0):.2f} (while moving {np.mean(t[mv]==0):.2f})")

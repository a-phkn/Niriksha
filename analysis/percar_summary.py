import numpy as np, sys, glob
from scipy.stats import wilcoxon
model = sys.argv[1]; R = {}
for f in sorted(glob.glob(f"percar_{model}_f*.npy")):
    for tg, cars in np.load(f, allow_pickle=True).item().items(): R.setdefault(tg, {}).update(cars)
for tg, lab in (("eLoad", "Load"), ("tPos", "Throttle"), ("maf", "Airflow")):
    cars = sorted(R[tg]); g = lambda m, i: np.array([np.mean([t[i] for t in R[tg][k][m]]) for k in cars])
    cp, cc = g("pool", 0), g("car", 0); ip, ic = g("pool", 1), g("car", 1); wp, wc = g("pool", 2), g("car", 2)
    dp, dc = np.abs(cp - .9), np.abs(cc - .9)
    print(f"== {lab} ({len(cars)} cars), {model}")
    print(f"  coverage  pooled: mean {cp.mean():.3f}, within 85-95% {int(np.sum((cp>=.85)&(cp<=.95)))}, min {cp.min():.2f}, max {cp.max():.2f}, mean distance from 90% {dp.mean():.3f}")
    print(f"  coverage  per-car: mean {cc.mean():.3f}, within 85-95% {int(np.sum((cc>=.85)&(cc<=.95)))}, min {cc.min():.2f}, max {cc.max():.2f}, mean distance from 90% {dc.mean():.3f}")
    print(f"  distance from 90% smaller with per-car on {int(np.sum(dc<dp))}/{len(cars)} cars, Wilcoxon p = {wilcoxon(dp, dc).pvalue:.3f}")
    print(f"  interval score pooled {ip.mean():.2f} -> per-car {ic.mean():.2f}; better on {int(np.sum(ic<ip))}/{len(cars)}, p = {wilcoxon(ip, ic).pvalue:.3f}; width {wp.mean():.2f} -> {wc.mean():.2f}")
    print("  per car (pooled -> per-car coverage): " + " ".join(f"{k}:{a:.2f}->{b:.2f}" for k, a, b in zip(cars, cp, cc)))

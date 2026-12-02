"""Baseline table, column "Alert events per hour" (planned in the team brief), for every model with a range.
Test cars, pooled (pre-registered) CQR ranges, the Phase 1 rule unchanged: 45 s on-delay = off-delay.
Episode counting, CQR correction and the per-driving-hour denominator are taken unchanged from analysis/alert_rule.py.
Models as in the Phase 2 fault plan: masked CNN, masked GRU, linear quantile (3 seeds each, averaged per car) and
XGBoost (5,000 rounds, 1 seed). Ridge is left out: it gives no range, so it cannot raise alerts.
Check: the masked CNN line must reproduce Phase 1 (median 0.107/h, mean 0.822, worst 7.18, car 11).
Reads results only; writes nothing. Usage: python3 -B analysis/alert_rate_models.py . > reports/alert_rate_models.txt
"""
import os, sys, numpy as np
N = sys.argv[1]
exec(open(os.path.join(N, "analysis", "alert_rule.py")).read().split("PCQ = {}")[0])   # data, tt, cq, episodes

P = 45
MODELS = {"masked CNN": ("results", "mcnn", [0, 1, 2]), "masked GRU": ("results", "mgru", [0, 1, 2]),
          "XGBoost": ("results_xgb5000", "xgb", [0]), "linear quantile": ("results", "linq", [0, 1, 2])}

def rates(root, name, seeds):
    res = {}
    for k in range(4):
        for i, s in enumerate(seeds):
            for tg in ("eLoad", "tPos", "maf"):
                d = np.load(f"{N}/{root}/fold{k}/{name}_{tg}_W30_s{s}.npz")
                q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
                Pp, y, ix, c = d["test_p"], d["test_y"], d["test_idx"], d["test_car"]
                for cc in np.unique(c):
                    r = c == cc; o = np.argsort(ix[r]); out = ((y[r] < Pp[r, 0] - q) | (y[r] > Pp[r, 2] + q))[o]
                    key = (k, int(cc)); res.setdefault(key, np.zeros(len(seeds))); res[key][i] += episodes(ix[r][o], out, P)
    return {key: v.mean() / (np.sum((car == key[1]) & ~warm & full) / 3600) for key, v in res.items()}

print(f"Alert events per driving hour, TEST cars, pooled ranges, P = {P} s (all three readings together, as in Phase 1)")
for m, (root, name, seeds) in MODELS.items():
    r = rates(root, name, seeds); v = np.array(list(r.values())); worst = max(r, key=r.get)[1]
    print(f"  {m:15} ({len(seeds)} seed{'s' if len(seeds) > 1 else ''}): median {np.median(v):.3f}/h, mean {v.mean():.3f}, "
          f"worst {v.max():.2f} (car {worst}), above 0.1/h: {int(np.sum(v > 0.1))}/{len(v)}, above 1/h: {int(np.sum(v > 1))}/{len(v)}")
    print("     per car: " + " ".join(f"{c}:{x:.2f}" for (k, c), x in sorted(r.items(), key=lambda z: z[0][1])))

"""Niriksha Phase 2 step 1: standard fault-detection metrics (plan in the team brief, 24 Nov 2026, before running).

Uses the OFFICIAL fault set (analysis/fault_original_plan.py: 12 fault types, same placements, SD sizes, clipping)
and the saved test predictions; no model is re-run.

For each test car, reading and fault type, all of that car's faults of that type are placed in its test drives at
once (one per chosen stretch), giving one labelled series (fault seconds = 1). Then, per model:
  - alert-active seconds: from the 45th second of a run of >= 45 s outside the pooled CQR range until 45 s after the
    run ends (Phase 1 on- and off-delay), within unbroken stretches;
  - event-wise recall = faults with >= 1 alert-active second inside them / faults           (Garg et al. 2021)
  - time-wise precision = alert-active seconds inside faults / all alert-active seconds      (Garg et al. 2021)
  - composite F-score = harmonic mean of the two (0 when there is no alert at all)           (Garg et al. 2021)
  - threshold-free scores per second: |reading - middle guess| / (range width / 3.29), giving ROC-AUC and PR-AUC
    (average precision)                                                  (Sorbo & Ruocco 2023; Saito & Rehmsmeier 2015)
Point-adjust is not used (Kim et al. 2022). Noise faults are drawn once per placement and shared by all models.
Seeds are averaged per car; masked CNN vs each model per car: Wilcoxon signed-rank, Holm over all comparisons.
Reads results only; writes nothing. Usage: python -u -B analysis/fault_metrics.py . > reports/phase2_fault_metrics.txt
"""
import os, sys, numpy as np
from scipy.stats import wilcoxon, rankdata
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "fault_original_plan.py")).read()
exec(src.split("rng = np.random.default_rng(0)")[0])   # data, helpers, FAULTS, apply_sd, LIMITS, name (unchanged)

def active_seconds(out, brk):
    """Alert-active seconds under the Phase 1 rule (on-delay and off-delay P_ON), stretch by stretch."""
    act = np.zeros(len(out), bool)
    for a, b in zip(brk[:-1], brk[1:]):
        o = out[a:b].astype(int); d = np.diff(np.r_[0, o, 0]); st = np.flatnonzero(d == 1); en = np.flatnonzero(d == -1)
        for s_, e_ in zip(st, en):
            if e_ - s_ >= P_ON:
                act[a + s_ + P_ON - 1: a + min(e_ + P_ON, b - a)] = True
    return act

def roc_auc(score, lab):
    n1 = lab.sum(); n0 = len(lab) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(score); return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def pr_auc(score, lab):           # average precision; ties broken by stable order of a descending sort
    if lab.sum() == 0: return np.nan
    o = np.argsort(-score, kind="stable"); l = lab[o]; tp = np.cumsum(l)
    return float(np.mean(tp[l] / (np.flatnonzero(l) + 1)))

rng = np.random.default_rng(0)                              # same placement draws as fault_original_plan.py
KEYS = ("recall", "precision", "F", "ROC-AUC", "PR-AUC")
res = {}                                                    # res[tg][f][m][car] = dict of the five metrics
for tg, label in TG.items():
    res[tg] = {f: {m: {} for m in MODELS} for f in FAULTS}
    for fold in range(4):
        trc, _, _ = T.fold_cars(fold)
        sd = float(np.nanstd(X[np.isin(car, trc) & ~warm, T.SIG.index(tg)]))
        ref = np.load(f"{N}/results/fold{fold}/mcnn_{tg}_W30_s0.npz")
        o = np.argsort(ref["test_idx"]); ix = ref["test_idx"][o]; cars_f = ref["test_car"][o]; y = ref["test_y"][o]
        brk_all = np.r_[0, np.flatnonzero((np.diff(ix) != 1) | (np.diff(seg[ix]) != 0)) + 1, len(ix)]
        place = []
        for cc in np.unique(cars_f):
            st = [(a, L) for a, L in stretches(ix) if cars_f[a] == cc and L >= MIN_STRETCH]
            pick = rng.choice(len(st), size=min(MAX_PER_CAR, len(st)), replace=False)
            for p in sorted(pick):
                a, L = st[p]; place.append((int(cc), a, L, int(rng.integers(0, L - FAULT_S + 1))))
        # damaged series and labels, built once per fault and shared by every model and seed
        damaged = {}
        for f in FAULTS:
            yd = y.astype(float).copy(); lab = np.zeros(len(y), bool)
            for cc, a, L, off in place:
                s0 = a + off; yd[s0:s0 + FAULT_S] = apply_sd(y[s0:s0 + FAULT_S], f[0], f[1], sd, LIMITS[tg]); lab[s0:s0 + FAULT_S] = True
            damaged[f] = (yd, lab)
        preds = {}
        for m, (root, mname, seeds) in MODELS.items():
            preds[m] = []
            for s in seeds:
                d = np.load(f"{N}/{root}/fold{fold}/{mname}_{tg}_W30_s{s}.npz")
                assert np.array_equal(d["test_idx"], ref["test_idx"]) and np.array_equal(d["cal_idx"], ref["cal_idx"]), "rows differ"
                q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
                P = d["test_p"][o]; preds[m].append((P[:, 0] - q, P[:, 2] + q, P[:, 1]))
        for cc in np.unique(cars_f):
            rows = np.flatnonzero(cars_f == cc); r0, r1 = rows[0], rows[-1] + 1
            assert np.all(np.diff(rows) == 1), "car rows not contiguous"
            brk = np.r_[0, brk_all[(brk_all > r0) & (brk_all < r1)] - r0, r1 - r0]
            ev = [(a - r0 + off) for c2, a, L, off in place if c2 == cc]
            for f in FAULTS:
                yd, lab = damaged[f][0][r0:r1], damaged[f][1][r0:r1]
                for m in MODELS:
                    vals = []
                    for lo, hi, mid in preds[m]:
                        lo, hi, mid = lo[r0:r1], hi[r0:r1], mid[r0:r1]
                        act = active_seconds((yd < lo) | (yd > hi), brk)
                        rec = np.mean([act[s0:s0 + FAULT_S].any() for s0 in ev])
                        prec = (act & lab).sum() / act.sum() if act.sum() else np.nan
                        F = 0.0 if (rec == 0 or np.isnan(prec) or prec == 0) else 2 * prec * rec / (prec + rec)
                        z = np.abs(yd - mid) / np.maximum((hi - lo) / 3.29, 1e-6)
                        vals.append((rec, prec, F, roc_auc(z, lab), pr_auc(z, lab)))
                    v = np.array(vals, float)
                    res[tg][f][m][int(cc)] = dict(zip(KEYS, np.nanmean(v, 0) if np.any(~np.isnan(v)) else v[0]))

def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj

def mean_over(tg, f, m, k):
    return np.nanmean([res[tg][f][m][c][k] for c in sorted(res[tg][f][m])])

print("NIRIKSHA PHASE 2 STEP 1: STANDARD FAULT-DETECTION METRICS (official fault set; test cars; plan in brief 24 Nov 2026)")
print("recall = event-wise, precision = time-wise, F = composite F-score (Garg et al. 2021); ROC-AUC and PR-AUC are")
print("threshold-free, per second. Values = mean over test cars (seeds averaged within each car).")
print("Fault share of test time is small, so PR-AUC of a random score is close to that share (shown as 'base').\n")
tests = []
for tg, label in TG.items():
    cars = sorted(res[tg][FAULTS[0]]["masked CNN"])
    print(f"===== {label}: {len(cars)} test cars")
    print(f"  {'fault':15} {'model':15} {'recall':>7} {'precis.':>7} {'F':>6} {'ROC-AUC':>8} {'PR-AUC':>7}")
    for f in FAULTS:
        for m in MODELS:
            print(f"  {name(f):15} {m:15} " + " ".join(f"{mean_over(tg, f, m, k):{w}.3f}" for k, w in zip(KEYS, (7, 7, 6, 8, 7))))
        for m in [x for x in MODELS if x != "masked CNN"]:
            for k in ("F", "ROC-AUC", "PR-AUC"):
                a = np.array([res[tg][f]["masked CNN"][c][k] for c in cars]); b = np.array([res[tg][f][m][c][k] for c in cars])
                ok = ~np.isnan(a) & ~np.isnan(b)
                p = wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 and np.any(a[ok] != b[ok]) else np.nan
                tests.append((label, name(f), m, k, int(np.sum(a[ok] > b[ok] + 1e-9)), int(np.sum(a[ok] < b[ok] - 1e-9)), int(ok.sum()), p))
    print("  -- average over all 12 fault types")
    for m in MODELS:
        print(f"  {'all faults':15} {m:15} " + " ".join(f"{np.nanmean([mean_over(tg, f, m, k) for f in FAULTS]):{w}.3f}" for k, w in zip(KEYS, (7, 7, 6, 8, 7))))
    print()
ps = np.array([t[7] for t in tests]); valid = ~np.isnan(ps); adj = np.full(len(ps), np.nan); adj[valid] = holm(ps[valid])
print(f"Masked CNN vs each model, per car (Wilcoxon signed-rank; Holm over all {int(valid.sum())} tests with a p-value)")
order = np.argsort(np.where(np.isnan(adj), 9, adj))
for i in order[:15]:
    t = tests[i]
    print(f"  {t[0]:11} {t[1]:15} {t[3]:7} vs {t[2]:15}: CNN higher on {t[4]}/{t[6]} cars, lower on {t[5]}; p = {t[7]:.4f}, Holm p = {adj[i]:.4f}")
print(f"  (15 smallest Holm p-values shown; tests with Holm p < 0.05: {int(np.sum(adj[valid] < 0.05))})")

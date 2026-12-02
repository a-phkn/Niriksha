"""POST-HOC (deviation from the Phase 2 plan, not pre-registered): masked CNN vs XGBoost on the official fault set.
Reads saved predictions only; trains nothing; writes nothing (the caller saves the printed report).
Usage: python -u -B analysis/posthoc_cnn_xgb.py ~/Desktop/Niriksha > reports/phase2_posthoc_cnn_xgb.txt

Every choice below is either taken unchanged from an existing project script or has its reason stated.

(a) F per car, averaged over the 12 official fault types (equal weight: the official plan ranks no fault above another).
    F, fault placements, noise draws, seeds-averaged-per-car: unchanged from analysis/fault_metrics.py.
    Test: CNN vs XGBoost per car, two-sided Wilcoxon signed-rank (the project's test throughout), one test per reading
    = 3 tests, Holm over those 3 (same correction as Phase 2). Also: win counts, every per-car difference, and a
    bootstrap 95% interval of the mean difference (10,000 resamples of cars; descriptive only, too few cars to trust).

(b) Equal false alarms. The two models raise different numbers of false alarms under the 45 s rule, so comparing
    their catch rates directly mixes "better score" with "more trigger-happy". Here both are held to the same rate.
    Score per second: z = |reading - middle guess| / (range width / 3.29), unchanged from fault_metrics.py
    (3.29 = width of a 90% normal range in SDs, 2 x 1.645, so z is roughly "SDs from the middle guess").
    Alarm: z above a threshold for 45 s in a row (the Phase 1 rule's 45 s, chosen on calibration cars in alert_rule.py).
    Threshold: one per model, seed and reading, shared by all test cars (a single deployable setting, not per car),
    set on the UNDAMAGED test data so the false-alarm rate hits each target. Targets and why:
      - the CNN's own 45 s-rule false-alarm rate: the operating point of the actual alert system;
      - 0.1/h and 1/h: the two bars Phase 1 already reports against (alert_rule.py: "cars above 0.1/h", "above 1/h").
    Caught / dropped: as in fault_original_plan.py. A fault is dropped if the undamaged copy already alarms inside its
    window; otherwise it is caught if the damaged copy alarms inside its window.
    Limitation: thresholds are set on test data (equally for both models), so this compares the scores, not a
    threshold you could ship.
"""
import os, sys, numpy as np
from scipy.stats import wilcoxon
N = os.path.expanduser(sys.argv[1]); sys.argv[1] = N
__file__ = os.path.join(N, "analysis", "fault_original_plan.py")
exec(open(__file__).read().split("rng = np.random.default_rng(0)")[0])   # data, helpers, FAULTS, MODELS, apply_sd
src = open(os.path.join(N, "analysis", "fault_metrics.py")).read()
_a = src.index("def active_seconds")
exec(src[_a:src.index("rng = np.random.default_rng(0)", _a)])  # active_seconds (marker also appears at line 22)

CMP = ("masked CNN", "XGBoost")
TARGETS = ("cnn", 0.1, 1.0)

def runs(e, sid):
    """Position (1, 2, ...) of each True second within its run; runs never cross a break in the data."""
    start = e & ~(np.r_[False, e[:-1]] & (sid == np.r_[-1, sid[:-1]]))
    rid = np.cumsum(start); first = np.flatnonzero(start)
    pos = np.zeros(len(e), np.int64); pos[e] = np.arange(len(e))[e] - first[rid[e] - 1] + 1
    return pos

def alarms_per_hour(e, sid, hours):        # one alarm per run that reaches 45 s, as in the Phase 1 rule
    return np.sum(runs(e, sid) == P_ON) / hours

def thr_for(z, sid, rate, hours):           # smallest threshold whose false-alarm rate is <= the target (bisection)
    lo, hi = 0.0, float(np.nanmax(z)) + 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if alarms_per_hour(z > mid, sid, hours) > rate: lo = mid
        else: hi = mid
    return hi

def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj

rng = np.random.default_rng(0)
F_res, out = {}, {}
for tg, label in TG.items():
    print(f"[progress] {label}: F per car", file=sys.stderr, flush=True)
    F_res[tg] = {m: {} for m in MODELS}
    folds = []
    for fold in range(4):            # same order of random draws as fault_metrics.py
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
        damaged = {}
        for f in FAULTS:
            yd = y.astype(float).copy(); lab = np.zeros(len(y), bool)
            for cc, a, L, off in place:
                s0 = a + off; yd[s0:s0 + FAULT_S] = apply_sd(y[s0:s0 + FAULT_S], f[0], f[1], sd, LIMITS[tg]); lab[s0:s0 + FAULT_S] = True
            damaged[f] = (yd, lab)
        sid = np.repeat(np.arange(len(brk_all) - 1), np.diff(brk_all))
        preds = {}
        for m, (root, mname, seeds) in MODELS.items():
            preds[m] = []
            for s in seeds:
                d = np.load(f"{N}/{root}/fold{fold}/{mname}_{tg}_W30_s{s}.npz")
                assert np.array_equal(d["test_idx"], ref["test_idx"]), "rows differ"
                q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
                P = d["test_p"][o]; preds[m].append((P[:, 0] - q, P[:, 2] + q, P[:, 1]))
        # (a) F per car, exactly as fault_metrics.py
        for cc in np.unique(cars_f):
            rows = np.flatnonzero(cars_f == cc); r0, r1 = rows[0], rows[-1] + 1
            brk = np.r_[0, brk_all[(brk_all > r0) & (brk_all < r1)] - r0, r1 - r0]
            ev = [(a - r0 + off) for c2, a, L, off in place if c2 == cc]
            for m in MODELS:
                Fs = []
                for f in FAULTS:
                    yd, lab = damaged[f][0][r0:r1], damaged[f][1][r0:r1]; v = []
                    for lo, hi, mid in preds[m]:
                        act = active_seconds((yd < lo[r0:r1]) | (yd > hi[r0:r1]), brk)
                        rec = np.mean([act[s0:s0 + FAULT_S].any() for s0 in ev])
                        prec = (act & lab).sum() / act.sum() if act.sum() else np.nan
                        v.append(0.0 if (rec == 0 or np.isnan(prec) or prec == 0) else 2 * prec * rec / (prec + rec))
                    Fs.append(np.mean(v))
                F_res[tg][m][int(cc)] = np.array(Fs)
        folds.append(dict(y=y, sid=sid + (folds[-1]["sid"].max() + 1 if folds else 0), place=place,
                          damaged=damaged, preds={m: preds[m] for m in CMP}))
    # (b) equal false alarms
    print(f"[progress] {label}: equal-false-alarm thresholds", file=sys.stderr, flush=True)
    hours = sum(len(fd["y"]) for fd in folds) / 3600
    sidc = np.concatenate([fd["sid"] for fd in folds])
    rule = {(m, si): alarms_per_hour(np.concatenate([(fd["y"] < fd["preds"][m][si][0]) | (fd["y"] > fd["preds"][m][si][1]) for fd in folds]), sidc, hours)
            for m in CMP for si in range(len(folds[0]["preds"][m]))}
    out[tg] = {"hours": hours, "rule": rule, "cnn_rule": np.mean([v for (m, _), v in rule.items() if m == "masked CNN"])}
    for m in CMP:
        for si in range(len(folds[0]["preds"][m])):
            zs = [np.abs(fd["y"] - fd["preds"][m][si][2]) / np.maximum((fd["preds"][m][si][1] - fd["preds"][m][si][0]) / 3.29, 1e-6) for fd in folds]
            zc = np.concatenate(zs)
            for tgt in TARGETS:
                thr = thr_for(zc, sidc, out[tg]["cnn_rule"] if tgt == "cnn" else tgt, hours)
                out[tg].setdefault(("achieved", m, tgt), []).append(alarms_per_hour(zc > thr, sidc, hours))
                percar, dropped = {}, 0
                for fd, z in zip(folds, zs):
                    lo, hi, mid = fd["preds"][m][si]; w = np.maximum((hi - lo) / 3.29, 1e-6)
                    al_c = runs(z > thr, fd["sid"]) >= P_ON
                    for f in FAULTS:
                        al_d = runs(np.abs(fd["damaged"][f][0] - mid) / w > thr, fd["sid"]) >= P_ON
                        for cc, a, L, o2 in fd["place"]:
                            s0 = a + o2
                            if al_c[s0:s0 + FAULT_S].any(): dropped += 1; continue
                            percar.setdefault(cc, []).append(al_d[s0:s0 + FAULT_S].any())
                out[tg].setdefault(("dropped", m, tgt), []).append(dropped)
                for cc, v in percar.items():
                    out[tg].setdefault((m, tgt), {}).setdefault(cc, []).append(np.mean(v))

# ---------------- report
print("POST-HOC, NOT PRE-REGISTERED (deviation from the Phase 2 plan): masked CNN vs XGBoost\n")
print("Check: these F means must match the 'all faults' F column of reports/phase2_fault_metrics.txt")
for tg, label in TG.items():
    print(f"  {label:11} " + "  ".join(f"{m}: {np.mean([F_res[tg][m][c].mean() for c in F_res[tg][m]]):.3f}" for m in MODELS))
print("\n(a) F averaged over the 12 fault types, per car; difference = CNN - XGBoost; Wilcoxon signed-rank, Holm over 3")
bs = np.random.default_rng(42); ps, lines = [], []
for tg, label in TG.items():
    cars = sorted(F_res[tg]["masked CNN"])
    a = np.array([F_res[tg]["masked CNN"][c].mean() for c in cars]); b = np.array([F_res[tg]["XGBoost"][c].mean() for c in cars]); d = a - b
    p = wilcoxon(a, b).pvalue; ps.append(p)
    boot = [bs.choice(d, len(d)).mean() for _ in range(10000)]
    lines.append((label, len(cars), a.mean(), b.mean(), d.mean(), np.percentile(boot, [2.5, 97.5]),
                  int((d > 1e-9).sum()), int((d < -1e-9).sum()), p, " ".join(f"{c}:{x:+.3f}" for c, x in zip(cars, d))))
for L, pa in zip(lines, holm(np.array(ps))):
    print(f"  {L[0]:11} {L[1]:2} cars  F {L[2]:.3f} vs {L[3]:.3f}; mean difference {L[4]:+.4f} (bootstrap 95% {L[5][0]:+.4f} to {L[5][1]:+.4f}, descriptive)")
    print(f"              CNN higher on {L[6]}, lower on {L[7]}; p = {L[8]:.4f}, Holm p = {pa:.4f}")
    print(f"              per car: {L[9]}")
print("\n(b) Share of faults caught when both models raise the same false alarms per hour (45 s rule on score z)")
print("    mean over cars (each car: mean over its faults, seeds averaged); thresholds set on undamaged test data")
for tg, label in TG.items():
    r = out[tg]["rule"]
    print(f"  {label} ({out[tg]['hours']:.0f} test hours). Real 45 s rule false alarms/h: CNN {np.mean([v for (m, _), v in r.items() if m == 'masked CNN']):.3f}, XGBoost {np.mean([v for (m, _), v in r.items() if m == 'XGBoost']):.3f}")
    for tgt in TARGETS:
        cars = sorted(out[tg][("masked CNN", tgt)])
        a = np.array([np.mean(out[tg][("masked CNN", tgt)][c]) for c in cars]); b = np.array([np.mean(out[tg][("XGBoost", tgt)][c]) for c in cars])
        tag = f"CNN's rule rate {out[tg]['cnn_rule']:.3f}/h" if tgt == "cnn" else f"{tgt}/h"
        ach = " / ".join(f"{np.mean(out[tg][('achieved', m, tgt)]):.3f}" for m in CMP)
        drp = " / ".join(f"{np.mean(out[tg][('dropped', m, tgt)]):.0f}" for m in CMP)
        print(f"    {tag:24}: CNN {a.mean()*100:5.1f}%  XGBoost {b.mean()*100:5.1f}%  CNN higher on {int((a > b + 1e-9).sum())}/{len(cars)}, lower on {int((a < b - 1e-9).sum())}"
              f"  [achieved FA/h CNN / XGB {ach}; faults dropped {drp}]")

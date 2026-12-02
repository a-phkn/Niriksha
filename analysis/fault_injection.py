"""Niriksha Phase 2, step 1: injected sensor faults (plan written in the team brief on 19 Nov 2026, before any run).

What it does
  For each test car and each monitored reading (engine load, throttle, airflow), it picks up to 20 unbroken test
  stretches of at least 180 s, adds a 120 s fault to the saved real readings, and re-applies each model's existing
  calibrated range (pooled CQR from the fold's calibration cars) and the 45 s alert rule. Nothing is re-trained or
  re-tuned. Predictions are reused unchanged: when a reading is checked, its own group is hidden from every model
  (HIDE in train/train.py), so damaging that reading cannot change its prediction.

Faults (one reading at a time): reads too low or too high by 5%, 10%, 20%; stuck at its value when the fault starts.
Caught = an alert on the damaged reading fires inside the fault window, and the undamaged copy has no alert run that
overlaps the window (those faults are dropped and counted). Delay = seconds from fault start to the alert.
Comparison: per car, share caught (mean over seeds), masked CNN vs each other model, Wilcoxon signed-rank, Holm.

Reads results/ and results_xgb5000/ only. Writes nothing; the caller saves the printed report.
Usage (from the project folder): python3 -B analysis/fault_injection.py . > reports/phase2_faults.txt
"""
import sys, numpy as np
from scipy.stats import wilcoxon
N = sys.argv[1]; sys.path.insert(0, N + "/train"); import train as T
X, seg, car, warm, tune = T.load()

P_ON = 45                       # alert rule from Phase 1: 45 s outside in a row
FAULT_S, MIN_STRETCH, MAX_PER_CAR = 120, 180, 20
FAULTS = [("low", 0.05), ("low", 0.10), ("low", 0.20), ("high", 0.05), ("high", 0.10), ("high", 0.20), ("stuck", None)]
MODELS = {"masked CNN": ("results", "mcnn", [0, 1, 2]), "masked GRU": ("results", "mgru", [0, 1, 2]),
          "XGBoost": ("results_xgb5000", "xgb", [0]), "linear quantile": ("results", "linq", [0, 1, 2])}
TG = {"eLoad": "Engine load", "tPos": "Throttle", "maf": "Airflow"}

def cq(s):                      # CQR correction (Romano et al. 2019), same as Phase 1
    n = len(s); return np.quantile(s, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")

def stretches(ix):              # unbroken 1-s runs of sorted test rows: (start, length) in sorted order
    brk = np.r_[0, np.flatnonzero((np.diff(ix) != 1) | (np.diff(seg[ix]) != 0)) + 1, len(ix)]
    return [(a, b - a) for a, b in zip(brk[:-1], brk[1:])]

def first_alert(out):           # position of the 45th second of the first run of >= 45 outside seconds, or None
    run = 0
    for i, o in enumerate(out):
        run = run + 1 if o else 0
        if run >= P_ON: return i
    return None

def clean_alert_overlaps(out, s0, s1):   # does an alert run (>= 45 s outside) in the clean copy touch [s0, s1)?
    run, start = 0, 0
    for i, o in enumerate(out):
        if o:
            if run == 0: start = i
            run += 1
        else:
            if run >= P_ON and start < s1 and i > s0: return True
            run = 0
    return run >= P_ON and start < s1

def apply(y, kind, size):
    z = y.copy()
    if kind == "low": z *= (1 - size)
    elif kind == "high": z *= (1 + size)
    else: z[:] = y[0]
    return z

rng = np.random.default_rng(0)
res = {}                        # res[tg][fault][model][car] = (share caught, mean delay s or nan, dropped, n)
for tg, label in TG.items():
    res[tg] = {f: {m: {} for m in MODELS} for f in FAULTS}
    for fold in range(4):
        ref = np.load(f"{N}/results/fold{fold}/mcnn_{tg}_W30_s0.npz")
        o = np.argsort(ref["test_idx"]); ix = ref["test_idx"][o]; cars_f = ref["test_car"][o]
        # placements, fixed once per fold and reading, shared by every model, seed and fault
        place = []
        for cc in np.unique(cars_f):
            st = [(a, L) for a, L in stretches(ix) if cars_f[a] == cc and L >= MIN_STRETCH]
            pick = rng.choice(len(st), size=min(MAX_PER_CAR, len(st)), replace=False)
            for p in sorted(pick):
                a, L = st[p]; place.append((int(cc), a, L, int(rng.integers(0, L - FAULT_S + 1))))
        for m, (root, name, seeds) in MODELS.items():
            per_seed = []
            for s in seeds:
                d = np.load(f"{N}/{root}/fold{fold}/{name}_{tg}_W30_s{s}.npz")
                assert np.array_equal(d["test_idx"], ref["test_idx"]) and np.array_equal(d["cal_idx"], ref["cal_idx"]), "rows differ"
                q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
                P, y = d["test_p"][o], d["test_y"][o]; lo, hi = P[:, 0] - q, P[:, 2] + q
                rows = {}
                for f in FAULTS:
                    for cc, a, L, off in place:
                        yy, l_, h_ = y[a:a + L], lo[a:a + L], hi[a:a + L]
                        out_clean = (yy < l_) | (yy > h_)
                        s0, s1 = off, off + FAULT_S
                        if clean_alert_overlaps(out_clean, max(0, s0 - P_ON), s1):
                            rows.setdefault((f, cc), []).append(None); continue
                        yd = yy.copy(); yd[s0:s1] = apply(yy[s0:s1], *f)
                        hit = first_alert(((yd < l_) | (yd > h_))[s0:s1])
                        rows.setdefault((f, cc), []).append(np.nan if hit is None else float(hit + 1))
                per_seed.append(rows)
            for (f, cc) in per_seed[0]:
                caught, delays, dropped, n = [], [], [], []
                for rows in per_seed:
                    v = [x for x in rows[(f, cc)] if x is not None]
                    dropped.append(len(rows[(f, cc)]) - len(v)); n.append(len(v))
                    caught.append(np.mean(~np.isnan(v)) if v else np.nan)
                    delays += [x for x in v if not np.isnan(x)]
                res[tg][f][m][cc] = (np.nanmean(caught), np.mean(delays) if delays else np.nan, np.mean(dropped), np.mean(n))

def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj

print("NIRIKSHA PHASE 2: INJECTED SENSOR FAULTS (test cars only; plan in team brief, 19 Nov 2026)")
print(f"fault length {FAULT_S} s in unbroken stretches >= {MIN_STRETCH} s, <= {MAX_PER_CAR} per car per reading, seed 0;"
      f" alert = {P_ON} s outside the pooled CQR range; caught share = mean over seeds\n")
tests = []
for tg, label in TG.items():
    cars = sorted(res[tg][FAULTS[0]]["masked CNN"])
    print(f"===== {label}: {len(cars)} test cars")
    for f in FAULTS:
        fname = "stuck" if f[0] == "stuck" else f"{f[0]} {int(f[1]*100)}%"
        line = []
        for m in MODELS:
            v = res[tg][f][m]; c = np.array([v[k][0] for k in cars]); dl = np.array([v[k][1] for k in cars])
            line.append(f"{m}: caught {np.nanmean(c)*100:5.1f}%, delay {np.nanmean(dl):5.1f} s")
        drop = np.mean([res[tg][f]["masked CNN"][k][2] for k in cars]); n = np.mean([res[tg][f]["masked CNN"][k][3] for k in cars])
        print(f"  {fname:9} | " + " | ".join(line) + f" | per car: {n:.1f} faults scored, {drop:.1f} dropped (CNN)")
        for m in [x for x in MODELS if x != "masked CNN"]:
            a = np.array([res[tg][f]["masked CNN"][k][0] for k in cars]); b = np.array([res[tg][f][m][k][0] for k in cars])
            ok = ~np.isnan(a) & ~np.isnan(b)
            p = wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 and np.any(a[ok] != b[ok]) else np.nan
            tests.append((label, fname, m, int(np.sum(a[ok] > b[ok] + 1e-9)), int(np.sum(a[ok] < b[ok] - 1e-9)), int(ok.sum()), p))
    print()
ps = np.array([t[6] for t in tests]); valid = ~np.isnan(ps); adj = np.full(len(ps), np.nan); adj[valid] = holm(ps[valid])
print("Masked CNN vs each model, share caught per car (Wilcoxon signed-rank; Holm over all comparisons below)")
for t, pa in zip(tests, adj):
    print(f"  {t[0]:11} {t[1]:9} vs {t[2]:15}: CNN higher on {t[3]}/{t[5]} cars, lower on {t[4]}; p = {t[6]:.3f}, Holm p = {pa:.3f}")

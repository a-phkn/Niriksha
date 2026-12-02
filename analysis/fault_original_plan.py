"""Niriksha Phase 2: the brief's ORIGINAL secondary fault plan ("What we measure > Secondary: injected sensor faults",
written before any Phase 1 result). This is the official secondary result; analysis/fault_injection.py (5/10/20%) and
analysis/fault_sweep.py are disclosed additional analyses.

Faults, as listed in the brief (SD = the reading's standard deviation on the fold's training cars, warm-up excluded):
  bias 1 SD; drift 0 -> 2 SD; white noise 2 SD; stuck (hold the value); spike (single-sample jump);
  smaller level: bias 0.5 SD and drift 0 -> 0.5 SD.
Details the brief leaves open, filled in and disclosed (not chosen from results):
  - sign: both directions are run for bias, drift and spike;
  - spike height 2 SD, one second, placed 60 s into the window;
  - fault length 120 s and placement exactly as in fault_injection.py (unbroken test stretches >= 180 s, seed 0),
    because unbroken test stretches are short (median about 3 minutes);
  - damaged values are clipped to the physical limits used in cleaning (load and throttle 0-100 %, airflow >= 0.01 g/s);
  - noise uses its own random generator (seed 1), so the fault placements are identical to fault_injection.py.
Not measured (disclosed): whether the alert names the right reading. A damaged reading would also change other
readings' predictions, which needs the models re-run; here only the damaged reading's own alert is scored.
Everything else as fault_injection.py: test cars only, same four models, pooled CQR ranges, 45 s rule, caught =
alert on the damaged reading inside the window and no alert run on the undamaged copy overlapping it.
Reads results only; writes nothing. Usage: python -u -B analysis/fault_original_plan.py . > reports/phase2_faults_original_plan.txt
"""
import os, sys, numpy as np
from scipy.stats import wilcoxon
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fault_injection.py")).read()
exec(src.split("def apply(")[0])                  # loads data, settings and helper functions unchanged

LIMITS = {"eLoad": (0.0, 100.0), "tPos": (0.0, 100.0), "maf": (0.01, 655.0)}
FAULTS = [("bias", 1.0), ("bias", -1.0), ("drift", 2.0), ("drift", -2.0), ("noise", 2.0), ("stuck", None),
          ("spike", 2.0), ("spike", -2.0), ("bias", 0.5), ("bias", -0.5), ("drift", 0.5), ("drift", -0.5)]
nrng = np.random.default_rng(1)

def apply_sd(y, kind, size, sd, lim):
    z = y.astype(float).copy(); n = len(z)
    if kind == "bias": z += size * sd
    elif kind == "drift": z += size * sd * np.arange(1, n + 1) / n
    elif kind == "noise": z += nrng.normal(0.0, size * sd, n)
    elif kind == "stuck": z[:] = y[0]
    elif kind == "spike": z[60] += size * sd
    return np.clip(z, *lim)

def name(f): return f[0] if f[1] is None else f"{f[0]} {f[1]:+g} SD"

rng = np.random.default_rng(0)                    # same placement draws, in the same order, as fault_injection.py
res, sds = {}, {}
for tg, label in TG.items():
    res[tg] = {f: {m: {} for m in MODELS} for f in FAULTS}
    for fold in range(4):
        trc, _, _ = T.fold_cars(fold)
        sd = float(np.nanstd(X[np.isin(car, trc) & ~warm, T.SIG.index(tg)])); sds[(tg, fold)] = sd
        ref = np.load(f"{N}/results/fold{fold}/mcnn_{tg}_W30_s0.npz")
        o = np.argsort(ref["test_idx"]); ix = ref["test_idx"][o]; cars_f = ref["test_car"][o]
        place = []
        for cc in np.unique(cars_f):
            st = [(a, L) for a, L in stretches(ix) if cars_f[a] == cc and L >= MIN_STRETCH]
            pick = rng.choice(len(st), size=min(MAX_PER_CAR, len(st)), replace=False)
            for p in sorted(pick):
                a, L = st[p]; place.append((int(cc), a, L, int(rng.integers(0, L - FAULT_S + 1))))
        for m, (root, mname, seeds) in MODELS.items():
            per_seed = []
            for s in seeds:
                d = np.load(f"{N}/{root}/fold{fold}/{mname}_{tg}_W30_s{s}.npz")
                assert np.array_equal(d["test_idx"], ref["test_idx"]) and np.array_equal(d["cal_idx"], ref["cal_idx"]), "rows differ"
                q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
                P, y = d["test_p"][o], d["test_y"][o]; lo, hi = P[:, 0] - q, P[:, 2] + q
                rows = {}
                for f in FAULTS:
                    for cc, a, L, off in place:
                        yy, l_, h_ = y[a:a + L], lo[a:a + L], hi[a:a + L]
                        s0, s1 = off, off + FAULT_S
                        if clean_alert_overlaps((yy < l_) | (yy > h_), max(0, s0 - P_ON), s1):
                            rows.setdefault((f, cc), []).append(None); continue
                        yd = yy.copy(); yd[s0:s1] = apply_sd(yy[s0:s1], f[0], f[1], sd, LIMITS[tg])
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

print("NIRIKSHA PHASE 2: ORIGINAL SECONDARY FAULT PLAN (from the brief, written before Phase 1 results; test cars only)")
print(f"fault length {FAULT_S} s, same placements as fault_injection.py; alert = {P_ON} s outside the pooled CQR range")
print("SD of each reading on the fold's training cars: " + ", ".join(f"{tg} fold{k} {v:.2f}" for (tg, k), v in sds.items()) + "\n")
tests = []
for tg, label in TG.items():
    cars = sorted(res[tg][FAULTS[0]]["masked CNN"])
    print(f"===== {label}: {len(cars)} test cars")
    for f in FAULTS:
        line = []
        for m in MODELS:
            v = res[tg][f][m]; c = np.array([v[k][0] for k in cars]); dl = np.array([v[k][1] for k in cars])
            line.append(f"{m}: caught {np.nanmean(c)*100:5.1f}%, delay {np.nanmean(dl) if np.any(~np.isnan(dl)) else float('nan'):5.1f} s")
        drop = np.mean([res[tg][f]["masked CNN"][k][2] for k in cars]); n = np.mean([res[tg][f]["masked CNN"][k][3] for k in cars])
        print(f"  {name(f):15} | " + " | ".join(line) + f" | per car: {n:.1f} scored, {drop:.1f} dropped")
        for m in [x for x in MODELS if x != "masked CNN"]:
            a = np.array([res[tg][f]["masked CNN"][k][0] for k in cars]); b = np.array([res[tg][f][m][k][0] for k in cars])
            ok = ~np.isnan(a) & ~np.isnan(b)
            p = wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 and np.any(a[ok] != b[ok]) else np.nan
            tests.append((label, name(f), m, int(np.sum(a[ok] > b[ok] + 1e-9)), int(np.sum(a[ok] < b[ok] - 1e-9)), int(ok.sum()), p))
    print()
ps = np.array([t[6] for t in tests]); valid = ~np.isnan(ps); adj = np.full(len(ps), np.nan); adj[valid] = holm(ps[valid])
print("Masked CNN vs each model, share caught per car (Wilcoxon signed-rank; Holm over all comparisons below)")
for t, pa in zip(tests, adj):
    print(f"  {t[0]:11} {t[1]:15} vs {t[2]:15}: CNN higher on {t[3]}/{t[5]} cars, lower on {t[4]}; p = {t[6]:.3f}, Holm p = {pa:.3f}")

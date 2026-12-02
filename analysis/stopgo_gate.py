"""POST-HOC (not pre-registered): what does stop-go cost the driver if the monitor, like OBD itself, only checks
readings while the car is moving?

Why this rule: OBD monitors only run under "enabling criteria" (for example rpm above idle and a minimum airflow), so
skipping idle is standard practice, not a trick. "Stopped" = speed <= 0.5 km/h, the same bin as analysis/alert_detail.py; every other second
(including the few with speed missing) counts as moving, so missing speed never switches monitoring off.
Rule: unchanged 45 s on-delay = off-delay, pooled CQR ranges, masked CNN (3 seeds) - except that a second only counts
as "outside" while the car is moving. Everything else as in analysis/alert_rule.py (alert rate on unmodified test
driving) and analysis/fault_original_plan.py (official fault set, placements, caught / dropped rule).
Both rules are scored on identical damaged values (same draws), so the comparison is like for like.
Reads results only; writes nothing. Run in the niriksha environment:
  python -B analysis/stopgo_gate.py . > reports/stopgo_gate.txt
"""
import os, sys, numpy as np
N = sys.argv[1]
exec(open(os.path.join(N, "analysis", "alert_rule.py")).read().split("PCQ = {}")[0])   # data, tt, cq, episodes
P_ON, FAULT_S, MIN_STRETCH, MAX_PER_CAR = 45, 120, 180, 20
TG = {"eLoad": "Engine load", "tPos": "Throttle", "maf": "Airflow"}
LIMITS = {"eLoad": (0.0, 100.0), "tPos": (0.0, 100.0), "maf": (0.01, 655.0)}
FAULTS = [("bias", 1.0), ("bias", -1.0), ("drift", 2.0), ("drift", -2.0), ("noise", 2.0), ("stuck", None),
          ("spike", 2.0), ("spike", -2.0), ("bias", 0.5), ("bias", -0.5), ("drift", 0.5), ("drift", -0.5)]
nrng = np.random.default_rng(1)
def stretches(ix):
    brk = np.r_[0, np.flatnonzero((np.diff(ix) != 1) | (np.diff(seg[ix]) != 0)) + 1, len(ix)]
    return [(a, b - a) for a, b in zip(brk[:-1], brk[1:])]
def first_alert(out):
    run = 0
    for i, o in enumerate(out):
        run = run + 1 if o else 0
        if run >= P_ON: return i
    return None
def clean_alert_overlaps(out, s0, s1):
    run, start = 0, 0
    for i, o in enumerate(out):
        if o:
            if run == 0: start = i
            run += 1
        else:
            if run >= P_ON and start < s1 and i > s0: return True
            run = 0
    return run >= P_ON and start < s1
def apply_sd(y, kind, size, sd, lim):
    z = y.astype(float).copy(); n = len(z)
    if kind == "bias": z += size * sd
    elif kind == "drift": z += size * sd * np.arange(1, n + 1) / n
    elif kind == "noise": z += nrng.normal(0.0, size * sd, n)
    elif kind == "stuck": z[:] = y[0]
    elif kind == "spike": z[60] += size * sd
    return np.clip(z, *lim)
def name(f): return f[0] if f[1] is None else f"{f[0]} {f[1]:+g} SD"
RULES = ("always", "moving only")

# ---- alert rate on unmodified test driving
rate = {r: {} for r in RULES}; stopped_h = total_h = 0.0
for k in range(4):
    for s in (0, 1, 2):
        for tg in TG:
            d = np.load(f"{R}/fold{k}/mcnn_{tg}_W30_s{s}.npz"); q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
            Pp, y, ix, c, sp = d["test_p"], d["test_y"], d["test_idx"], d["test_car"], d["test_speed"]
            if s == 0 and tg == "eLoad": stopped_h += np.sum(sp <= 0.5) / 3600; total_h += len(sp) / 3600
            for cc in np.unique(c):
                r = c == cc; o = np.argsort(ix[r]); out = ((y[r] < Pp[r, 0] - q) | (y[r] > Pp[r, 2] + q))[o]; mov = ~(sp[r] <= 0.5)[o]
                for rule, oo in zip(RULES, (out, out & mov)):
                    rate[rule].setdefault((k, int(cc)), np.zeros(3))[s] += episodes(ix[r][o], oo, P_ON)
for rule in RULES:
    rate[rule] = {key: v.mean() / (np.sum((car == key[1]) & ~warm & full) / 3600) for key, v in rate[rule].items()}

# ---- official fault set, caught share per car (mean over seeds), both rules on the same damaged values
caught = {(tg, f, r): {} for tg in TG for f in FAULTS for r in RULES}; dropped = {r: 0.0 for r in RULES}
rng = np.random.default_rng(0)
for tg in TG:
    for fold in range(4):
        trc, _, _ = T.fold_cars(fold); sd = float(np.nanstd(X[np.isin(car, trc) & ~warm, T.SIG.index(tg)]))
        ref = np.load(f"{R}/fold{fold}/mcnn_{tg}_W30_s0.npz"); o = np.argsort(ref["test_idx"]); ix = ref["test_idx"][o]; cars_f = ref["test_car"][o]
        place = []
        for cc in np.unique(cars_f):
            st = [(a, L) for a, L in stretches(ix) if cars_f[a] == cc and L >= MIN_STRETCH]
            pick = rng.choice(len(st), size=min(MAX_PER_CAR, len(st)), replace=False)
            for p in sorted(pick):
                a, L = st[p]; place.append((int(cc), a, L, int(rng.integers(0, L - FAULT_S + 1))))
        dam = {(f, i): apply_sd(ref["test_y"][o][a + off: a + off + FAULT_S], f[0], f[1], sd, LIMITS[tg])
               for f in FAULTS for i, (cc, a, L, off) in enumerate(place)}
        for s in (0, 1, 2):
            d = np.load(f"{R}/fold{fold}/mcnn_{tg}_W30_s{s}.npz"); assert np.array_equal(d["test_idx"], ref["test_idx"])
            q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
            P, y, sp = d["test_p"][o], d["test_y"][o], d["test_speed"][o]; lo, hi = P[:, 0] - q, P[:, 2] + q
            for f in FAULTS:
                per = {r: {} for r in RULES}
                for i, (cc, a, L, off) in enumerate(place):
                    yy, l_, h_, mv = y[a:a + L], lo[a:a + L], hi[a:a + L], ~(sp[a:a + L] <= 0.5)
                    yd = yy.copy(); yd[off:off + FAULT_S] = dam[(f, i)]
                    for r in RULES:
                        g = mv if r == "moving only" else np.ones(L, bool)
                        if clean_alert_overlaps(((yy < l_) | (yy > h_)) & g, max(0, off - P_ON), off + FAULT_S):
                            dropped[r] += 1 / 3; per[r].setdefault(cc, []); continue
                        per[r].setdefault(cc, []).append(first_alert((((yd < l_) | (yd > h_)) & g)[off:off + FAULT_S]) is not None)
                for r in RULES:
                    for cc, v in per[r].items(): caught[(tg, f, r)].setdefault(cc, []).append(np.mean(v) if v else np.nan)

print("POST-HOC, NOT PRE-REGISTERED: monitor only while moving (stopped = speed <= 0.5 km/h), masked CNN, test cars, 45 s rule")
print(f"Test driving stopped: {stopped_h:.0f} of {total_h:.0f} h ({100*stopped_h/total_h:.0f}%) (engine-load rows)\n")
print("Alert events per driving hour on unmodified driving (mean of 3 seeds per car)")
for rule in RULES:
    v = np.array(list(rate[rule].values())); r = rate[rule]
    print(f"  {rule:12}: median {np.median(v):.3f}/h, mean {v.mean():.3f}, worst {v.max():.2f} (car {max(r, key=r.get)[1]}), above 0.1/h: {int(np.sum(v > 0.1))}/12, above 1/h: {int(np.sum(v > 1))}/12")
    print("     per car: " + " ".join(f"{c}:{x:.2f}" for (k, c), x in sorted(r.items(), key=lambda z: z[0][1])))
print("Check: the 'always' row must equal Phase 1 (median 0.107/h, mean 0.822, worst 7.18 car 11)")
off = open(f"{N}/reports/phase2_faults_original_plan.txt").read()
print(f"\nOfficial fault set, share caught (mean over cars; faults dropped because the undamaged copy already alerts: "
      f"always {dropped['always']:.0f}, moving only {dropped['moving only']:.0f})")
for tg, label in TG.items():
    print(f"===== {label}")
    for f in FAULTS:
        vals = [np.nanmean([np.nanmean(v) for v in caught[(tg, f, r)].values()]) * 100 for r in RULES]
        m = __import__("re").search(rf"{__import__('re').escape(name(f))}\s+\| masked CNN: caught\s+([\d.]+)%", off.split(f"===== {label}")[1].split("=====")[0])
        chk = "" if f[0] == "noise" else f"   (check: official {m.group(1) if m else '?'}%)"
        print(f"  {name(f):14} always {vals[0]:5.1f}%   moving only {vals[1]:5.1f}%{chk}")

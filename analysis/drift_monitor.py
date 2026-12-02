"""POST-HOC (not pre-registered): can a slow, persistent sensor error of 5-10% be caught by averaging the model's
error over LONGER stretches of driving instead of one 45 s window?

Why this idea (sources checked 1 Dec 2026): a mass-airflow sensor can drift by up to +/-5% over its service life
(US9670858); slow drift is detected by accumulating error over time (US11415438, "accumulated slow drift error").
Why it might work here: the Phase 2 diagnostics found the model's 3-minute average error moves by 0.29-0.43 (in units
of its own spread, after removing each car's average) while a 10% fault moves it by 0.18-0.32; averaging n independent
windows would shrink the first number by sqrt(n). The windows are NOT fully independent (error still correlated
0.12-0.23 after 120 s for load and airflow), so this script measures what actually happens.

Method (masked CNN, 3 seeds, pooled CQR ranges, everything from saved predictions; nothing trained):
  residual per second  r = (reading - middle guess) / (range width / 3.29)   (score of analysis/fault_metrics.py, signed)
  blocks               consecutive 180 s of the car's scored driving, in time order (the diagnostics' 3-minute unit)
  baseline             mean r over the car's first 10 blocks (30 min, mirroring the 30-min first-drive calibration)
  statistic            mean r over each NON-overlapping run of n blocks after the baseline, minus the baseline,
                       n in {1, 3, 10, 20, 40} (one check every 3 min .. every 2 h)
  alarm                each check with |statistic| above a threshold h counts as one alarm (fixed 1 Dec: an earlier
                       version counted only upward crossings, so a statistic stuck above h counted once)
  threshold            per reading, n and seed: the smallest h for which the median CALIBRATION car stays at or below
                       0.1 alarms per driving hour (the Phase 1 budget, set the same way on calibration cars)
  faults               the reading reads 5% or 10% too low or too high (Phase 2 sizes; clipped to physical limits)
                       from the end of the baseline to the end of the car's data (persistent, like real drift)
  reported             alarms per hour on unmodified test driving; share of test cars caught; median driving hours
                       from fault start to the first alarm (cars not caught are counted as not caught, not averaged)
Fair comparison: a car counts as caught only within the first HORIZON = 4 driving hours after the baseline (every
test car has at least that much), and the same is reported with NO fault, so catches can be read against chance alarms.
Limits: a fault already present during the baseline would be absorbed; detection is in hours, not seconds.
Usage (niriksha environment): python -B analysis/drift_monitor.py . > reports/drift_monitor.txt
"""
import sys, numpy as np
N = sys.argv[1]
BLOCK, BASE, NS, BUDGET, HORIZON = 180, 10, (1, 3, 10, 20, 40), 0.1, 4.0   # HORIZON: driving hours after the baseline
TG = {"eLoad": "Engine load", "tPos": "Throttle", "maf": "Airflow"}
LIM = {"eLoad": (0.0, 100.0), "tPos": (0.0, 100.0), "maf": (0.01, 655.0)}
FAULTS = (("low", 0.05), ("low", 0.10), ("high", 0.05), ("high", 0.10))
def cq(s): n = len(s); return np.quantile(s, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")

def blocks(y, mid, s):                       # per-block mean signed residual (time order given)
    r = (y - mid) / s; k = len(r) // BLOCK
    return r[:k * BLOCK].reshape(k, BLOCK).mean(1)

def stat_series(b, n):                       # mean of each NON-overlapping run of n blocks after the baseline, minus baseline
    post = b[BASE:]; m = len(post) // n      # one check per n blocks, so a persistently high statistic counts every time
    if m == 0: return np.array([])
    return post[:m * n].reshape(m, n).mean(1) - b[:BASE].mean()

def alarms(st, h):                           # number of checks above the threshold
    return int(np.sum(np.abs(st) > h))

def first_alarm(st, h):
    w = np.flatnonzero(np.abs(st) > h); return None if len(w) == 0 else int(w[0])

res = {}
for tg in TG:
    for s in (0, 1, 2):
        cal, test = {}, {}
        for k in range(4):
            d = np.load(f"{N}/results/fold{k}/mcnn_{tg}_W30_s{s}.npz")
            q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
            for part, store in (("cal", cal), ("test", test)):
                P, y, ix, c = d[part + "_p"], d[part + "_y"], d[part + "_idx"], d[part + "_car"]
                for cc in np.unique(c):
                    r = np.flatnonzero(c == cc); r = r[np.argsort(ix[r])]
                    store[(k, int(cc))] = (y[r].astype(float), P[r, 1], np.maximum((P[r, 2] - P[r, 0] + 2 * q) / 3.29, 1e-6))
        for n in NS:
            # threshold on calibration cars: smallest h with median car <= BUDGET alarms per hour
            sts = [stat_series(blocks(*v), n) for v in cal.values()]
            sts = [x for x in sts if len(x)]
            hours = [len(x) * n * BLOCK / 3600 for x in sts]
            grid = np.r_[0.0, np.unique(np.concatenate([np.abs(x) for x in sts]))]
            h = grid[-1]
            for g in grid:                   # ascending: first h meeting the budget for the median car
                if np.median([alarms(x, g) / hr for x, hr in zip(sts, hours)]) <= BUDGET: h = g; break
            row = {"h": h, "fa": [], "det": {f: [] for f in FAULTS + (("none", 0.0),)}}
            for key, (y, mid, sc) in test.items():
                st = stat_series(blocks(y, mid, sc), n)
                if not len(st): continue
                row["fa"].append((key[1], alarms(st, h) / (len(st) * n * BLOCK / 3600)))
                for f in FAULTS + (("none", 0.0),):   # fault from the end of the baseline onward; 'none' = no fault
                    yd = y.copy(); a = BASE * BLOCK
                    yd[a:] = np.clip(yd[a:] * (1 - f[1] if f[0] == "low" else 1 + f[1]), *LIM[tg])
                    t = first_alarm(stat_series(blocks(yd, mid, sc), n), h)
                    row["det"][f].append((key[1], None if t is None else (t + 1) * n * BLOCK / 3600))
            res[(tg, n, s)] = row

print("POST-HOC: long-window drift check (masked CNN, 3 seeds, test cars; threshold set on calibration cars)")
print(f"block {BLOCK} s, baseline {BASE} blocks ({BASE * BLOCK // 60} min), budget {BUDGET} alarms per hour for the median calibration car\n")
for tg, label in TG.items():
    print(f"===== {label}")
    for n in NS:
        rows = [res[(tg, n, s)] for s in (0, 1, 2)]
        fa = np.array([[v for c, v in r["fa"]] for r in rows])           # seeds x cars
        line = f"  window {n:2d} blocks ({n * 3:3d} min): threshold {np.mean([r['h'] for r in rows]):.3f}; " \
               f"alarms/h on unmodified test driving median {np.median(fa.mean(0)):.3f}, mean {fa.mean():.3f}"
        print(line)
        for f in (("none", 0.0),) + FAULTS:
            per_seed = [[t for c, t in r["det"][f]] for r in rows]
            hit = [[t is not None and t <= HORIZON for t in ps] for ps in per_seed]
            times = [t for ps in per_seed for t in ps if t is not None and t <= HORIZON]
            tag = "NO FAULT (chance alarm)" if f[0] == "none" else f"reads {f[1]*100:.0f}% too {f[0]:4}"
            print(f"      {tag:23}: alarm within {HORIZON:.0f} h on {np.mean(hit)*100:5.1f}% of test cars, "
                  f"median {np.median(times) if times else float('nan'):5.2f} h to first alarm")
    print()

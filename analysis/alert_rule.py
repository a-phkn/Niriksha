"""Alert rule (plan step 13), ISA-18.2-style: on-delay P (outside range P s in a row) and off-delay = P
(an episode ends only after P s back inside; deviations closer than that are merged; no re-alert before then).
mode 'select': rates on CALIBRATION cars, pooled CQR ranges (pre-registered), mean over 3 seeds per car.
mode 'test P': rates on TEST cars for pooled and per-car (first-drive) ranges."""
import sys, csv, numpy as np
from datetime import datetime
N = sys.argv[1]; R = N + "/results"; sys.path.insert(0, N + "/train"); import train as T
X, seg, car, warm, tune = T.load(); full = T.full_windows(seg, 30)
tt = np.concatenate([[datetime.fromisoformat(r["time"]).timestamp() for r in csv.DictReader(open(f"{N}/data_clean/car_{c}.csv"))] for c in sorted(np.unique(car))])
assert len(tt) == len(car)
def cq(s): n = len(s); return np.quantile(s, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")
def episodes(idx, out, P):
    n, last_end = 0, -np.inf
    brk = np.r_[0, np.flatnonzero((np.diff(idx) != 1) | (np.diff(seg[idx]) != 0)) + 1, len(idx)]
    for a, b in zip(brk[:-1], brk[1:]):
        o = out[a:b]; d = np.diff(np.r_[0, o.astype(int), 0]); st = np.flatnonzero(d == 1); en = np.flatnonzero(d == -1)
        for s_, e_ in zip(st, en):
            if e_ - s_ >= P:
                t_alert = tt[idx[a + s_ + P - 1]]; t_end = tt[idx[a + e_ - 1]]
                if t_alert - last_end >= P: n += 1
                last_end = max(last_end, t_end)
    return n
PCQ = {}
if len(sys.argv) > 3:
    for k in range(4):
        PCQ.update({(k, tg, c): v for tg, cars in np.load(f"{N}/analysis/out/percar_mcnn_f{k}.npy", allow_pickle=True).item().items() for c, v in cars.items()})
def rates(part, P, qmode):
    res = {}
    for k in range(4):
        for s in (0, 1, 2):
            for tg in ("eLoad", "tPos", "maf"):
                d = np.load(f"{R}/fold{k}/mcnn_{tg}_W30_s{s}.npz"); q_pool = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
                Pp, y, ix, c = d[part + "_p"], d[part + "_y"], d[part + "_idx"], d[part + "_car"]
                for cc in np.unique(c):
                    q = q_pool if qmode == "pool" else PCQ[(k, tg, int(cc))]["q"][s][1]
                    r = c == cc; o = np.argsort(ix[r]); out = ((y[r] < Pp[r, 0] - q) | (y[r] > Pp[r, 2] + q))[o]
                    key = (k, int(cc)); res.setdefault(key, np.zeros(3)); res[key][s] += episodes(ix[r][o], out, P)
    return {key: v.mean() / (np.sum((car == key[1]) & ~warm & full) / 3600) for key, v in res.items()}   # mean over seeds, per driving hour
if sys.argv[2] == "select":
    print("CALIBRATION cars, pooled ranges, on-delay = off-delay = P; alerts per driving hour (mean of 3 seeds per car)")
    for P in (5, 10, 15, 20, 30, 45, 60, 90):
        r = np.array(list(rates("cal", P, "pool").values()))
        print(f"  P={P:>2}s  median car {np.median(r):6.3f}  mean {r.mean():6.3f}  worst {r.max():6.2f}  cars above 0.1/h: {int(np.sum(r>0.1))}/{len(r)}  above 1/h: {int(np.sum(r>1))}/{len(r)}")
else:
    P = int(sys.argv[2])
    for qm in ("pool", "car"):
        r = rates("test", P, qm); v = np.array(list(r.values()))
        print(f"TEST cars, P={P}s, {qm} ranges: median {np.median(v):.3f}/h, mean {v.mean():.3f}, worst {v.max():.2f} (car {max(r, key=r.get)[1]}), above 0.1/h: {int(np.sum(v>0.1))}/12, above 1/h: {int(np.sum(v>1))}/12")
        print("   per car: " + " ".join(f"{c}:{x:.2f}" for (k, c), x in sorted(r.items(), key=lambda z: z[0][1])))

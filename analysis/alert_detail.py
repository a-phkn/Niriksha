"""Plan items owed: 'No persistence rule' ablation (P=1 vs P=45), alert rate by speed regime, and what triggered
the top alerts. Test cars, pre-registered (pooled) ranges, masked CNN. Rates: mean of 3 seeds; episode details: seed 0."""
import sys, numpy as np
sys.argv = [sys.argv[0], sys.argv[1], "x"]; exec(open(__import__("os").path.join(__import__("os").path.dirname(__file__), "alert_rule.py")).read().split('if sys.argv[2] == "select":')[0])
for P in (1, 45):
    v = np.array(list(rates("test", P, "pool").values())); print(f"P={P:>2}s: median {np.median(v):.3f}/h, mean {v.mean():.2f}, worst {v.max():.2f}")
BINS = [(-1, 0.5, "stopped"), (0.5, 10, "crawl"), (10, 40, "moderate"), (40, 999, "higher")]
eps = []; hrs = {b[2]: 0.0 for b in BINS}
for k in range(4):
    for tg in ("eLoad", "tPos", "maf"):
        d = np.load(f"{R}/fold{k}/mcnn_{tg}_W30_s0.npz"); q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
        Pp, y, ix, c, sp = d["test_p"], d["test_y"], d["test_idx"], d["test_car"], d["test_speed"]
        if tg == "eLoad":
            for a, b, nm in BINS: hrs[nm] += np.sum((sp > a) & (sp <= b)) / 3600
        o = np.argsort(ix); ix, y, c, sp = ix[o], y[o], c[o], sp[o]; lo, hi = Pp[o, 0] - q, Pp[o, 2] + q; med = Pp[o, 1]
        out = (y < lo) | (y > hi)
        for cc in np.unique(c):
            r = np.flatnonzero(c == cc); idx = ix[r]; last_end = -np.inf
            brk = np.r_[0, np.flatnonzero((np.diff(idx) != 1) | (np.diff(seg[idx]) != 0)) + 1, len(idx)]
            for a_, b_ in zip(brk[:-1], brk[1:]):
                dd = np.diff(np.r_[0, out[r[a_:b_]].astype(int), 0]); st = np.flatnonzero(dd == 1); en = np.flatnonzero(dd == -1)
                for s_, e_ in zip(st, en):
                    if e_ - s_ >= 45:
                        j0 = r[a_ + s_ + 44]; t_alert = tt[ix[j0]]; t_end = tt[ix[r[a_ + e_ - 1]]]
                        if t_alert - last_end >= 45:
                            seg_rows = r[a_ + s_: a_ + e_]
                            eps.append(dict(fold=k, car=int(cc), reading=tg, dur=int(e_ - s_), speed=float(sp[j0]),
                                            above=bool(y[j0] > hi[j0]), dev=float(np.max(np.maximum(lo[seg_rows] - y[seg_rows], y[seg_rows] - hi[seg_rows])))))
                        last_end = max(last_end, t_end)
print(f"\nseed 0, test cars: {len(eps)} alert episodes in {sum(hrs.values()):.0f} driving hours")
for key in ("reading", "car"):
    vals = sorted({e[key] for e in eps}); print(f"  by {key}: " + ", ".join(f"{v}: {sum(e[key]==v for e in eps)}" for v in vals))
print("  by speed when the alert fired (episodes / hours in that state): " + ", ".join(
    f"{nm}: {sum(a < e['speed'] <= b for e in eps)} / {hrs[nm]:.0f} h = {sum(a < e['speed'] <= b for e in eps)/hrs[nm]:.3f}/h" for a, b, nm in BINS))
print(f"  direction: above range {sum(e['above'] for e in eps)}, below {sum(not e['above'] for e in eps)}; duration median {np.median([e['dur'] for e in eps]):.0f} s, max {max(e['dur'] for e in eps)} s")
ex11 = [e for e in eps if e["car"] != 11]
print(f"  without car 11: {len(ex11)} episodes; by reading: " + ", ".join(f"{v}: {sum(e['reading']==v for e in ex11)}" for v in ("eLoad", "tPos", "maf")))
print("  top 5 by size of deviation:", [(e["car"], e["reading"], e["dur"], round(e["speed"]), round(e["dev"], 1), "above" if e["above"] else "below") for e in sorted(eps, key=lambda e: -e["dev"])[:5]])

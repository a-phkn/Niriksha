"""Niriksha Phase 1 item 10: alert messages filled with REAL model output (28 Oct 2026).
Source: test cars, masked temporal CNN seed 0, pre-registered (calibration-car) 90% ranges, alert rule on-delay =
off-delay = 45 s (fixed on calibration cars). Ranges are clipped to physical limits for display only (load and
throttle 0-100 %, airflow >= 0); every measured value lies inside those limits, so clipping cannot change an alert.
Confidence line: measured mean per-car coverage on unseen test cars, rounded down to "k in 10" (all readings: 8).
Example selection rule (fixed before looking at messages): for each reading, the episode with the median size of
deviation (typical); plus the single largest deviation overall; each with its "back to normal" message when the
reading returns inside its range within the same continuous stretch. Every episode is also fact-checked in all
three languages.
'Why' line (28 Oct 2026): at most one per alert, by the fixed rule in alerts.why_consistency, from measured facts only:
another monitored reading also outside its range at that second; or the car was stopped / at moderate speed, with car
counts from the test results (cars with at least one alert while stopped = k, at moderate speed = m, of n test cars),
computed for all 3 seeds and taken cautiously (smallest k, largest m); or all other monitored readings inside.
Usage: python -B alerts/fill_real.py  -> reports/alert_real_examples.txt"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], ROOT, "x"]; os.chdir(ROOT)
exec(open(os.path.join(ROOT, "analysis", "alert_rule.py")).read().split('if sys.argv[2] == "select":')[0])
sys.path.insert(0, os.path.join(ROOT, "alerts")); import alerts as A
P_ON = 45; LIM = {"eLoad": (0.0, 100.0), "tPos": (0.0, 100.0), "maf": (0.0, np.inf)}; COV = {"eLoad": 8, "tPos": 8, "maf": 8}
def state(v): return "stopped" if v <= 0.5 else "moderate" if 10 < v <= 40 else "other"
# car counts per seed: cars with >= 1 alert episode while stopped / at moderate speed
counts = []
for sd in (0, 1, 2):
    st_cars, mo_cars, all_cars = set(), set(), set()
    for k in range(4):
        for tg in ("eLoad", "tPos", "maf"):
            d = np.load(f"{R}/fold{k}/mcnn_{tg}_W30_s{sd}.npz"); q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
            o = np.argsort(d["test_idx"]); ix, y, c, sp = d["test_idx"][o], d["test_y"][o], d["test_car"][o], d["test_speed"][o]
            out = (y < np.clip(d["test_p"][o, 0] - q, *LIM[tg])) | (y > np.clip(d["test_p"][o, 2] + q, *LIM[tg])); all_cars |= set(map(int, np.unique(c)))
            for cc in np.unique(c):
                r = np.flatnonzero(c == cc); idx = ix[r]; last_end = -np.inf
                brk = np.r_[0, np.flatnonzero((np.diff(idx) != 1) | (np.diff(seg[idx]) != 0)) + 1, len(idx)]
                for a_, b_ in zip(brk[:-1], brk[1:]):
                    dd = np.diff(np.r_[0, out[r[a_:b_]].astype(int), 0])
                    for s_, e_ in zip(np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)):
                        if e_ - s_ < P_ON: continue
                        j0 = r[a_ + s_ + P_ON - 1]
                        if tt[ix[j0]] - last_end >= P_ON:
                            (st_cars if state(sp[j0]) == "stopped" else mo_cars if state(sp[j0]) == "moderate" else set()).add(int(cc))
                        last_end = max(last_end, tt[ix[r[a_ + e_ - 1]]])
    counts.append((len(st_cars), len(mo_cars), len(all_cars)))
WHY_K, WHY_M, WHY_N = min(c_[0] for c_ in counts), max(c_[1] for c_ in counts), counts[0][2]
assert all(c_[2] == WHY_N for c_ in counts)
# status of every monitored reading at every scored test second (seed 0, pre-registered ranges)
status = {}
for k in range(4):
    for tg in ("eLoad", "tPos", "maf"):
        d = np.load(f"{R}/fold{k}/mcnn_{tg}_W30_s0.npz"); q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
        lo_ = np.clip(d["test_p"][:, 0] - q, *LIM[tg]); hi_ = np.clip(d["test_p"][:, 2] + q, *LIM[tg]); o = np.argsort(d["test_idx"])
        status[(k, tg)] = (d["test_idx"][o], ((d["test_y"] >= lo_) & (d["test_y"] <= hi_))[o])
def others_at(k, tg, row):
    res = []
    for t2 in ("eLoad", "tPos", "maf"):
        if t2 == tg: continue
        ix2, ins = status[(k, t2)]; i = np.searchsorted(ix2, row)
        if i < len(ix2) and ix2[i] == row: res.append({"reading": t2, "inside": bool(ins[i])})
    return res
def add_why(ev, k, tg, row, v):
    oth = others_at(k, tg, row); ev.update(speed_kmh=round(float(v), 1), others=oth)
    if any(not o["inside"] for o in oth): ev.update(why="others_out", why_other=[o["reading"] for o in oth if not o["inside"]][0])
    elif state(v) == "stopped": ev.update(why="stopped", why_k=WHY_K, why_m=WHY_M, why_n=WHY_N)
    elif state(v) == "moderate": ev.update(why="moderate", why_m=WHY_M, why_n=WHY_N)
    elif oth: ev.update(why="others_in")
    return ev
eps = []
for k in range(4):
    for tg in ("eLoad", "tPos", "maf"):
        d = np.load(f"{R}/fold{k}/mcnn_{tg}_W30_s0.npz"); q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
        o = np.argsort(d["test_idx"]); ix, y, c, sp = d["test_idx"][o], d["test_y"][o], d["test_car"][o], d["test_speed"][o]
        lo = np.clip(d["test_p"][o, 0] - q, *LIM[tg]); hi = np.clip(d["test_p"][o, 2] + q, *LIM[tg]); out = (y < lo) | (y > hi)
        for cc in np.unique(c):
            r = np.flatnonzero(c == cc); idx = ix[r]; last_end = -np.inf
            brk = np.r_[0, np.flatnonzero((np.diff(idx) != 1) | (np.diff(seg[idx]) != 0)) + 1, len(idx)]
            for a_, b_ in zip(brk[:-1], brk[1:]):
                dd = np.diff(np.r_[0, out[r[a_:b_]].astype(int), 0]); st = np.flatnonzero(dd == 1); en = np.flatnonzero(dd == -1)
                for s_, e_ in zip(st, en):
                    if e_ - s_ < P_ON: continue
                    j0 = r[a_ + s_ + P_ON - 1]; t_alert = tt[ix[j0]]; t_end = tt[ix[r[a_ + e_ - 1]]]
                    if t_alert - last_end >= P_ON:
                        rows = r[a_ + s_: a_ + e_]
                        ev = {"reading": tg, "value": float(y[j0]), "low": float(lo[j0]), "high": float(hi[j0]), "duration_s": P_ON,
                              "cov_k": COV[tg], "cov_n": 10}
                        add_why(ev, k, tg, ix[j0], sp[j0])
                        rec = None
                        if a_ + e_ < b_:      # first second back inside, same continuous stretch
                            j1 = r[a_ + e_]; rec = {"reading": tg, "value": float(y[j1]), "low": float(lo[j1]), "high": float(hi[j1])}
                        eps.append({"fold": k, "car": int(cc), "speed_kmh": float(sp[j0]), "episode_s": int(e_ - s_),
                                    "dev": float(np.max(np.maximum(lo[rows] - y[rows], y[rows] - hi[rows]))), "alert": ev, "recovered": rec})
                    last_end = max(last_end, t_end)
# fact-check every episode in every language
n_msg, fails = 0, []
for e in eps:
    for kind in ("alert", "recovered"):
        ev = e[kind]
        if ev is None: continue
        for lang in ("en", "hi", "kn"):
            p = A.fact_check(kind, A.make(kind, ev, lang), ev, lang); n_msg += 1
            if p: fails.append((e["car"], e["alert"]["reading"], kind, lang, p))
# fixed selection rule
chosen = []
for tg in ("eLoad", "tPos", "maf"):
    g = sorted([e for e in eps if e["alert"]["reading"] == tg], key=lambda e: e["dev"])
    if g: chosen.append(("typical " + tg, g[(len(g) - 1) // 2]))
chosen.append(("largest deviation overall", max(eps, key=lambda e: e["dev"])))
L = ["NIRIKSHA ALERT MESSAGES FROM REAL MODEL OUTPUT (Phase 1 item 10, 28 Oct 2026)",
     "Test cars, masked temporal CNN seed 0, pre-registered ranges, 45 s on-delay/off-delay. No fault is recorded in this",
     "data, so these alerts have no known cause; the messages say so. Hindi and Kannada: original alert wording reviewed",
     "(27 Oct); 'desc', 'recovered' and 'confidence' lines still need native-speaker review (Kannada) / (Hindi: confidence only).",
     "", f"Episodes: {len(eps)}; with a 'back to normal' message in the same stretch: {sum(e['recovered'] is not None for e in eps)}",
     f"'Why' car counts (cautious over 3 seeds; per seed stopped/moderate/total = {counts}): alerts while stopped on {WHY_K} of {WHY_N} test cars, at moderate speed on {WHY_M} of {WHY_N}",
     "'Why' lines used: " + ", ".join(f"{w}: {sum(e['alert'].get('why') == w for e in eps)}" for w in ("others_out", "stopped", "moderate", "others_in")) + f", none: {sum('why' not in e['alert'] for e in eps)}",
     f"Fact-check over every message of every episode in 3 languages: {n_msg - len(fails)} of {n_msg} pass" + ("" if not fails else f"; FAILURES: {fails[:5]}"), ""]
for why, e in chosen:
    L.append(f"=== {why}: fold {e['fold']}, car {e['car']}, {e['speed_kmh']:.0f} km/h at alert, episode {e['episode_s']} s, largest deviation {e['dev']:.1f}")
    for kind in ("alert", "recovered"):
        ev = e[kind]
        if ev is None: L.append("  (reading did not return inside its range before the stretch ended: no 'back to normal' message)"); continue
        L.append(f"  [{kind}] evidence: " + json.dumps({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in ev.items()}))
        for lang in ("en", "hi", "kn"):
            m = A.make(kind, ev, lang); p = A.fact_check(kind, m, ev, lang)
            L += [f"    [{lang}] {m}", f"         fact-check: {'PASS' if not p else 'FAIL ' + str(p)}"]
    L.append("")
open(os.path.join(ROOT, "reports", "alert_real_examples.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[:8]))

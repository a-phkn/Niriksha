"""Planned item "whether the alert names the right reading" (team brief, What we measure > Secondary: injected faults;
listed as "Still open" in the Changes to the fault plan table). Masked CNN only: it is the system, and it is the only
model whose saved weights let us re-run it on damaged inputs (XGBoost and linear models saved predictions only).

Why the models must be re-run: a damaged reading is an INPUT to the other readings' predictions. In the masked model
(HIDE in train/train.py) load and airflow are hidden together, so:
  damaged load     -> changes the throttle prediction
  damaged airflow  -> changes the throttle prediction
  damaged throttle -> changes the load and airflow predictions
A damaged reading can therefore set off an alert on a reading that is fine (the wrong reading named).

Everything else is unchanged from analysis/fault_original_plan.py (the official secondary fault plan): the 12 fault
types and sizes, the same placements (seed 0, same draw order), clipping to physical limits, pooled CQR ranges,
the 45 s rule, and its rule for dropped and caught faults. Noise faults use their own generator here (seed 1, drawn
per placement), so noise rows are not draw-for-draw the official ones; the check below therefore uses the other 11.

For each fault on reading X (per seed; counts averaged over the 3 seeds):
  right only   = X alerts in the fault window; no other monitored reading newly alerts
  right + other= X alerts; another monitored reading also newly alerts
  wrong only   = X does not alert; another reading newly alerts (the alert names the wrong reading)
  no alert     = nothing alerts
"Newly alerts" = an alert run (>= 45 s outside) starts inside the fault window on the damaged run, and the undamaged
run of that reading has no alert overlapping the window. Faults dropped by the official rule (undamaged X already
alerts) are dropped here too.
Checks: (1) re-predicted clean test rows match the saved predictions; (2) the CNN share caught on X reproduces
reports/phase2_faults_original_plan.txt for the 11 non-noise fault types.
Reads results/ only; writes nothing. Run in the niriksha environment (PyTorch):
  python -B analysis/names_right_reading.py . > reports/names_right_reading.txt
"""
import os, re, sys, numpy as np, torch
N = sys.argv[1]; DEV = "mps" if torch.backends.mps.is_available() else "cpu"
sys.path.insert(0, N + "/train"); import train as T
X, seg, car, warm, tune = T.load()

# ---- unchanged from analysis/fault_injection.py and analysis/fault_original_plan.py
P_ON, FAULT_S, MIN_STRETCH, MAX_PER_CAR = 45, 120, 180, 20
TG = {"eLoad": "Engine load", "tPos": "Throttle", "maf": "Airflow"}
LIMITS = {"eLoad": (0.0, 100.0), "tPos": (0.0, 100.0), "maf": (0.01, 655.0)}
FAULTS = [("bias", 1.0), ("bias", -1.0), ("drift", 2.0), ("drift", -2.0), ("noise", 2.0), ("stuck", None),
          ("spike", 2.0), ("spike", -2.0), ("bias", 0.5), ("bias", -0.5), ("drift", 0.5), ("drift", -0.5)]
nrng = np.random.default_rng(1)
def cq(s): n = len(s); return np.quantile(s, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")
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

# ---- the masked model's scoring path, rebuilt from train.py masked() (checked against saved predictions below)
nS = len(T.SIG); c = {s: T.SIG.index(s) for s in T.SIG}; OFF = torch.arange(-29, 1)
AFFECTS = {"eLoad": ["tPos"], "maf": ["tPos"], "tPos": ["eLoad", "maf"]}
def hide_for(t, n):
    H = np.zeros((n, nS), bool)
    if t == "tPos": H[:, c["tPos"]] = True
    else: H[:, c["eLoad"]] = True; H[:, c["maf"]] = True
    return H
def predict(net, F, rows, t):
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 4096):
            b = rows[i:i + 4096]; xb = F[torch.from_numpy(b)[:, None] + OFF].to(DEV)
            m = torch.from_numpy(hide_for(t, len(b))).to(DEV)[:, None, :]
            xb = torch.cat([xb[..., :nS].masked_fill(m, 0.0), torch.where(m, torch.ones_like(xb[..., nS:]), xb[..., nS:])], 2)
            out.append(net(xb).view(-1, 3, 3)[:, T.TG.index(t), :].cpu().numpy())
    return np.sort(np.concatenate(out), 1)

KINDS = ("right only", "right + other", "wrong only", "no alert")
counts = {(tg, f): {k: 0.0 for k in KINDS} for tg in TG for f in FAULTS}
caught = {(tg, f): {} for tg in TG for f in FAULTS}          # per car: list of per-seed shares (official 'caught')
skipped_y, overlaps, max_diff = 0, 0, 0.0
rng = np.random.default_rng(0)
for tg in TG:
    for fold in range(4):
        trc, _, _ = T.fold_cars(fold)
        sd = float(np.nanstd(X[np.isin(car, trc) & ~warm, T.SIG.index(tg)]))
        Z, MU, SD = T.per_car_scale(X, car, warm, trc); miss = np.isnan(Z)
        F0 = torch.from_numpy(np.concatenate([np.where(miss, 0.0, Z), miss], 1).astype(np.float32))
        ref = {t: np.load(f"{N}/results/fold{fold}/mcnn_{t}_W30_s0.npz") for t in TG}
        o = np.argsort(ref[tg]["test_idx"]); ix = ref[tg]["test_idx"][o]; cars_f = ref[tg]["test_car"][o]
        place = []
        for cc in np.unique(cars_f):
            st = [(a, L) for a, L in stretches(ix) if cars_f[a] == cc and L >= MIN_STRETCH]
            pick = rng.choice(len(st), size=min(MAX_PER_CAR, len(st)), replace=False)
            for p in sorted(pick):
                a, L = st[p]; place.append((int(cc), a, L, int(rng.integers(0, L - FAULT_S + 1))))
        fault_rows = [set(ix[a + off: a + off + FAULT_S]) for cc, a, L, off in place]
        for i, (cc, a, L, off) in enumerate(place):       # does any window of this fault reach another fault's rows?
            reach = set(range(ix[a + off] - 29, ix[a + off + FAULT_S - 1] + 1))
            overlaps += sum(1 for j, fr in enumerate(fault_rows) if j != i and reach & fr)
        for s in (0, 1, 2):
            ck = torch.load(f"{N}/results/fold{fold}/mcnn_W30_s{s}.pt", map_location="cpu")
            net = T.build("cnn", ck["C"], ck["nout"]); net.load_state_dict(ck["state"]); net.to(DEV).eval()
            sv = {}
            for t in TG:                                    # saved predictions (real units) and pooled CQR, per reading
                d = np.load(f"{N}/results/fold{fold}/mcnn_{t}_W30_s{s}.npz"); ot = np.argsort(d["test_idx"])
                q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
                sv[t] = dict(ix=d["test_idx"][ot], P=d["test_p"][ot], y=d["test_y"][ot], q=q)
                rows = sv[t]["ix"][:4096]; k = T.SIG.index(t)          # check (1)
                Pn = predict(net, F0, rows, t) * SD[rows, k, None] + MU[rows, k, None]
                max_diff = max(max_diff, float(np.abs(Pn - sv[t]["P"][:4096]).max()))
            x = sv[tg]; assert np.array_equal(x["ix"], ix), "rows differ"; lo, hi = x["P"][:, 0] - x["q"], x["P"][:, 2] + x["q"]; kx = T.SIG.index(tg)
            per_car = {}
            for f in FAULTS:
                F = F0.clone(); res = []
                for cc, a, L, off in place:                 # damage all placements of this fault type at once
                    s0 = a + off; yd = apply_sd(x["y"][s0:s0 + FAULT_S], f[0], f[1], sd, LIMITS[tg])
                    g = ix[s0:s0 + FAULT_S]
                    F[torch.from_numpy(g), kx] = torch.from_numpy(((yd - MU[g, kx]) / SD[g, kx]).astype(np.float32))
                    res.append(yd)
                newY = {}
                for t in AFFECTS[tg]:                       # re-predict the readings this damage can move
                    y_ = sv[t]; pos = np.searchsorted(y_["ix"], ix); ok = (pos < len(y_["ix"])) & (y_["ix"][np.minimum(pos, len(y_["ix"]) - 1)] == ix)
                    want = [(i, a, L, off) for i, (cc, a, L, off) in enumerate(place) if ok[a:a + L].all()]
                    if not want: continue
                    rows = np.concatenate([ix[a + off: a + off + FAULT_S] for i, a, L, off in want]); k = T.SIG.index(t)
                    Pd = predict(net, F, rows, t) * SD[rows, k, None] + MU[rows, k, None]
                    for j, (i, a, L, off) in enumerate(want):
                        p = pos[a:a + L]; yy = y_["y"][p]
                        lo_c, hi_c = y_["P"][p, 0] - y_["q"], y_["P"][p, 2] + y_["q"]
                        out_c = (yy < lo_c) | (yy > hi_c)
                        if clean_alert_overlaps(out_c, max(0, off - P_ON), off + FAULT_S): newY.setdefault(i, False); continue
                        pd = Pd[j * FAULT_S:(j + 1) * FAULT_S]; yw = yy[off:off + FAULT_S]
                        out_d = (yw < pd[:, 0] - y_["q"]) | (yw > pd[:, 2] + y_["q"])
                        newY[i] = newY.get(i, False) or first_alert(out_d) is not None
                    if f == FAULTS[0] and s == 0:
                        skipped_y += sum(1 for i in range(len(place)) if not ok[place[i][1]:place[i][1] + place[i][2]].all())
                for i, ((cc, a, L, off), yd) in enumerate(zip(place, res)):
                    yy, l_, h_ = x["y"][a:a + L], lo[a:a + L], hi[a:a + L]
                    if clean_alert_overlaps((yy < l_) | (yy > h_), max(0, off - P_ON), off + FAULT_S):
                        per_car.setdefault((f, cc), []); continue          # dropped, as in the official plan
                    hitX = first_alert(((yd < l_[off:off + FAULT_S]) | (yd > h_[off:off + FAULT_S]))) is not None
                    hitY = newY.get(i, False)
                    kind = KINDS[0] if hitX and not hitY else KINDS[1] if hitX else KINDS[2] if hitY else KINDS[3]
                    counts[(tg, f)][kind] += 1 / 3
                    per_car.setdefault((f, cc), []).append(hitX)
            for (f, cc), v in per_car.items():
                caught[(tg, f)].setdefault(cc, []).append(np.mean(v) if v else np.nan)

print("PLANNED ITEM: does the alert name the right reading? Masked CNN, test cars, official fault set, pooled ranges, 45 s rule")
print(f"Check 1: largest gap between re-predicted and saved clean predictions: {max_diff:.5f} (real units)")
print(f"Fault windows whose 30 s input history reaches another fault's rows: {overlaps}; "
      f"fault placements where another reading was not checked (missing on those rows): {skipped_y}")
off_rep = open(f"{N}/reports/phase2_faults_original_plan.txt").read()
print("Check 2: CNN share caught on the damaged reading vs reports/phase2_faults_original_plan.txt (noise excluded)")
for tg, label in TG.items():
    blk = off_rep.split(f"===== {label}")[1].split("=====")[0]
    for f in FAULTS:
        if f[0] == "noise": continue
        m = re.search(rf"{re.escape(name(f))}\s+\| masked CNN: caught\s+([\d.]+)%", blk)
        mine = np.nanmean([np.nanmean(v) for v in caught[(tg, f)].values()]) * 100
        print(f"  {label:11} {name(f):14} here {mine:5.1f}%  official {m.group(1) if m else '?':>5}%")
print("\nOutcome per fault (counts averaged over 3 seeds; dropped faults excluded)")
for tg, label in TG.items():
    tot = {k: sum(counts[(tg, f)][k] for f in FAULTS) for k in KINDS}; alerted = tot[KINDS[0]] + tot[KINDS[1]] + tot[KINDS[2]]
    print(f"===== {label} (damage can move: {', '.join(TG[t] for t in AFFECTS[tg])})")
    for f in FAULTS:
        print(f"  {name(f):14} " + "  ".join(f"{k}: {counts[(tg, f)][k]:6.1f}" for k in KINDS))
    print(f"  {'all 12 types':14} " + "  ".join(f"{k}: {tot[k]:6.1f}" for k in KINDS))
    if alerted:
        print(f"  of faults that raised any alert: right reading named {100*(tot[KINDS[0]]+tot[KINDS[1]])/alerted:.1f}% "
              f"(alone {100*tot[KINDS[0]]/alerted:.1f}%), wrong reading only {100*tot[KINDS[2]]/alerted:.1f}%")

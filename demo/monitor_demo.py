"""Niriksha end-to-end demo: one unseen test car, one continuous drive, the whole system running.

  raw OBD readings -> per-car scaling (first 30 min) -> trained masked temporal CNN (saved weights, no training)
  -> predicted value + 90% range for engine load, throttle, airflow -> calibrated range (pooled CQR, as Phase 1)
  -> 45 s alert rule (on-delay = off-delay = 45 s) -> fact-checked messages in English, Hindi, Kannada -> plot

Optional --fault injects one sensor fault from the official fault set (bias / drift / stuck, sized in SD of the
reading on the fold's training cars, as analysis/fault_original_plan.py) for 120 s, starting 120 s into the drive.
The damaged reading is fed to the model as a real faulty sensor would be, so its effect on the OTHER readings'
predictions is included (the damaged reading's own prediction cannot change: it is hidden when it is checked).
Check printed at the start: with no fault, the predictions must equal the saved test predictions.
Nothing is trained or written except the figure. Run with the base Anaconda Python (PyTorch + matplotlib):
  /opt/anaconda3/bin/python -B demo/monitor_demo.py --fold 0 --car 43
  /opt/anaconda3/bin/python -B demo/monitor_demo.py --fold 0 --car 43 --fault tPos:bias:-1
"""
import argparse, os, sys, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train")); sys.path.insert(0, os.path.join(ROOT, "alerts"))
import train as T, alerts as A

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, required=True); ap.add_argument("--car", type=int, required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--drive", type=int, default=0, help="0 = longest drive")
ap.add_argument("--fault", default=None, help="reading:kind:size, e.g. tPos:bias:-1, maf:drift:2, eLoad:stuck:0")
ap.add_argument("--export", action="store_true", help="also save the first --plot-seconds of the run for the dashboard (dashboard/data/)")
ap.add_argument("--plot-seconds", type=int, default=900, help="the plot shows the first N seconds of the drive (default 15 min); all alerts are still printed")
a = ap.parse_args()
P_ON, FAULT_S, FAULT_AT = 45, 120, 120                     # Phase 1 rule; official fault length; fault start (s)
LIM = {"eLoad": (0.0, 100.0), "tPos": (0.0, 100.0), "maf": (0.0, np.inf)}   # display clipping, as alerts/fill_real.py
FLIM = {"eLoad": (0.0, 100.0), "tPos": (0.0, 100.0), "maf": (0.01, 655.0)}  # fault clipping, as fault_original_plan.py
NAMES = {"eLoad": "Engine load (%)", "tPos": "Throttle (%)", "maf": "Airflow (g/s)"}
def cq(s): n = len(s); return np.quantile(s, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")

# ---- data, scaling and model exactly as in training
X, seg, car, warm, tune = T.load(); trc, calc, tec = T.fold_cars(a.fold)
if a.car not in tec: sys.exit(f"car {a.car} is not a test car of fold {a.fold}; its test cars are {tec}")
Z, MU, SD = T.per_car_scale(X, car, warm, trc); miss = np.isnan(Z); nS = len(T.SIG)
F = torch.from_numpy(np.concatenate([np.where(miss, 0.0, Z), miss], 1).astype(np.float32))
ck = torch.load(os.path.join(ROOT, "results", f"fold{a.fold}", f"mcnn_W30_s{a.seed}.pt"), map_location="cpu")
net = T.build("cnn", ck["C"], ck["nout"]); net.load_state_dict(ck["state"]); net.eval()
OFF = torch.arange(-29, 1)
def predict(Fx, rows, t):
    H = np.zeros((len(rows), nS), bool)
    if t == "tPos": H[:, T.SIG.index("tPos")] = True
    else: H[:, T.SIG.index("eLoad")] = True; H[:, T.SIG.index("maf")] = True
    with torch.no_grad():
        xb = Fx[torch.from_numpy(rows)[:, None] + OFF]; m = torch.from_numpy(H)[:, None, :]
        xb = torch.cat([xb[..., :nS].masked_fill(m, 0.0), torch.where(m, torch.ones_like(xb[..., nS:]), xb[..., nS:])], 2)
        p = np.sort(net(xb).view(-1, 3, 3)[:, T.TG.index(t), :].numpy(), 1)
    k = T.SIG.index(t); return p * SD[rows, k, None] + MU[rows, k, None]

# ---- saved test rows of this car, its drives, and the calibrated range per reading
sv = {}
for t in T.TG:
    d = np.load(os.path.join(ROOT, "results", f"fold{a.fold}", f"mcnn_{t}_W30_s{a.seed}.npz"))
    r = d["test_car"] == a.car
    if r.any():
        o = np.argsort(d["test_idx"][r])
        sv[t] = dict(ix=d["test_idx"][r][o], P=d["test_p"][r][o], q=cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2])))
ix = sv["eLoad"]["ix"]
brk = np.r_[0, np.flatnonzero((np.diff(ix) != 1) | (np.diff(seg[ix]) != 0)) + 1, len(ix)]
drives = sorted([(b - a_, a_) for a_, b in zip(brk[:-1], brk[1:])], reverse=True)
L, s0 = drives[a.drive]; rows = ix[s0:s0 + L]
readings = [t for t in T.TG if t in sv and np.isin(rows, sv[t]["ix"]).all()]
print(f"Niriksha demo: fold {a.fold}, test car {a.car} (never seen in training), drive {a.drive}: {L} s continuous, "
      f"monitored: {', '.join(NAMES[t] for t in readings)}")
gap = max(float(np.abs(predict(F, rows, t) - sv[t]["P"][np.searchsorted(sv[t]["ix"], rows)]).max()) for t in readings)
print(f"Check: re-run model vs saved test predictions, largest gap {gap:.5f} (must be ~0)")

# ---- optional injected fault
Fd, Xd, fwin = F.clone(), X.copy(), None
if a.fault:
    ft, kind, size = a.fault.split(":"); size = float(size)
    if ft not in readings: sys.exit(f"{ft} is not monitored on this car")
    if L < FAULT_AT + FAULT_S: sys.exit("drive too short for a fault; pick another --drive")
    sd = float(np.nanstd(X[np.isin(car, trc) & ~warm, T.SIG.index(ft)])); k = T.SIG.index(ft)
    g = rows[FAULT_AT:FAULT_AT + FAULT_S]; y = X[g, k].astype(float); n = len(y)
    z = (y + size * sd if kind == "bias" else y + size * sd * np.arange(1, n + 1) / n if kind == "drift"
         else np.full(n, y[0]) if kind == "stuck" else None)
    if z is None: sys.exit("fault kind must be bias, drift or stuck")
    Xd[g, k] = np.clip(z, *FLIM[ft]); Fd[torch.from_numpy(g), k] = torch.from_numpy(((Xd[g, k] - MU[g, k]) / SD[g, k]).astype(np.float32))
    fwin = (FAULT_AT, FAULT_AT + FAULT_S)
    print(f"Injected fault: {NAMES[ft]} {kind} {size:+g} SD (SD = {sd:.2f}) for {FAULT_S} s from second {FAULT_AT}")

# ---- run the monitor
res, msgs = {}, []
for t in readings:
    k = T.SIG.index(t); P = predict(Fd, rows, t); q = sv[t]["q"]
    lo, hi = np.clip(P[:, 0] - q, *LIM[t]), np.clip(P[:, 2] + q, *LIM[t]); y = Xd[rows, k]
    out = (y < lo) | (y > hi); res[t] = dict(y=y, lo=lo, hi=hi, mid=P[:, 1], alerts=[])
    run, last_end, i = 0, -np.inf, 0
    while i < L:                                     # 45 s on-delay; episode ends after 45 s back inside (off-delay)
        if out[i]:
            j = i
            while j < L and out[j]: j += 1
            if j - i >= P_ON and (i + P_ON - 1) - last_end >= P_ON:
                at = i + P_ON - 1; res[t]["alerts"].append(at)
                ev = {"reading": t, "value": float(y[at]), "low": float(lo[at]), "high": float(hi[at]), "duration_s": P_ON, "cov_k": 8, "cov_n": 10}
                msgs.append((at, t, ev))
            if j - i >= P_ON: last_end = j - 1
            i = j
        else: i += 1
print(f"\nAlerts on this drive: {len(msgs)}")
for at, t, ev in sorted(msgs, key=lambda m: m[0]):
    print(f"--- second {at}: {NAMES[t]}")
    for lang in ("en", "hi", "kn"):
        m = A.make("alert", ev, lang); p = A.fact_check("alert", m, ev, lang)
        print(f"  [{lang}] {m}\n       fact-check: {'PASS' if not p else 'FAIL ' + str(p)}")
if fwin:
    named = [t for at, t, ev in msgs if fwin[0] <= at < fwin[1]]
    print(f"\nFault window {fwin[0]}-{fwin[1]} s: alerts on {', '.join(NAMES[t] for t in named) if named else 'nothing (fault not caught)'}")

# ---- optional export for the dashboard (same numbers as the figure and printed alerts; nothing new is computed)
if a.export:
    import json
    W = int(min(L, a.plot_seconds)); r2 = lambda v: [None if not np.isfinite(x) else round(float(x), 2) for x in v[:W]]
    name = "normal" if not a.fault else a.fault.replace(":", "_")
    out = dict(car=a.car, fold=a.fold, seed=a.seed, fault=a.fault, fault_window=None if fwin is None else [int(x) for x in fwin], seconds=W, total_seconds=int(L),
               speed=r2(X[rows, T.SIG.index("speed")]), rpm=r2(X[rows, T.SIG.index("rpm")]),
               readings={t: dict(name=NAMES[t], y=r2(res[t]["y"]), lo=r2(res[t]["lo"]), hi=r2(res[t]["hi"]),
                                 mid=r2(res[t]["mid"]), alerts=[int(x) for x in res[t]["alerts"] if x < W]) for t in readings},
               messages=[dict(at=int(at), reading=t, **{lang: A.make("alert", ev, lang) for lang in ("en", "hi", "kn")},
                              check=all(not A.fact_check("alert", A.make("alert", ev, lang), ev, lang) for lang in ("en", "hi", "kn")))
                         for at, t, ev in sorted(msgs, key=lambda m: m[0]) if at < W])
    d = os.path.join(ROOT, "dashboard", "data"); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"car{a.car}_{name}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    # all.js bundles every exported scenario, keyed by car and scenario, so the page also works when opened straight from disk
    import glob
    allsc = {os.path.basename(f)[:-5]: json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(d, "car*.json")))}
    open(os.path.join(d, "all.js"), "w", encoding="utf-8").write("window.NIRIKSHA = %s;\n" % json.dumps(allsc, ensure_ascii=False))
    print(f"Dashboard data: {path} (all.js now holds {len(allsc)} scenarios: {', '.join(allsc)})")

# ---- figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(len(readings), 1, figsize=(11, 2.6 * len(readings)), sharex=True, squeeze=False)
W = min(L, a.plot_seconds); tsec = np.arange(W)      # the whole drive can be hours; the plot zooms on its start (the fault is at 120 s)
for ax, t in zip(axs[:, 0], readings):
    r = res[t]
    ax.fill_between(tsec, r["lo"][:W], r["hi"][:W], color="#9ecae1", alpha=0.6, label="calibrated 90% range")
    ax.plot(tsec, r["mid"][:W], color="#3182bd", lw=0.8, label="model's middle guess")
    ax.plot(tsec, r["y"][:W], color="black", lw=0.8, label="measured" + (" (with injected fault)" if a.fault and t == a.fault.split(":")[0] else ""))
    if fwin: ax.axvspan(*fwin, color="#fcbba1", alpha=0.5, label="fault window")
    for at in [x for x in r["alerts"] if x < W]: ax.axvline(at, color="#de2d26", lw=1.5)
    ax.set_ylabel(NAMES[t]); ax.grid(alpha=0.3)
axs[0, 0].legend(loc="upper right", fontsize=8, ncol=2)
axs[-1, 0].set_xlabel(f"seconds into the drive, first {W} s shown (red lines = alerts)")
axs[0, 0].set_title(f"Niriksha monitor on unseen car {a.car} (fold {a.fold}, masked CNN seed {a.seed})" + (f", fault {a.fault}" if a.fault else ""))
os.makedirs(os.path.join(ROOT, "reports", "figures"), exist_ok=True)
path = os.path.join(ROOT, "reports", "figures", f"demo_fold{a.fold}_car{a.car}" + (f"_{a.fault.replace(':', '_')}" if a.fault else "") + ".png")
fig.tight_layout(); fig.savefig(path, dpi=150); print(f"\nFigure: {path}")

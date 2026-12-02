"""Niriksha main training script (extended Phase 1 item 5; reused in Phase 2).
Stages:
  prep                      -> train/cache/all.npz  (all 12 clean cars, time order, warm-up flags)
  masked --model cnn|gru    -> MAIN MODEL: one masked model per fold predicting load, throttle and airflow
                               (frozen steps 5-6; also writes the "fewer readings" predictions)
  dl     --model cnn|gru    -> one model per reading (the "separate models" arm of H3)
  linear                    -> linear quantile model (pinball loss) + ridge point model
  (XGBoost: train/xgb_train.py imports this file's data functions; run it in the niriksha-xgb environment)
Common: --fold K --target eLoad|maf|tPos --seed S --window W (W=1 = no-history ablation) --device cpu|mps
Rules (see team brief): per-car scaling from each car's first 30 min (warm-up, never scored);
tuning slice = last 20% (time) of each training car; load and airflow hidden together;
early stopping: patience 3 epochs on tuning-slice pinball loss, cap 100 (raised from 30 on 27 Oct 2026,
stated deviation), best weights kept (Prechelt 1998). Every model is scored on the same rows: rows with
EVAL_W = 30 s of history, also for the no-history ablation.
"""
import argparse, csv, json, os, platform, time, warnings
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN, CACHE = os.path.join(ROOT, "data_clean"), os.path.join(ROOT, "train", "cache")
SIG = ["rpm", "eLoad", "tPos", "speed", "maf"]
HIDE = {"eLoad": ["eLoad", "maf"], "maf": ["eLoad", "maf"], "tPos": ["tPos"]}
Q = [0.05, 0.5, 0.95]
WARMUP_S, TUNE_FRAC, PATIENCE, MAX_EPOCHS, BATCH = 1800, 0.2, 3, 100, 512
EVAL_W = 30                       # rows scored = rows with 30 s of history, for every model and window
TG = ["eLoad", "tPos", "maf"]     # readings the masked model predicts
P_DROP = 0.25                     # masked model: chance of also removing the other optional reading (our choice)

def prep():
    os.makedirs(CACHE, exist_ok=True)
    folds = json.load(open(os.path.join(CLEAN, "folds.json")))
    cars = sorted({c for f in folds["folds"] for k in ("test", "calibration", "train") for c in f[k]})
    X, seg, car, warm, tune = [], [], [], [], []
    g = 0
    for c in cars:
        rows = list(csv.DictReader(open(os.path.join(CLEAN, f"car_{c}.csv"))))
        segs = sorted({int(r["segment"]) for r in rows}); cut = segs[int(len(segs) * (1 - TUNE_FRAC))]
        for i, r in enumerate(rows):
            X.append([float(r[s]) if r[s] != "" else np.nan for s in SIG])
            s = int(r["segment"]); seg.append(g + s); car.append(c)
            warm.append(i < WARMUP_S); tune.append(s >= cut)
        g += max(segs) + 1
    np.savez(os.path.join(CACHE, "all.npz"), X=np.array(X, np.float32), seg=np.array(seg), car=np.array(car),
             warm=np.array(warm), tune=np.array(tune))
    print("prep rows", len(X), "cars", cars)

def load():
    d = np.load(os.path.join(CACHE, "all.npz"))
    return d["X"], d["seg"], d["car"], d["warm"], d["tune"]

def fold_cars(k):
    f = json.load(open(os.path.join(CLEAN, "folds.json")))["folds"][k]
    return f["train"], f["calibration"], f["test"]

def full_windows(seg, W):
    start = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
    pos = np.arange(len(seg)) - np.repeat(start, np.diff(np.r_[start, len(seg)]))
    return pos >= W - 1

def per_car_scale(X, car, warm, train_cars):
    """Per-car scaling from each car's warm-up; signals missing in a warm-up fall back to training-car values."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tr = np.isin(car, train_cars); pmu, psd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0)
        Z = np.full_like(X, np.nan); MU = np.zeros_like(X); SD = np.ones_like(X)
        for c in np.unique(car):
            r = car == c; mu, sd = np.nanmean(X[r & warm], 0), np.nanstd(X[r & warm], 0)
            bad = ~np.isfinite(sd) | (sd < 1e-6)
            mu = np.where(np.isfinite(mu) & ~bad, mu, pmu); sd = np.where(bad, psd, sd)
            sd = np.where(~np.isfinite(sd) | (sd < 1e-6), 1.0, sd)
            Z[r] = (X[r] - mu) / sd; MU[r] = mu; SD[r] = sd
    return Z, MU, SD

def inputs(Z, target):
    miss = np.isnan(Z)
    for h in HIDE[target]:
        miss[:, SIG.index(h)] = True
    return np.concatenate([np.where(miss, 0.0, Z), miss], 1).astype(np.float32)

def setup(a):
    X, seg, car, warm, tune = load(); trc, calc, tec = fold_cars(a.fold)
    ti = SIG.index(a.target); ok = ~np.isnan(X[:, ti]) & full_windows(seg, max(a.window, EVAL_W))
    idx = {"train": np.flatnonzero(ok & np.isin(car, trc) & ~tune)[::a.stride],
           "tune": np.flatnonzero(ok & np.isin(car, trc) & tune),
           "cal": np.flatnonzero(ok & np.isin(car, calc) & ~warm),
           "test": np.flatnonzero(ok & np.isin(car, tec) & ~warm)}
    Z, MU, SD = per_car_scale(X, car, warm, trc)
    return X, car, ti, idx, inputs(Z, a.target), np.nan_to_num(Z[:, ti]).astype(np.float32), MU[:, ti], SD[:, ti], (trc, calc, tec)

def env(a):
    v = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__}
    try:
        import torch; v["torch"] = torch.__version__
    except ImportError:
        pass
    return v

def save(a, name, X, car, ti, idx, preds, MU, SD, info):
    """Predictions in real units for calibration and test cars, plus raw (pre-calibration) metrics."""
    out = os.path.join(ROOT, a.out, f"fold{a.fold}"); os.makedirs(out, exist_ok=True)
    tag = f"{name}_{a.target}_W{a.window}_s{a.seed}"
    arrays, metrics = {}, {}
    for part in ("cal", "test"):
        ix = idx[part]; P = preds[part] * SD[ix, None] + MU[ix, None]
        y = X[ix, ti]; sp = X[ix, SIG.index("speed")]
        arrays.update({f"{part}_idx": ix, f"{part}_car": car[ix], f"{part}_y": y, f"{part}_p": P, f"{part}_speed": sp})
        med = P[:, 1] if P.shape[1] == 3 else P[:, 0]          # ridge gives a single point prediction
        err = np.abs(y - med)
        metrics[part] = {"mae": float(err.mean()), "n": int(len(ix)),
                         "raw_cov_5_95": float(np.mean((y >= P[:, 0]) & (y <= P[:, 2]))) if P.shape[1] == 3 else None,
                         "mae_by_car": {int(c): float(err[car[ix] == c].mean()) for c in np.unique(car[ix])}}
    np.savez(os.path.join(out, tag + ".npz"), **arrays)
    res = {"model": name, "fold": a.fold, "target": a.target, "window": a.window, "seed": a.seed,
           "stride": a.stride, "env": env(a), **info, **metrics}
    json.dump(res, open(os.path.join(out, tag + ".json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("model", "target", "window", "seed")} |
                     {"test_mae": round(metrics["test"]["mae"], 3), "cal_mae": round(metrics["cal"]["mae"], 3)} |
                     {k: info[k] for k in ("epochs_run", "best_epoch") if k in info}), flush=True)

def save_weights(a, tag, state, C, nout):
    """Trained weights + what is needed to rebuild the model (used later by the injected-fault test)."""
    import torch
    out = os.path.join(ROOT, a.out, f"fold{a.fold}"); os.makedirs(out, exist_ok=True)
    path = os.path.join(out, tag + ".pt")
    torch.save({"state": {k: v.detach().cpu() for k, v in state.items()}, "model": a.model, "C": C, "nout": nout,
                "window": a.window, "fold": a.fold, "seed": a.seed, "sig": SIG, "targets": TG if nout == 9 else [a.target]}, path)
    return os.path.basename(path)

def pinball(q, e):
    import torch
    return torch.maximum(q * e, (q - 1) * e).mean()

def build(kind, C, nout):
    """Temporal CNN (causal, dilations 1-16, 32 channels) or GRU (32 units); last time step -> nout outputs."""
    import torch.nn as nn
    class CNN(nn.Module):
        def __init__(s):
            super().__init__(); layers, ch = [], C
            for d in [1, 2, 4, 8, 16]:
                layers += [nn.ConstantPad1d((2 * d, 0), 0.0), nn.Conv1d(ch, 32, 3, dilation=d), nn.ReLU()]; ch = 32
            s.body = nn.Sequential(*layers); s.head = nn.Linear(32, nout)
        def forward(s, x):
            return s.head(s.body(x.transpose(1, 2))[:, :, -1])
    class GRU(nn.Module):
        def __init__(s):
            super().__init__(); s.rnn = nn.GRU(C, 32, batch_first=True); s.head = nn.Linear(32, nout)
        def forward(s, x):
            return s.head(s.rnn(x)[0][:, -1])
    return CNN() if kind == "cnn" else GRU()

def dl(a):
    import torch, torch.nn as nn
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.device == "cpu": torch.set_num_threads(a.threads)
    X, car, ti, idx, F, Y, MU, SD, _ = setup(a)
    F, Y = torch.from_numpy(F), torch.from_numpy(Y); W = a.window
    off = torch.arange(-W + 1, 1); q = torch.tensor(Q).to(a.device); C = F.shape[1]
    net = build(a.model, C, 3).to(a.device); opt = torch.optim.Adam(net.parameters(), 1e-3)
    def batch(ix):
        ix = torch.from_numpy(ix); return F[ix[:, None] + off].to(a.device), Y[ix].to(a.device)
    def predict(ix):
        net.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(ix), 4096):
                outs.append(net(batch(ix[i:i + 4096])[0]).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, 3))
    best, best_state, best_ep, bad, hist, t0 = np.inf, None, 0, 0, [], time.time()
    max_ep = a.max_epochs
    for ep in range(1, max_ep + 1):
        net.train(); perm = np.random.permutation(idx["train"])
        for i in range(0, len(perm), BATCH):
            xb, yb = batch(perm[i:i + BATCH]); loss = pinball(q, yb[:, None] - net(xb))
            opt.zero_grad(); loss.backward(); opt.step()
        pt = torch.from_numpy(predict(idx["tune"])); yt = Y[torch.from_numpy(idx["tune"])]
        tl = float(pinball(torch.tensor(Q), yt[:, None] - pt)); hist.append(round(tl, 5))
        if tl < best - 1e-6:
            best, best_ep, bad = tl, ep, 0; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    net.load_state_dict(best_state)
    wfile = save_weights(a, f"{a.model}_{a.target}_W{a.window}_s{a.seed}", best_state, C, 3)
    preds = {p: np.sort(predict(idx[p]), 1) for p in ("cal", "test")}   # quantile order enforced
    save(a, a.model, X, car, ti, idx, preds, MU, SD,
         {"device": a.device, "epochs_run": ep, "best_epoch": best_ep, "tune_loss_history": hist,
          "train_seconds": round(time.time() - t0, 1), "train_windows": int(len(idx["train"])), "weights": wfile})

LAGS = [0, 1, 2, 4, 8, 16, 29]   # 29 added 27 Oct 2026: linear models and XGBoost see the same 30 s as the deep models
def lagged(Fa, ix, W):
    lags = [l for l in LAGS if l < W]
    return np.concatenate([Fa[ix - l] for l in lags], 1)

def linear(a):
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(a.threads)
    X, car, ti, idx, F, Y, MU, SD, _ = setup(a)
    A = {p: lagged(F, idx[p], a.window) for p in idx}; y = {p: Y[idx[p]] for p in idx}
    # ridge point model: strength chosen on the tuning slice
    Ab = lambda M: np.c_[M, np.ones(len(M))]
    best = None
    for lam in [0.1, 1.0, 10.0, 100.0]:
        w = np.linalg.solve(Ab(A["train"]).T @ Ab(A["train"]) + lam * np.eye(Ab(A["train"]).shape[1]), Ab(A["train"]).T @ y["train"])
        m = np.abs(Ab(A["tune"]) @ w - y["tune"]).mean()
        if best is None or m < best[0]: best = (m, lam, w)
    preds = {p: np.repeat((Ab(A[p]) @ best[2])[:, None], 3, 1) for p in ("cal", "test")}
    save(a, "ridge", X, car, ti, idx, {p: preds[p][:, [1]] for p in preds}, MU, SD, {"lambda": best[1], "lags": LAGS})
    # linear quantile model: same pinball loss and early stopping as the deep models
    lin = torch.nn.Linear(A["train"].shape[1], 3); opt = torch.optim.Adam(lin.parameters(), 1e-3); q = torch.tensor(Q)
    T = {p: torch.from_numpy(A[p].astype(np.float32)) for p in A}; YY = {p: torch.from_numpy(y[p]) for p in y}
    bestl, state, best_ep, bad, hist = np.inf, None, 0, 0, []
    for ep in range(1, a.max_epochs + 1):
        perm = torch.from_numpy(np.random.permutation(len(T["train"])))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]; loss = pinball(q, YY["train"][b, None] - lin(T["train"][b]))
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            tl = float(pinball(q, YY["tune"][:, None] - lin(T["tune"])))
        hist.append(round(tl, 5))
        if tl < bestl - 1e-6: bestl, best_ep, bad = tl, ep, 0; state = {k: v.clone() for k, v in lin.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    lin.load_state_dict(state)
    with torch.no_grad():
        preds = {p: np.sort(lin(T[p]).numpy(), 1) for p in ("cal", "test")}
    save(a, "linq", X, car, ti, idx, preds, MU, SD, {"epochs_run": ep, "best_epoch": best_ep, "tune_loss_history": hist, "lags": LAGS})

def masked(a):
    """Single masked model (frozen steps 5-6; Fu & Yan one masked model; ModDrop-style channel removal).
    Each training window hides the air group (load + airflow) or throttle over the whole window (50/50 where the
    car reports throttle); with probability P_DROP the other optional reading is removed too, imitating cars that
    do not report it. Loss counts only hidden readings the car reports. Scoring hides the target's own group."""
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed)
    if a.device == "cpu": torch.set_num_threads(a.threads)
    dev = a.device
    X, seg, car, warm, tune = load(); trc, calc, tec = fold_cars(a.fold)
    full = full_windows(seg, max(a.window, EVAL_W))
    Z, MU, SD = per_car_scale(X, car, warm, trc)
    ti = [SIG.index(t) for t in TG]; has = ~np.isnan(X[:, ti])           # (N, 3): load, throttle, airflow reported
    miss = np.isnan(Z); nS = len(SIG); c = {s: SIG.index(s) for s in SIG}
    F = torch.from_numpy(np.concatenate([np.where(miss, 0.0, Z), miss], 1).astype(np.float32))
    YT = torch.from_numpy(np.nan_to_num(Z[:, ti]).astype(np.float32))
    trn = np.isin(car, trc) & full & has[:, 0]
    tr_ix = np.flatnonzero(trn & ~tune)[::a.stride]; tu_ix = np.flatnonzero(trn & tune)
    W = a.window; off = torch.arange(-W + 1, 1); q = torch.tensor(Q).to(dev)
    net = build(a.model, F.shape[1], 9).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)

    def hide(n, thr, drop):
        """(n, 5) channels hidden over the whole window. thr: True = throttle hidden, else air group hidden."""
        H = np.zeros((n, nS), bool)
        H[~thr, c["eLoad"]] = True; H[~thr, c["maf"]] = True; H[thr, c["tPos"]] = True
        H[~thr & drop, c["tPos"]] = True; H[thr & drop, c["maf"]] = True
        return H
    def weights(ix, thr):          # which outputs count: hidden and reported by the car
        h = has[ix]; return np.stack([~thr & h[:, 0], thr & h[:, 1], ~thr & h[:, 2]], 1)
    def fwd(ix, H):
        xb = F[torch.from_numpy(ix)[:, None] + off].to(dev); m = torch.from_numpy(H).to(dev)[:, None, :]
        xb = torch.cat([xb[..., :nS].masked_fill(m, 0.0), torch.where(m, torch.ones_like(xb[..., nS:]), xb[..., nS:])], 2)
        return net(xb).view(-1, 3, 3)                                  # (n, reading, quantile)
    def ploss(out, ix):            # pinball loss per reading, (n, 3)
        e = YT[torch.from_numpy(ix)].to(dev)[:, :, None] - out
        return torch.maximum(q * e, (q - 1) * e).mean(2)
    def predict(ix, thr_mode, drop_mode):
        net.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(ix), 4096):
                b = ix[i:i + 4096]; n = len(b)
                outs.append(fwd(b, hide(n, np.full(n, thr_mode), np.full(n, drop_mode))).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, 3, 3))

    best, best_state, best_ep, bad, hist, t0 = np.inf, None, 0, 0, [], time.time()
    for ep in range(1, a.max_epochs + 1):
        net.train(); perm = rng.permutation(tr_ix)
        for i in range(0, len(perm), BATCH):
            ix = perm[i:i + BATCH]; n = len(ix)
            thr = has[ix, 1] & (rng.random(n) < 0.5); drop = rng.random(n) < P_DROP
            w = torch.from_numpy(weights(ix, thr)).to(dev).float()
            if float(w.sum()) == 0: continue
            loss = (ploss(fwd(ix, hide(n, thr, drop)), ix) * w).sum() / w.sum()
            opt.zero_grad(); loss.backward(); opt.step()
        tot, cnt = np.zeros(3), np.zeros(3)           # tuning loss: both hiding cases, no extra removal
        for thr_mode, sel in ((False, tu_ix), (True, tu_ix[has[tu_ix, 1]])):
            if len(sel) == 0: continue
            P = torch.from_numpy(predict(sel, thr_mode, False)).to(dev)
            w = weights(sel, np.full(len(sel), thr_mode))
            l = ploss(P, sel).cpu().numpy(); tot += (l * w).sum(0); cnt += w.sum(0)
        tl = float(np.mean(tot[cnt > 0] / cnt[cnt > 0])); hist.append(round(tl, 5))
        if tl < best - 1e-6:
            best, best_ep, bad = tl, ep, 0; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    net.load_state_dict(best_state)
    # leakage check: shifting the hidden readings by a large amount must not change any prediction
    chk = tu_ix[:512]
    for thr_mode, chans in ((False, [c["eLoad"], c["maf"]]), (True, [c["tPos"]])):
        p0 = predict(chk, thr_mode, False); F0 = F.clone(); F[:, chans] += 5.0
        p1 = predict(chk, thr_mode, False); F.copy_(F0)
        if not np.array_equal(p0, p1): raise SystemExit(f"LEAKAGE: hidden readings changed predictions ({'throttle' if thr_mode else 'air group'})")
    info = {"device": dev, "epochs_run": ep, "best_epoch": best_ep, "tune_loss_history": hist, "p_drop": P_DROP,
            "leak_check": "passed",
            "weights": save_weights(a, f"m{a.model}_W{a.window}_s{a.seed}", best_state, F.shape[1], 9),
            "train_seconds": round(time.time() - t0, 1), "train_windows": int(len(tr_ix)), "single_masked_model": True}
    name = "m" + a.model
    for j, t in enumerate(TG):
        thr_mode = t == "tPos"; k = SIG.index(t); b = argparse.Namespace(**{**vars(a), "target": t})
        base = {"cal": full & has[:, j] & np.isin(car, calc) & ~warm, "test": full & has[:, j] & np.isin(car, tec) & ~warm}
        # main result, then "fewer readings": same model with throttle (for load/airflow) or airflow (for throttle) removed
        other = has[:, 1] if t != "tPos" else has[:, 2]
        for tag, extra, drop in ((name, None, False), (name + ("-noThr" if t != "tPos" else "-noMaf"), other, True)):
            idx = {p: np.flatnonzero(base[p] if extra is None else base[p] & extra) for p in base}
            if min(len(v) for v in idx.values()) == 0:
                print("skip", tag, t, "(no rows in calibration or test cars)"); continue
            preds = {p: np.sort(predict(idx[p], thr_mode, drop)[:, j, :], 1) for p in idx}   # quantile order enforced
            save(b, tag, X, car, k, idx, preds, MU[:, k], SD[:, k], info)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--target", default="eLoad")
    ap.add_argument("--model", default="cnn"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=30); ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max_epochs", type=int, default=MAX_EPOCHS); ap.add_argument("--out", default="results")
    a = ap.parse_args()
    {"prep": lambda: prep(), "dl": lambda: dl(a), "linear": lambda: linear(a), "masked": lambda: masked(a)}[a.stage]()

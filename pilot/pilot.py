"""Niriksha Phase 1, step 2: pilot on fold-0 training cars only.
Stages (run separately, each < 3 min):
  prep                      -> pilot/cache/fold0.npz
  checks                    -> pilot/results/checks.json   (load-airflow link, car 53 throttle zeros)
  ridge  --target T --window W
  cnn    --target T --window W
  report                    -> reports/pilot.txt
Targets: eLoad, maf, tPos. Validation = last 20% (by time) of each training car.
"""
import argparse, csv, json, os, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN, CACHE, RES = (os.path.join(ROOT, d) for d in ("data_clean", "pilot/cache", "pilot/results"))
SIG = ["rpm", "eLoad", "tPos", "speed", "maf"]
HIDE = {"eLoad": ["eLoad", "maf"], "maf": ["eLoad", "maf"], "tPos": ["tPos"]}   # air group hidden together
REGIMES = [("stopped", 0, 0), ("crawl", 0, 10), ("moderate", 10, 40), ("higher", 40, 1e9)]
TRAIN_STRIDE, SEED = 5, 0      # stride overridable with --stride (full run: 1)

def fold0_train():
    return json.load(open(os.path.join(CLEAN, "folds.json")))["folds"][0]["train"]

def prep():
    Xs, seg, car_id, split = [], [], [], []
    gseg = 0
    for car in fold0_train():
        rows = list(csv.DictReader(open(os.path.join(CLEAN, f"car_{car}.csv"))))
        segs = sorted({int(r["segment"]) for r in rows})
        cut = segs[int(len(segs) * 0.8)]                  # last 20% of segments (time order) = validation
        for r in rows:
            Xs.append([float(r[s]) if r[s] != "" else np.nan for s in SIG])
            s = int(r["segment"])
            seg.append(gseg + s); car_id.append(car); split.append(0 if s < cut else 1)
        gseg += max(segs) + 1
    np.savez(os.path.join(CACHE, "fold0.npz"), X=np.array(Xs, np.float32), seg=np.array(seg),
             car=np.array(car_id), split=np.array(split, np.int8))
    print("prep rows", len(Xs))

def load():
    d = np.load(os.path.join(CACHE, "fold0.npz"))
    return d["X"], d["seg"], d["car"], d["split"]

def windows(seg, split, W, part, target_ok, stride):
    """End indices t with a full window [t-W+1, t] inside one segment, in the given split, target present."""
    same = np.zeros(len(seg), bool)
    if W == 1:
        same[:] = True
    else:
        start = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
        pos = np.arange(len(seg)) - np.repeat(start, np.diff(np.r_[start, len(seg)]))
        same = pos >= W - 1
    idx = np.flatnonzero(same & (split == part) & target_ok)
    return idx[::stride]

def norm_stats(X, split):
    tr = X[split == 0]
    return np.nanmean(tr, 0), np.nanstd(tr, 0) + 1e-6

def inputs(X, mu, sd, target):
    """Normalised values with hidden/missing -> 0, plus one missing flag per signal."""
    Z = (X - mu) / sd
    miss = np.isnan(Z)
    for h in HIDE[target]:
        miss[:, SIG.index(h)] = True
    Z = np.where(miss, 0.0, Z).astype(np.float32)
    return np.concatenate([Z, miss.astype(np.float32)], 1)

def regime_masks(X, idx):
    sp = X[idx, SIG.index("speed")]
    out = {}
    for name, lo, hi in REGIMES:
        out[name] = (sp == 0) if name == "stopped" else ((sp > lo) & (sp < hi)) if name == "crawl" else ((sp >= lo) & (sp < hi))
    return out

def versions():
    import platform
    v = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
         "train_stride": TRAIN_STRIDE}
    try:
        import torch; v["torch"] = torch.__version__
    except ImportError:
        pass
    return v

def score(name, target, W, y, p50, p05, p95, X, idx, sd_t, secs, extra=None):
    err = np.abs(y - p50)
    res = dict(model=name, target=target, window=W, n_val=int(len(y)), mae=float(err.mean()),
               mae_scaled=float(err.mean() / sd_t), seconds=round(secs, 1), env=versions())
    if p05 is not None:
        res["raw_cov_5_95"] = float(np.mean((y >= p05) & (y <= p95)))
    res["by_regime_mae"] = {k: (float(err[m].mean()) if m.sum() else None) for k, m in regime_masks(X, idx).items()}
    res["by_regime_n"] = {k: int(m.sum()) for k, m in regime_masks(X, idx).items()}
    if extra: res.update(extra)
    json.dump(res, open(os.path.join(RES, f"{name}_{target}_W{W}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "by_regime_n"}))

def ridge(target, W):
    t0 = time.time()
    X, seg, car, split = load(); mu, sd = norm_stats(X, split)
    F = inputs(X, mu, sd, target); ti = SIG.index(target); ok = ~np.isnan(X[:, ti])
    lags = [l for l in [0, 1, 2, 4, 8, 16, 32] if l < W]
    def feats(idx):
        return np.concatenate([F[idx - l] for l in lags] + [np.ones((len(idx), 1), np.float32)], 1)
    tr = windows(seg, split, W, 0, ok, TRAIN_STRIDE); va = windows(seg, split, W, 1, ok, 1)
    inner = np.zeros(len(tr), bool)            # last 20% of each car's training segments = tuning slice
    for c in np.unique(car[tr]):
        m = car[tr] == c; segs = np.unique(seg[tr][m])
        inner[m] = seg[tr][m] >= segs[int(len(segs) * 0.8)]
    A, y = feats(tr), (X[tr, ti] - mu[ti]) / sd[ti]
    best = None
    for lam in [0.1, 1.0, 10.0, 100.0]:
        a, b = A[~inner], y[~inner]
        w = np.linalg.solve(a.T @ a + lam * np.eye(A.shape[1]), a.T @ b)
        m = np.abs(A[inner] @ w - y[inner]).mean()
        if best is None or m < best[0]: best = (m, lam)
    w = np.linalg.solve(A.T @ A + best[1] * np.eye(A.shape[1]), A.T @ y)   # refit on all training windows
    p = feats(va) @ w * sd[ti] + mu[ti]
    score("ridge", target, W, X[va, ti], p, None, None, X, va, sd[ti], time.time() - t0,
          {"lambda": best[1], "lags": lags, "lambda_chosen_on": "last 20% of each training car (not validation)"})

def cnn(target, W, epochs=3, device="cpu", seed=None):
    seed = SEED if seed is None else seed
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    if device == "cpu": torch.set_num_threads(os.cpu_count() or 4)
    t0 = time.time()
    X, seg, car, split = load(); mu, sd = norm_stats(X, split)
    F = torch.from_numpy(inputs(X, mu, sd, target)); ti = SIG.index(target); ok = ~np.isnan(X[:, ti])
    tr = windows(seg, split, W, 0, ok, TRAIN_STRIDE); va = windows(seg, split, W, 1, ok, 1)
    Y = torch.from_numpy(np.nan_to_num((X[:, ti] - mu[ti]) / sd[ti]).astype(np.float32))
    off = torch.arange(-W + 1, 1)
    q = torch.tensor([0.05, 0.5, 0.95])
    class Net(nn.Module):
        def __init__(s, c):
            super().__init__()
            layers, ch = [], c
            for d in [1, 2, 4, 8, 16]:
                layers += [nn.ConstantPad1d((2 * d, 0), 0.0), nn.Conv1d(ch, 32, 3, dilation=d), nn.ReLU()]
                ch = 32
            s.body = nn.Sequential(*layers); s.head = nn.Linear(32, 3)
        def forward(s, x):                      # x: batch, W, C  (causal padding: only past)
            return s.head(s.body(x.transpose(1, 2))[:, :, -1])
    net = Net(F.shape[1]).to(device); opt = torch.optim.Adam(net.parameters(), 1e-3); q = q.to(device)
    def batch(ix):
        ix = torch.from_numpy(ix)
        return F[ix[:, None] + off].to(device), Y[ix].to(device)
    ep_secs = []
    for ep in range(epochs):
        e0 = time.time(); perm = np.random.permutation(tr)
        net.train()
        for i in range(0, len(perm), 512):
            xb, yb = batch(perm[i:i + 512])
            p = net(xb); e = yb[:, None] - p
            loss = torch.maximum(q * e, (q - 1) * e).mean()          # pinball loss
            opt.zero_grad(); loss.backward(); opt.step()
        ep_secs.append(round(time.time() - e0, 1))
    net.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(va), 4096):
            outs.append(net(batch(va[i:i + 4096])[0]).cpu().numpy())
    P = np.concatenate(outs) * sd[ti] + mu[ti]
    score("cnn", target, W, X[va, ti], P[:, 1], P[:, 0], P[:, 2], X, va, sd[ti], time.time() - t0,
          {"epochs": epochs, "epoch_seconds": ep_secs, "train_windows": int(len(tr)), "device": device, "seed": seed})

def checks():
    out = {"load_airflow": {}, "car53_throttle_zero": {}}
    for car in fold0_train():
        rows = list(csv.DictReader(open(os.path.join(CLEAN, f"car_{car}.csv"))))
        L = np.array([float(r["eLoad"]) for r in rows]); R = np.array([float(r["rpm"]) for r in rows])
        M = np.array([float(r["maf"]) if r["maf"] else np.nan for r in rows])
        if np.isfinite(M).sum() > 1000:
            k = np.isfinite(M)
            out["load_airflow"][car] = {"corr_load_maf": float(np.corrcoef(L[k], M[k])[0, 1]),
                                        "corr_load_maf_per_rpm": float(np.corrcoef(L[k], M[k] / R[k])[0, 1])}
        if car == 53:
            T = np.array([float(r["tPos"]) for r in rows])
            S = np.array([float(r["speed"]) if r["speed"] else np.nan for r in rows])
            for name, lo, hi in REGIMES:
                m = (S == 0) if name == "stopped" else ((S > lo) & (S < hi)) if name == "crawl" else ((S >= lo) & (S < hi))
                z = m & (T == 0)
                out["car53_throttle_zero"][name] = {"share_zero": float(z.sum() / max(m.sum(), 1)),
                                                     "share_zero_with_load_zero": float((z & (L == 0)).sum() / max(z.sum(), 1))}
    json.dump(out, open(os.path.join(RES, "checks.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))

def method_line(R):
    """Describe how these results were produced, from what each result file recorded."""
    strides = {d.get("env", {}).get("train_stride", 5) for d in R.values()}
    lam = {d.get("lambda_chosen_on", "validation slice") for k, d in R.items() if k[0] == "ridge"}
    st = "every window (stride 1)" if strides == {1} else "every " + "/".join(str(x) for x in sorted(strides)) + "th window"
    lm = ("ridge strength chosen on the last 20% of each training car (validation used only for scoring)"
          if lam == {"last 20% of each training car (not validation)"}
          else "ridge strength chosen on the validation slice (favours ridge)")
    return f"One seed; CNN trained on {st}; {lm}."

def report(out_name="pilot.txt"):
    R = {}
    for f in os.listdir(RES):
        if f.endswith(".json") and f != "checks.json":
            d = json.load(open(os.path.join(RES, f))); R[(d["model"], d["target"], d["window"])] = d
    ck = json.load(open(os.path.join(RES, "checks.json")))
    L = ["NIRIKSHA PILOT (Phase 1, step 2) - fold 0 training cars " + str(fold0_train()),
         "Train: first 80% of each car's segments; validation: last 20% (time order). Fold-0 test cars untouched.",
         method_line(R),
         "Validation sets differ slightly by window (a window must fit inside a segment).", "",
         "Median-prediction error on validation (MAE, raw units; scaled = MAE / training SD)", "",
         f"{'target':>6} {'W':>3} {'ridge':>8} {'cnn':>8} {'cnn vs ridge':>13} {'cnn scaled':>11} {'cnn raw 5-95 cov':>17}"]
    for t in ["eLoad", "maf", "tPos"]:
        for w in [10, 30, 60]:
            r, c = R[("ridge", t, w)], R[("cnn", t, w)]
            L.append(f"{t:>6} {w:>3} {r['mae']:>8.3f} {c['mae']:>8.3f} {100*(c['mae']/r['mae']-1):>12.0f}% {c['mae_scaled']:>11.3f} {c['raw_cov_5_95']:>17.3f}")
    L += ["", "By speed regime, W=10 (MAE ridge -> cnn, change)"]
    for t in ["eLoad", "maf", "tPos"]:
        r, c = R[("ridge", t, 10)], R[("cnn", t, 10)]
        parts = []
        for k in ["stopped", "crawl", "moderate", "higher"]:
            a, b = r["by_regime_mae"][k], c["by_regime_mae"][k]
            parts.append(f"{k} {a:.2f}->{b:.2f} ({100*(b/a-1):+.0f}%)")
        L.append(f"  {t:>6}: " + "; ".join(parts))
    mean_scaled = {w: sum(R[("cnn", t, w)]["mae_scaled"] for t in ["eLoad", "maf", "tPos"]) / 3 for w in [10, 30, 60]}
    L += ["", "Window choice: mean scaled CNN error " + ", ".join(f"W{w}={v:.3f}" for w, v in mean_scaled.items())
          + f" -> W={min(mean_scaled, key=mean_scaled.get)} s selected by the stated rule (lowest mean scaled error; one seed, so near-ties are not meaningful)",
          "CNN seconds per epoch (~" + str(R[('cnn','eLoad',10)]['train_windows']) + " windows): "
          + ", ".join(f"{t} W{w} {R[('cnn',t,w)]['epoch_seconds']}" for t in ['eLoad','maf','tPos'] for w in [10,60]), "",
          "Load-airflow link (Pearson r, load vs airflow / airflow per rpm): "
          + "; ".join(f"car {c}: {v['corr_load_maf']:.2f} / {v['corr_load_maf_per_rpm']:.2f}" for c, v in ck["load_airflow"].items()),
          "Car 53 throttle zeros (share of seconds with throttle 0; share of those with load 0): "
          + "; ".join(f"{k} {v['share_zero']:.2f} / {v['share_zero_with_load_zero']:.2f}" for k, v in ck["car53_throttle_zero"].items())]
    L.insert(1, "Environment: " + json.dumps(R[("cnn", "eLoad", 10)].get("env", {})))
    open(os.path.join(ROOT, "reports", out_name), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage"); ap.add_argument("--target"); ap.add_argument("--window", type=int)
    ap.add_argument("--stride", type=int, default=TRAIN_STRIDE)
    ap.add_argument("--out", default="pilot/results", help="results folder (relative to project)")
    ap.add_argument("--report", default="pilot.txt", help="report file name in reports/")
    ap.add_argument("--device", default="cpu", help="cpu (default) or mps (Apple GPU)")
    ap.add_argument("--seed", type=int, default=SEED, help="random seed for the CNN (default 0)")
    a = ap.parse_args()
    TRAIN_STRIDE = a.stride
    RES = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(RES, exist_ok=True)
    if a.stage == "all":                      # everything in order: prep, checks, 9 ridge, 9 cnn, report
        prep(); checks()
        for t in ["eLoad", "maf", "tPos"]:
            for w in [10, 30, 60]:
                ridge(t, w)
        for t in ["eLoad", "maf", "tPos"]:
            for w in [10, 30, 60]:
                cnn(t, w)
        report(a.report)
    elif a.stage == "report":
        report(a.report)
    else:
        {"prep": prep, "checks": checks}.get(a.stage, lambda: None)()
        if a.stage == "ridge": ridge(a.target, a.window)
        if a.stage == "cnn": cnn(a.target, a.window, device=a.device, seed=a.seed)

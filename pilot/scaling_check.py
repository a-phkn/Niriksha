"""Niriksha: scaling check for unseen cars (frozen step 3) - pooled vs per-car warm-up scaling.
Uses only fold-0 TRAINING cars (pilot/cache/fold0.npz); fold-0 test cars are never touched.
Leave-one-car-out: train the pilot CNN on five cars, score on the held-out car.
  pooled  : inputs and target scaled with mean/SD of the five training cars
  per-car : every car scaled with its own first WARMUP_S seconds of usable driving
The held-out car's first WARMUP_S seconds are never scored, in either condition.
Decision rule (fixed before running): adopt per-car scaling only if mean relative error change < -5%
AND per-car is better in a majority of held-out cases; otherwise keep pooled scaling.
Usage: python -B pilot/scaling_check.py --device mps
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
import pilot as P

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu"); ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--stride", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--warmup_min", type=float, default=30.0)
ap.add_argument("--out", default="pilot/scaling"); ap.add_argument("--report", default="scaling_check.txt")
ap.add_argument("--quick", action="store_true", help="logic test only: first case of each target")
a = ap.parse_args()
ROOT = P.ROOT; OUT = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out); os.makedirs(OUT, exist_ok=True)
W, WARMUP_S, DEV = 30, int(a.warmup_min * 60), a.device
X, seg, car, split = P.load()                      # rows are seconds in time order within each car
CARS = list(dict.fromkeys(car.tolist()))
first = {c: np.flatnonzero(car == c)[0] for c in CARS}
warm = np.zeros(len(car), bool)
for c in CARS:
    warm[first[c]:first[c] + WARMUP_S] = True       # each car's first WARMUP_S usable seconds

def end_ok():
    start = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
    pos = np.arange(len(seg)) - np.repeat(start, np.diff(np.r_[start, len(seg)]))
    return pos >= W - 1                                # full window inside one segment
FULL = end_ok()

def stats(rows):
    """Mean/SD per signal; a signal with no values here gives NaN and falls back to pooled values below."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(X[rows], 0), np.nanstd(X[rows], 0)

def scaled(train_cars, mode):
    """Return scaled copy of X (NaN kept) plus per-row target mean/SD for de-scaling."""
    Z = np.full_like(X, np.nan); MU = np.zeros_like(X); SD = np.ones_like(X)
    tr_rows = np.isin(car, train_cars)
    pmu, psd = stats(tr_rows)
    for c in CARS:
        r = car == c
        if mode == "pooled":
            mu, sd = pmu, psd
        else:
            mu, sd = stats(r & warm)
            bad = ~np.isfinite(sd) | (sd < 1e-6)      # constant or missing in warm-up -> pooled values
            mu = np.where(np.isfinite(mu) & ~bad, mu, pmu); sd = np.where(bad, psd, sd)
        sd = np.where(sd < 1e-6, 1.0, sd)
        Z[r] = (X[r] - mu) / sd; MU[r] = mu; SD[r] = sd
    return Z, MU, SD

def inputs(Z, target):
    miss = np.isnan(Z)
    for h in P.HIDE[target]:
        miss[:, P.SIG.index(h)] = True
    return np.concatenate([np.where(miss, 0.0, Z), miss], 1).astype(np.float32)

class Net(nn.Module):                                   # identical to the pilot CNN
    def __init__(s, c):
        super().__init__(); layers, ch = [], c
        for d in [1, 2, 4, 8, 16]:
            layers += [nn.ConstantPad1d((2 * d, 0), 0.0), nn.Conv1d(ch, 32, 3, dilation=d), nn.ReLU()]; ch = 32
        s.body = nn.Sequential(*layers); s.head = nn.Linear(32, 3)
    def forward(s, x):
        return s.head(s.body(x.transpose(1, 2))[:, :, -1])

def run_case(target, held, mode):
    torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time()
    ti = P.SIG.index(target); ok = ~np.isnan(X[:, ti])
    train_cars = [c for c in CARS if c != held]
    Z, MU, SD = scaled(train_cars, mode)
    F = torch.from_numpy(inputs(Z, target)); Y = torch.from_numpy(np.nan_to_num(Z[:, ti]).astype(np.float32))
    tr = np.flatnonzero(FULL & ok & np.isin(car, train_cars))[::a.stride]
    te = np.flatnonzero(FULL & ok & (car == held) & ~warm)
    off = torch.arange(-W + 1, 1); q = torch.tensor([0.05, 0.5, 0.95]).to(DEV)
    net = Net(F.shape[1]).to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3)
    def batch(ix):
        ix = torch.from_numpy(ix); return F[ix[:, None] + off].to(DEV), Y[ix].to(DEV)
    for ep in range(a.epochs):
        net.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), 512):
            xb, yb = batch(perm[i:i + 512]); e = yb[:, None] - net(xb)
            loss = torch.maximum(q * e, (q - 1) * e).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(te), 4096):
            outs.append(net(batch(te[i:i + 4096])[0]).cpu().numpy())
    p50 = np.concatenate(outs)[:, 1] * SD[te, ti] + MU[te, ti]          # back to raw units
    mae = float(np.abs(X[te, ti] - p50).mean())
    r = {"target": target, "held_out": int(held), "mode": mode, "mae": mae, "n_scored": int(len(te)),
         "train_windows": int(len(tr)), "seconds": round(time.time() - t0, 1)}
    print(json.dumps(r), flush=True); return r

holds = {"eLoad": [c for c in CARS if np.isfinite(X[car == c, P.SIG.index("eLoad")]).any()],
         "tPos": [c for c in CARS if np.isfinite(X[car == c, P.SIG.index("tPos")]).any()]}
if a.quick: holds = {k: v[:1] for k, v in holds.items()}
res = [run_case(t, h, m) for t in holds for h in holds[t] for m in ("pooled", "percar")]
json.dump({"settings": vars(a), "env": P.versions(), "results": res}, open(os.path.join(OUT, "results.json"), "w"), indent=1)

L = ["NIRIKSHA SCALING CHECK (frozen step 3): pooled vs per-car warm-up scaling on unseen cars",
     f"Fold-0 training cars only, leave-one-car-out. CNN as pilot, W={W} s, epochs={a.epochs}, seed={a.seed}, device={DEV}, stride={a.stride}.",
     f"Per-car warm-up: first {a.warmup_min:g} min of each car; held-out warm-up never scored.", "",
     f"{'target':>6} {'held-out car':>13} {'pooled MAE':>11} {'per-car MAE':>12} {'change':>8}"]
ch = []
for t in holds:
    for h in holds[t]:
        po = next(r for r in res if r["target"] == t and r["held_out"] == h and r["mode"] == "pooled")["mae"]
        pc = next(r for r in res if r["target"] == t and r["held_out"] == h and r["mode"] == "percar")["mae"]
        c = 100 * (pc / po - 1); ch.append(c)
        L.append(f"{t:>6} {h:>13} {po:>11.3f} {pc:>12.3f} {c:>7.1f}%")
better = sum(c < 0 for c in ch); mean = float(np.mean(ch))
adopt = mean < -5 and better > len(ch) / 2
L += ["", f"Mean change {mean:+.1f}%; per-car better in {better} of {len(ch)} cases.",
      "Decision (rule fixed before running: mean < -5% AND majority better): "
      + ("ADOPT per-car warm-up scaling." if adopt else "KEEP pooled scaling.")]
rep = a.report if os.path.isabs(a.report) else os.path.join(ROOT, "reports", a.report)
open(rep, "w").write("\n".join(L) + "\n")
print("\n".join(L))

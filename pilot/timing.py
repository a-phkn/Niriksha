"""Niriksha: timing test to choose where Phase 2 runs (same model as the pilot CNN).
Trains the engine-load CNN (30 s window) for a fixed number of batches under several setups
and reports windows per second. Reads pilot/cache/fold0.npz only.
Usage: python -B pilot/timing.py --label mac      (writes pilot/timing_<label>.json)
"""
import argparse, json, os, platform, time
import numpy as np, torch, torch.nn as nn
import pilot as P   # reuse the pilot's data loading and input preparation

ap = argparse.ArgumentParser(); ap.add_argument("--label", default="run"); ap.add_argument("--batches", type=int, default=200); ap.add_argument("--gru", action="store_true", help="time the GRU instead of the CNN")
a = ap.parse_args()
X, seg, car, split = P.load(); mu, sd = P.norm_stats(X, split)
F = torch.from_numpy(P.inputs(X, mu, sd, "eLoad")); ti = P.SIG.index("eLoad"); ok = ~np.isnan(X[:, ti])
W = 30; tr = P.windows(seg, split, W, 0, ok, 1)
Y = torch.from_numpy(np.nan_to_num((X[:, ti] - mu[ti]) / sd[ti]).astype(np.float32))
off = torch.arange(-W + 1, 1); q = torch.tensor([0.05, 0.5, 0.95])

def net(c):
    layers, ch = [], c
    for d in [1, 2, 4, 8, 16]:
        layers += [nn.ConstantPad1d((2 * d, 0), 0.0), nn.Conv1d(ch, 32, 3, dilation=d), nn.ReLU()]; ch = 32
    body = nn.Sequential(*layers); head = nn.Linear(32, 3)
    return nn.ModuleDict({"body": body, "head": head})

class GRUNet(nn.Module):
    def __init__(s, c):
        super().__init__(); s.rnn = nn.GRU(c, 32, batch_first=True); s.head = nn.Linear(32, 3)
    def forward(s, x):                       # x: batch, W, C ; reads the window one second at a time
        return s.head(s.rnn(x)[0][:, -1])

def run(device, threads):
    if threads: torch.set_num_threads(threads)
    torch.manual_seed(0)
    m = (GRUNet(F.shape[1]) if a.gru else net(F.shape[1])).to(device); opt = torch.optim.Adam(m.parameters(), 1e-3)
    fwd = (lambda xb: m(xb)) if a.gru else (lambda xb: m["head"](m["body"](xb.transpose(1, 2))[:, :, -1]))
    qd = q.to(device); idx = np.random.default_rng(0).permutation(tr)
    def step(i):
        ix = torch.from_numpy(idx[i * 512:(i + 1) * 512])
        xb, yb = F[ix[:, None] + off].to(device), Y[ix].to(device)
        p = fwd(xb); e = yb[:, None] - p
        loss = torch.maximum(qd * e, (qd - 1) * e).mean(); opt.zero_grad(); loss.backward(); opt.step()
    for i in range(10): step(i)                      # warm-up
    if device == "mps": torch.mps.synchronize()
    t0 = time.time()
    for i in range(10, 10 + a.batches): step(i)
    if device == "mps": torch.mps.synchronize()
    s = time.time() - t0
    return {"model": "gru" if a.gru else "cnn", "device": device, "threads": threads or torch.get_num_threads(), "seconds": round(s, 2),
            "windows_per_s": round(a.batches * 512 / s), "est_epoch_s": round(len(tr) / (a.batches * 512 / s), 1)}

setups = [("cpu", 2), ("cpu", 4)] if a.gru else [("cpu", os.cpu_count()), ("cpu", 4), ("cpu", 2)]
if torch.backends.mps.is_available(): setups.append(("mps", None))
res = {"label": a.label, "platform": platform.platform(), "torch": torch.__version__, "cpu_count": os.cpu_count(),
       "train_windows": int(len(tr)), "results": []}
for dev, th in setups:
    r = run(dev, th); res["results"].append(r); print(r, flush=True)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"timing_{a.label}.json"), "w"), indent=1)
print("saved", f"pilot/timing_{a.label}.json")

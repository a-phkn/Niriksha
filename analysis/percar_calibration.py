"""Post-hoc (pre-specified 28 Oct 2026): per-car first-drive range calibration vs pooled calibration-car CQR."""
import sys, json, numpy as np, torch
N = sys.argv[1]; model = sys.argv[2]   # usage: python analysis/percar_calibration.py . mcnn analysis/out FOLD; sys.path.insert(0, N + "/train"); import train as T
torch.set_num_threads(4)
X, seg, car, warm, tune = T.load(); full = T.full_windows(seg, 30)
folds = json.load(open(N + "/data_clean/folds.json"))["folds"]
def isc(y, lo, hi, a=0.1): return (hi - lo) + (2/a)*np.maximum(lo - y, 0) + (2/a)*np.maximum(y - hi, 0)
def cq(s):  n = len(s); return np.quantile(s, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")
out = {}; maxdiff = []; FOLDS = [int(sys.argv[4])]
for k, f in enumerate(folds):
    if k not in FOLDS: continue
    trc = f["train"]; Z, MU, SD = T.per_car_scale(X, car, warm, trc); miss = np.isnan(Z)
    for s in (0, 1, 2):
        ck = torch.load(f"{N}/results/fold{k}/{model}_W30_s{s}.pt"); net = T.build(ck["model"], ck["C"], 9); net.load_state_dict(ck["state"]); net.eval()
        for tg in T.TG:
            hide = ["tPos"] if tg == "tPos" else ["eLoad", "maf"]; j = T.TG.index(tg); kk = T.SIG.index(tg)
            V = np.where(miss, 0.0, Z).astype(np.float32); M = miss.astype(np.float32)
            for h in hide: V[:, T.SIG.index(h)] = 0.0; M[:, T.SIG.index(h)] = 1.0
            Fm = np.concatenate([V, M], 1); off = np.arange(-29, 1)
            def pred(ix):
                parts = []
                with torch.no_grad():
                    for i in range(0, len(ix), 4096):
                        parts.append(net(torch.from_numpy(Fm[ix[i:i+4096, None] + off])).view(-1, 3, 3)[:, j, :].numpy())
                P = np.sort(np.concatenate(parts), 1); return P * SD[ix, kk, None] + MU[ix, kk, None]
            d = np.load(f"{N}/results/fold{k}/{model}_{tg}_W30_s{s}.npz")
            chk = d["test_idx"][:3000]; diff = np.abs(pred(chk) - d["test_p"][:3000]).max()
            assert diff < 1e-3, f"reload mismatch {diff}"; maxdiff.append(float(diff))   # Mac GPU vs CPU float rounding only
            Pc, yc = d["cal_p"], d["cal_y"]; q_pool = cq(np.maximum(Pc[:, 0] - yc, yc - Pc[:, 2]))
            P, y, c = d["test_p"], d["test_y"], d["test_car"]
            for cc in np.unique(c):
                w = np.flatnonzero((car == cc) & warm & full & ~np.isnan(X[:, kk]))
                Pw = pred(w); yw = X[w, kk]; q_car = cq(np.maximum(Pw[:, 0] - yw, yw - Pw[:, 2]))
                r = c == cc; rec = out.setdefault(tg, {}).setdefault(int(cc), {"pool": [], "car": [], "q": []})
                for name, q in (("pool", q_pool), ("car", q_car)):
                    lo, hi = P[r, 0] - q, P[r, 2] + q
                    rec[name].append((np.mean((y[r] >= lo) & (y[r] <= hi)), isc(y[r], lo, hi).mean(), (hi - lo).mean()))
                rec["q"].append((q_pool, q_car, len(w)))
        print(f"fold {k} seed {s} done; reload check max difference {max(maxdiff):.1e}", flush=True)
np.save(f"{sys.argv[3]}/percar_{model}_f{FOLDS[0]}.npy", out, allow_pickle=True)

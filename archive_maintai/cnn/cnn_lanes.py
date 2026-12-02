"""MaintAI Week 1: per-sensor-lane 1D-CNN, late fusion, four classification heads (development pool only).

Design (plan doc, "Deep learning model 1"):
  [F] one lane per physical sensor at its native length; late fusion (Goodarzi et al. 2023 found two-lane
      late fusion improved results; upsampling to a common length performed poorly in their setup);
      four categorical heads (grades are categories in different units).
  [D] lane = 3 x (conv k=7 -> ReLU -> max-pool p) -> global average pool -> 32-d summary;
      p = 4 (100 Hz), 2 (10 Hz), 1 (1 Hz) so every lane reaches 60-93 samples before global pooling;
      channels 16/32/32; fusion dense 64 + dropout 0.3; loss = sum of four cross-entropies, equal weights;
      Adam lr 1e-3, batch 32. All fixed before the first run; nothing is tuned on the development pool.
  [D] stopping: 15% of TRAINING runs (whole runs, fixed seed 10) choose the epoch count (patience 10,
      max 100); the model is then retrained on the full training pool for that many epochs, so the CNN
      sees the same training data as the LDA baseline.
  [D] 5 seeds; per-seed results reported; CNN vs LDA compared with one paired interval over development runs.
Step 2 additions (21 Oct 2026; architecture and training unchanged, outputs added):
  - per-epoch curves: mean training batch loss and held-out loss (phase 1), training loss (retrain);
  - probabilities: CNN softmax per head; LDA posterior from its own rule (Gaussian classes, shared covariance,
    equal priors: p ~ exp(-d^2/2), d = Mahalanobis distance in LDA space);
  - calibration: temperature scaling per head (Guo et al. 2017), fitted by NLL over a fixed log grid,
    cross-fitted on two halves of the development runs (fixed seed 20); Brier score and NLL before/after;
  - sensor reliance: macro-F1 drop when one sensor's signals are shuffled across development cycles
    (5 shuffles, seed 30); biased when sensors are correlated (Strobl et al. 2008), read as reliance only;
  - stored development-pool probabilities for the PPO stage; test-pool probabilities are NOT computed here.
The test pool is never read. Tested with torch 2.7.1 (CPU).

Usage (from the MaintAI folder):
  python3 cnn/cnn_lanes.py                         # all 14 physical sensors, tag "all"
  python3 cnn/cnn_lanes.py --sensors PS1,FS1 --tag subsetA
  python3 cnn/cnn_lanes.py --time-one-epoch        # measure speed only, writes nothing
Creates: models/cnn_<tag>_seed<k>.pt, reports/cnn_<tag>_dev.txt, reports/cnn_<tag>_dev.json,
         probs/cnn_<tag>_dev.npz, probs/lda_<tag>_dev.npz
"""
import argparse, importlib.util, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ALL_SENSORS = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1",
               "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1"]
RATE = {"PS": 100, "EPS1": 100, "FS": 10, "TS": 1, "VS1": 1}
POOL = {100: 4, 10: 2, 1: 1}
CH, KERNEL, EMB, HIDDEN, DROPOUT = (16, 32, 32), 7, 32, 64, 0.3
LR, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 32, 100, 10
INNER_FRAC, INNER_SEED = 0.15, 10
SEEDS = [0, 1, 2, 3, 4]
N_BOOT, BOOT_SEED = 2000, 4
CAL_SPLIT_SEED, T_GRID = 20, np.exp(np.linspace(np.log(0.05), np.log(20), 400))
PERM_REPEATS, PERM_SEED = 5, 30
TARGETS = ["cooler", "valve", "pump", "accumulator"]
DATA = Path("data")

lines = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)

def rate(s): return next(v for k, v in RATE.items() if s.startswith(k))

def load(sensor):
    with open(DATA / f"{sensor}.txt") as f:
        return np.array([np.array(l.split(), dtype=np.float32) for l in f])

class Lane(nn.Module):
    def __init__(self, pool):
        super().__init__()
        layers, cin = [], 1
        for c in CH:
            layers += [nn.Conv1d(cin, c, KERNEL, padding=KERNEL // 2), nn.ReLU()]
            if pool > 1: layers.append(nn.MaxPool1d(pool))
            cin = c
        self.body, self.out = nn.Sequential(*layers), nn.Linear(CH[-1], EMB)
    def forward(self, x):
        return torch.relu(self.out(self.body(x).mean(-1)))

class Net(nn.Module):
    def __init__(self, sensors, n_classes):
        super().__init__()
        self.lanes = nn.ModuleList([Lane(POOL[rate(s)]) for s in sensors])
        self.fuse = nn.Sequential(nn.Linear(EMB * len(sensors), HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT))
        self.heads = nn.ModuleList([nn.Linear(HIDDEN, n) for n in n_classes])
    def forward(self, xs):
        h = self.fuse(torch.cat([lane(x) for lane, x in zip(self.lanes, xs)], 1))
        return [head(h) for head in self.heads]

def batches(idx, rng):
    idx = rng.permutation(idx)
    return [idx[i:i + BATCH] for i in range(0, len(idx), BATCH)]

def run_epoch(model, opt, X, Y, idx, rng):
    """One pass over idx; returns mean training loss per cycle (sum of four heads), from the batches themselves."""
    model.train(); ce = nn.CrossEntropyLoss(reduction="sum"); tot = 0.0
    for b in batches(idx, rng):
        out = model([x[b] for x in X])
        loss = sum(ce(o, Y[b, j]) for j, o in enumerate(out))
        opt.zero_grad(); (loss / len(b)).backward(); opt.step(); tot += loss.item()
    return tot / len(idx)

@torch.no_grad()
def loss_on(model, X, Y, idx):
    model.eval(); ce = nn.CrossEntropyLoss(reduction="sum"); tot = 0.0
    for i in range(0, len(idx), 128):
        b = idx[i:i + 128]; out = model([x[b] for x in X])
        tot += sum(ce(o, Y[b, j]).item() for j, o in enumerate(out))
    return tot / len(idx)

@torch.no_grad()
def predict(model, X, idx):
    model.eval(); preds = []
    for i in range(0, len(idx), 128):
        b = idx[i:i + 128]; preds.append(torch.stack([o.argmax(1) for o in model([x[b] for x in X])], 1))
    return torch.cat(preds).numpy()

@torch.no_grad()
def logits_on(model, X, idx):
    """Per-head logits (numpy) for cycles idx."""
    model.eval(); outs = None
    for i in range(0, len(idx), 128):
        b = idx[i:i + 128]; o = [h.numpy() for h in model([x[b] for x in X])]
        outs = o if outs is None else [np.vstack([a, c]) for a, c in zip(outs, o)]
    return outs

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def nll(z, y): return float(-np.log(softmax(z)[np.arange(len(y)), y] + 1e-12).mean())

def brier(p, y): return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())

def fit_T(z, y):
    """Temperature minimising NLL over a fixed log grid (deterministic)."""
    return float(T_GRID[np.argmin([nll(z / T, y) for T in T_GRID])])

def crossfit_calibrate(z, y, half):
    """Fit T on one half of the development runs, apply to the other, and swap. Returns calibrated probabilities."""
    p = np.zeros_like(z)
    for h in (0, 1):
        T = fit_T(z[half != h], y[half != h]); p[half == h] = softmax(z[half == h] / T)
    return p

def lda_logits(m, F):
    """LDA log-posterior up to a constant: -d^2/2 with d the Mahalanobis distance used by its decision rule."""
    P = m.lda.transform(((F - m.mu) / m.sd)[:, m.keep])
    return -0.5 * np.stack([np.einsum("ij,jk,ik->i", P - c, m.Winv, P - c) for c in m.centres], 1)

def fit(X, Y, n_classes, sensors, seed, fit_idx, val_idx=None, epochs=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Net(sensors, n_classes); opt = torch.optim.Adam(model.parameters(), lr=LR)
    curve = []
    if epochs is not None:
        for _ in range(epochs): curve.append({"train": run_epoch(model, opt, X, Y, fit_idx, rng)})
        return model, epochs, curve
    best, best_ep, wait = float("inf"), 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        tr_loss = run_epoch(model, opt, X, Y, fit_idx, rng)
        v = loss_on(model, X, Y, val_idx); curve.append({"train": tr_loss, "heldout": v})
        if v < best - 1e-6: best, best_ep, wait = v, ep, 0
        else:
            wait += 1
            if wait >= PATIENCE: break
    return model, best_ep, curve

def main():
    global MAX_EPOCHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensors", default=",".join(ALL_SENSORS))
    ap.add_argument("--tag", default="all")
    ap.add_argument("--time-one-epoch", action="store_true")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="testing only; reported runs use the default 5")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="testing only; reported runs use the default 100")
    a = ap.parse_args()
    MAX_EPOCHS = a.max_epochs
    seeds = [int(x) for x in a.seeds.split(",")]
    if seeds != SEEDS or MAX_EPOCHS != 100:
        say(f"TEST SETTINGS (not for reporting): seeds {seeds}, max epochs {MAX_EPOCHS}")
    sensors = a.sensors.split(",")
    assert all(s in ALL_SENSORS for s in sensors), "physical sensors only"
    torch.set_num_threads(torch.get_num_threads())

    split = json.load(open("splits/frozen_pools.json"))
    assert split["frozen"] and split["test_sha256_12"] == "d99c178bcd32"
    tr, dv = np.array(split["train"]), np.array(split["dev"])          # test list deliberately not read
    prof = np.loadtxt(DATA / "profile.txt").astype(int)
    run = np.concatenate([[0], np.cumsum(np.any(prof[1:, :4] != prof[:-1, :4], 1))])
    grades = [np.unique(prof[:, j]) for j in range(4)]
    Y = torch.tensor(np.stack([np.searchsorted(grades[j], prof[:, j]) for j in range(4)], 1))
    n_classes = [len(g) for g in grades]

    t0 = time.time(); raw = {s: load(s) for s in sensors}
    say(f"Sensors ({len(sensors)}): {', '.join(sensors)}; loaded in {time.time() - t0:.0f} s")
    X = []
    for s in sensors:                                # scale with training-pool statistics only
        m, sd = raw[s][tr].mean(), raw[s][tr].std() or 1.0
        X.append(torch.tensor((raw[s] - m) / sd).unsqueeze(1))
    say("Lane lengths before global pooling: " + ", ".join(
        f"{s} {raw[s].shape[1]}->{raw[s].shape[1] // POOL[rate(s)] ** 3 if POOL[rate(s)] > 1 else raw[s].shape[1]}" for s in sensors))

    ur = np.unique(run[tr]); held = set(np.random.default_rng(INNER_SEED).permutation(ur)[:round(INNER_FRAC * len(ur))])
    inner_val = np.array([i for i in tr if run[i] in held]); inner_fit = np.array([i for i in tr if run[i] not in held])
    say(f"Training pool {len(tr)} cycles: {len(inner_fit)} fit + {len(inner_val)} held out ({len(held)} runs) to choose epochs")

    if a.time_one_epoch:
        t = time.time(); fit(X, Y, n_classes, sensors, 0, inner_fit, epochs=1)
        say(f"One epoch on {len(inner_fit)} cycles: {time.time() - t:.1f} s (nothing written)")
        return

    from sklearn.metrics import f1_score, confusion_matrix
    f1 = lambda y, p: f1_score(y, p, average="macro")
    per_seed = []
    for seed in seeds:
        t = time.time()
        _, ep, curve1 = fit(X, Y, n_classes, sensors, seed, inner_fit, inner_val)
        model, _, curve2 = fit(X, Y, n_classes, sensors, seed, tr, epochs=max(ep, 1))
        pd, pt = predict(model, X, dv), predict(model, X, tr)
        zdev = logits_on(model, X, dv)
        base = [f1(Y[dv, j].numpy(), pd[:, j]) for j in range(4)]
        prng = np.random.default_rng(PERM_SEED + seed); reliance = {}
        for si, s_ in enumerate(sensors):
            drops = np.zeros(4)
            for _ in range(PERM_REPEATS):
                Xp = list(X); xs = X[si].clone(); xs[dv] = X[si][prng.permutation(dv)]; Xp[si] = xs
                pp = predict(model, Xp, dv)
                drops += np.array([base[j] - f1(Y[dv, j].numpy(), pp[:, j]) for j in range(4)]) / PERM_REPEATS
            reliance[s_] = drops.tolist()
        Path("models").mkdir(exist_ok=True); torch.save(model.state_dict(), f"models/cnn_{a.tag}_seed{seed}.pt")
        per_seed.append({"seed": seed, "epochs": ep, "dev_pred": pd, "dev_logits": zdev, "reliance": reliance,
                         "curve_heldout_phase": curve1, "curve_retrain": curve2,
                         "dev_f1": [f1(Y[dv, j].numpy(), pd[:, j]) for j in range(4)],
                         "train_f1": [f1(Y[tr, j].numpy(), pt[:, j]) for j in range(4)]})
        say(f"seed {seed}: epochs {ep}; dev macro-F1 " + ", ".join(f"{t_}: {v:.3f}" for t_, v in zip(TARGETS, per_seed[-1]["dev_f1"]))
            + f"  ({time.time() - t:.0f} s)")

    # LDA baseline on the same development cycles (same code and choices as baseline/lda_baseline.py)
    spec = importlib.util.spec_from_file_location("lda", "baseline/lda_baseline.py"); lda = importlib.util.module_from_spec(spec); spec.loader.exec_module(lda)
    z = np.load("features/moments13.npz"); F, names = z["F"], list(z["names"])
    keep = [i for i, n in enumerate(names) if n.split("_")[0] in sensors]
    whole = [i for i in keep if "_w0_" in names[i]]
    lda_pred = np.zeros((len(dv), 4), int); lda_z = []
    for j in range(4):
        y = Y[:, j].numpy()
        best, _ = lda.cv_choose(F[tr], y[tr], run[tr], {"13 windows": keep, "whole cycle": whole})
        cols = keep if best[0] == "13 windows" else whole
        lm = lda.MomentLDA(best[1]).fit(F[np.ix_(tr, cols)], y[tr])
        lda_pred[:, j] = lm.predict(F[np.ix_(dv, cols)]); lda_z.append(lda_logits(lm, F[np.ix_(dv, cols)]))

    # calibration: two fixed halves of the development runs
    ugd = np.unique(run[dv]); halfA = set(np.random.default_rng(CAL_SPLIT_SEED).permutation(ugd)[:len(ugd) // 2])
    half = np.array([0 if run[i] in halfA else 1 for i in dv])
    say(f"Calibration halves: {len(halfA)} and {len(ugd) - len(halfA)} development runs (fixed seed {CAL_SPLIT_SEED})")

    rng = np.random.default_rng(BOOT_SEED); ug = np.unique(run[dv]); pos = {g: np.flatnonzero(run[dv] == g) for g in ug}
    say(f"\n== CNN ({a.tag}) vs LDA on the development pool ({len(dv)} cycles, {len(ug)} runs) ==")
    results = {"sensors": sensors, "tag": a.tag, "torch": torch.__version__, "parts": {}}
    for j, t_ in enumerate(TARGETS):
        y = Y[dv, j].numpy()
        cnn = [s["dev_f1"][j] for s in per_seed]; trn = [s["train_f1"][j] for s in per_seed]
        l = f1(y, lda_pred[:, j])
        diffs = []
        for _ in range(N_BOOT):
            pick = np.concatenate([pos[g] for g in rng.choice(ug, len(ug))])
            diffs.append(np.mean([f1(y[pick], s["dev_pred"][pick, j]) for s in per_seed]) - f1(y[pick], lda_pred[pick, j]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        cm = sum(confusion_matrix(y, s["dev_pred"][:, j], labels=range(n_classes[j])) for s in per_seed)
        say(f"\n{t_} (grades {grades[j].tolist()})")
        say(f"  CNN dev macro-F1 per seed: {', '.join(f'{v:.3f}' for v in cnn)}; mean {np.mean(cnn):.3f}, range {min(cnn):.3f}-{max(cnn):.3f}")
        say(f"  CNN training-pool macro-F1 (mean over seeds): {np.mean(trn):.3f}")
        say(f"  LDA dev macro-F1: {l:.3f}")
        say(f"  CNN mean minus LDA: {np.mean(cnn) - l:+.3f}, paired 95% interval over runs [{lo:+.3f}, {hi:+.3f}]")
        say(f"  CNN confusion summed over {len(per_seed)} seeds (rows true, cols predicted):")
        for row in cm: say("    " + " ".join(f"{v:5d}" for v in row))
        ycal = Y[dv, j].numpy()
        cal = {"cnn_brier_raw": [], "cnn_brier_cal": [], "cnn_nll_raw": [], "cnn_nll_cal": [], "cnn_T_fulldev": []}
        for s in per_seed:
            z = s["dev_logits"][j]; pc = crossfit_calibrate(z, ycal, half)
            cal["cnn_brier_raw"].append(brier(softmax(z), ycal)); cal["cnn_brier_cal"].append(brier(pc, ycal))
            cal["cnn_nll_raw"].append(nll(z, ycal)); cal["cnn_nll_cal"].append(float(-np.log(pc[np.arange(len(ycal)), ycal] + 1e-12).mean()))
            cal["cnn_T_fulldev"].append(fit_T(z, ycal)); s.setdefault("cal_probs", []).append(pc)
        zl = lda_z[j]; plc = crossfit_calibrate(zl, ycal, half)
        cal.update({"lda_brier_raw": brier(softmax(zl), ycal), "lda_brier_cal": brier(plc, ycal),
                    "lda_nll_raw": nll(zl, ycal), "lda_nll_cal": float(-np.log(plc[np.arange(len(ycal)), ycal] + 1e-12).mean()),
                    "lda_T_fulldev": fit_T(zl, ycal)})
        lda_z[j] = (zl, plc)
        say(f"  Brier (lower is better), mean over seeds: CNN raw {np.mean(cal['cnn_brier_raw']):.3f} -> calibrated {np.mean(cal['cnn_brier_cal']):.3f}; "
            f"LDA raw {cal['lda_brier_raw']:.3f} -> calibrated {cal['lda_brier_cal']:.3f}")
        rel = {s_: float(np.mean([s["reliance"][s_][j] for s in per_seed])) for s_ in sensors}
        top = sorted(rel.items(), key=lambda kv: -kv[1])[:5]
        say("  CNN reliance (macro-F1 drop when shuffled, mean over seeds): " + ", ".join(f"{k} {v:+.3f}" for k, v in top))
        results["parts"][t_] = {"calibration": cal, "reliance": rel, "cnn_dev_f1": cnn, "cnn_train_f1": trn, "lda_dev_f1": l,
                                "diff_mean": float(np.mean(cnn) - l), "diff_ci95": [lo, hi], "confusion_sum": cm.tolist()}
    results["epochs"] = [s["epochs"] for s in per_seed]
    results["curves"] = [{"seed": s["seed"], "heldout_phase": s["curve_heldout_phase"], "retrain": s["curve_retrain"]} for s in per_seed]
    Path("probs").mkdir(exist_ok=True)
    cnn_store = {"dev_index": dv, "half": half}
    for s in per_seed:
        for j, t_ in enumerate(TARGETS):
            cnn_store[f"seed{s['seed']}_{t_}_logits"] = s["dev_logits"][j]
            cnn_store[f"seed{s['seed']}_{t_}_prob_cal"] = s["cal_probs"][j]
    np.savez(f"probs/cnn_{a.tag}_dev.npz", **cnn_store)
    lda_store = {"dev_index": dv, "half": half}
    for j, t_ in enumerate(TARGETS):
        lda_store[f"{t_}_logits"], lda_store[f"{t_}_prob_cal"] = lda_z[j]
    np.savez(f"probs/lda_{a.tag}_dev.npz", **lda_store)
    say("\nReading: an interval containing 0 means no measurable CNN-LDA difference on these runs.")
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/cnn_{a.tag}_dev.txt").write_text("\n".join(lines) + "\n")
    Path(f"reports/cnn_{a.tag}_dev.json").write_text(json.dumps(results, indent=1, default=float))
    say(f"Wrote reports/cnn_{a.tag}_dev.txt and .json, models/cnn_{a.tag}_seed*.pt, probs/cnn_{a.tag}_dev.npz, probs/lda_{a.tag}_dev.npz")
    say("Test-pool probabilities are not computed here; they are produced only by the final-evaluation script.")

if __name__ == "__main__":
    main()

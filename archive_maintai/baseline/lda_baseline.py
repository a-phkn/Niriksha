"""MaintAI Week 1: statistical-moment + Pearson + LDA/Mahalanobis baseline (development pool only).

Design (see plan doc, "Deep learning model 1"):
  [F] four moments (mean, std, skewness, kurtosis), Pearson selection, LDA + Mahalanobis
      (Goodarzi et al. 2023); 13 windows per cycle = whole cycle + 12 sections
      (Schuetze, Helwig, Schneider 2018, JSSS 7:359, same hydraulic rig).
  [D] the 12 sections are equal-length (published boundaries are not given);
      the whole-cycle-only feature set is tested against the 13-window set;
      the number of kept features k is chosen from a fixed grid;
      both choices use 5-fold cross-validation INSIDE the training pool with whole runs per fold.
The test pool is never read: only the 'train' and 'dev' lists of splits/frozen_pools.json are used.

Usage (from the MaintAI folder):  python3 baseline/lda_baseline.py
Creates: features/moments13.npz, reports/lda_dev.txt, reports/lda_dev.json
Needs: numpy, scikit-learn
"""
import json
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, confusion_matrix

DATA = Path("data")
SENSORS = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1",
           "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1"]
TARGETS = ["cooler", "valve", "pump", "accumulator"]
N_SEG = 12                       # equal-length sections; plus the whole cycle = 13 windows
MOMENTS = ["mean", "std", "skew", "kurt"]
K_GRID = [5, 10, 20, 50, 100, None]   # None = all features
N_FOLDS = 5
N_BOOT, BOOT_SEED = 2000, 3

lines = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)

def moments(x):
    """Four moments of one window. Zero-spread window -> skew = kurt = 0 (flagged)."""
    m = x.mean(); d = x - m; v = (d * d).mean()
    if v == 0:
        return m, 0.0, 0.0, 0.0, True
    sd = np.sqrt(v)
    return m, sd, (d ** 3).mean() / sd ** 3, (d ** 4).mean() / v ** 2, False

def extract():
    """Per sensor, per cycle: 13 windows x 4 moments, streamed line by line."""
    feats, names, flat = [], [], 0
    for s in SENSORS:
        rows = []
        with open(DATA / f"{s}.txt") as f:
            for line in f:
                x = np.array(line.split(), dtype=float)
                wins = [x] + np.array_split(x, N_SEG)
                r = []
                for w in wins:
                    *vals, z = moments(w); r += vals; flat += z
                rows.append(r)
        feats.append(np.array(rows))
        names += [f"{s}_w{w}_{m}" for w in range(N_SEG + 1) for m in MOMENTS]
    return np.hstack(feats), names, flat

class MomentLDA:
    """Standardise -> Pearson top-k against grade rank -> LDA -> Mahalanobis to grade centres."""
    def __init__(self, k): self.k = k
    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0); self.sd[self.sd == 0] = 1
        Z = (X - self.mu) / self.sd
        yc = y - y.mean()
        r = np.abs((Z * yc[:, None]).sum(0) / (np.sqrt((Z ** 2).sum(0)) * np.sqrt((yc ** 2).sum()) + 1e-12))
        k = Z.shape[1] if self.k is None else min(self.k, Z.shape[1])
        self.keep = np.argsort(-r)[:k]
        self.lda = LinearDiscriminantAnalysis(solver="svd").fit(Z[:, self.keep], y)
        P = self.lda.transform(Z[:, self.keep])
        self.classes = np.unique(y)
        self.centres = np.array([P[y == c].mean(0) for c in self.classes])
        W = sum(np.cov((P[y == c] - self.centres[i]).T, bias=True).reshape(P.shape[1], P.shape[1]) * (y == c).sum()
                for i, c in enumerate(self.classes)) / len(y)
        self.Winv = np.linalg.pinv(np.atleast_2d(W))
        return self
    def predict(self, X):
        P = self.lda.transform(((X - self.mu) / self.sd)[:, self.keep])
        d = np.stack([np.einsum("ij,jk,ik->i", P - c, self.Winv, P - c) for c in self.centres], 1)
        return self.classes[d.argmin(1)]

def macro_f1(y, p): return f1_score(y, p, average="macro")

def cv_choose(X, y, groups, col_sets):
    """Pick (feature set, k) by grouped 5-fold CV inside the training pool."""
    best, table = None, []
    for set_name, cols in col_sets.items():
        for k in K_GRID:
            if k is not None and k >= len(cols): continue
            scores = []
            for tr, va in GroupKFold(N_FOLDS).split(X, y, groups):
                m = MomentLDA(k).fit(X[np.ix_(tr, cols)], y[tr])
                scores.append(macro_f1(y[va], m.predict(X[np.ix_(va, cols)])))
            s = float(np.mean(scores)); table.append((set_name, k, s))
            if best is None or s > best[2]: best = (set_name, k, s)
    return best, table

def boot_runs(y, p, groups):
    """95% interval for macro-F1, resampling whole runs."""
    rng = np.random.default_rng(BOOT_SEED); ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        vals.append(macro_f1(y[pick], p[pick]))
    return np.percentile(vals, [2.5, 97.5])

def main():
    split = json.load(open("splits/frozen_pools.json"))
    assert split["frozen"] and split["test_sha256_12"] == "d99c178bcd32"
    tr_i, dv_i = np.array(split["train"]), np.array(split["dev"])     # test list deliberately not read
    prof = np.loadtxt(DATA / "profile.txt").astype(int)
    # run id per cycle (same definition as the audit): consecutive cycles with identical 4 labels
    run = np.concatenate([[0], np.cumsum(np.any(prof[1:, :4] != prof[:-1, :4], 1))])

    cache = Path("features/moments13.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=False); F, names = z["F"], list(z["names"])
        say(f"Loaded cached features {F.shape}")
    else:
        F, names, flat = extract()
        cache.parent.mkdir(exist_ok=True); np.savez(cache, F=F, names=np.array(names))
        say(f"Extracted features {F.shape}; zero-spread windows (skew/kurt set to 0): {flat}")
    whole = [i for i, n in enumerate(names) if "_w0_" in n]
    allc = list(range(F.shape[1]))
    say(f"Feature sets: 13 windows = {len(allc)} features; whole cycle only = {len(whole)} features")
    say(f"Pools used: train {len(tr_i)} cycles ({len(np.unique(run[tr_i]))} runs), "
        f"dev {len(dv_i)} cycles ({len(np.unique(run[dv_i]))} runs); test not read")

    results = {"all_sensors": {}, "single_sensor": {}}
    say("\n== All 14 physical sensors ==")
    for j, t in enumerate(TARGETS):
        grades = np.unique(prof[:, j]); y = np.searchsorted(grades, prof[:, j])   # rank 0..n-1
        best, table = cv_choose(F[tr_i], y[tr_i], run[tr_i], {"13 windows": allc, "whole cycle": whole})
        cols = allc if best[0] == "13 windows" else whole
        m = MomentLDA(best[1]).fit(F[np.ix_(tr_i, cols)], y[tr_i])
        p = m.predict(F[np.ix_(dv_i, cols)])
        f1 = macro_f1(y[dv_i], p); lo, hi = boot_runs(y[dv_i], p, run[dv_i])
        cm = confusion_matrix(y[dv_i], p, labels=range(len(grades)))
        say(f"\n{t} (grades {list(grades)}; chance macro-F1 about {1 / len(grades):.2f})")
        say("  CV inside train (mean macro-F1): " + "; ".join(f"{s}, k={k or 'all'}: {v:.3f}" for s, k, v in table))
        say(f"  chosen: {best[0]}, k={best[1] or 'all'}")
        say(f"  DEV macro-F1 {f1:.3f}  95% interval (runs resampled) [{lo:.3f}, {hi:.3f}]")
        say("  confusion (rows true, cols predicted, grade order as above):")
        for row in cm: say("    " + " ".join(f"{v:4d}" for v in row))
        results["all_sensors"][t] = {"grades": grades.tolist(), "set": best[0], "k": best[1],
                                     "cv": table, "dev_macro_f1": f1, "dev_ci95": [lo, hi], "confusion": cm.tolist()}

    say("\n== Single sensors (dev macro-F1; each sensor's own 13-window or whole-cycle set, chosen by CV in train) ==")
    say("sensor " + " ".join(f"{t:>12s}" for t in TARGETS))
    for si, s in enumerate(SENSORS):
        row = []
        for j, t in enumerate(TARGETS):
            grades = np.unique(prof[:, j]); y = np.searchsorted(grades, prof[:, j])
            sc = [i for i, n in enumerate(names) if n.startswith(s + "_")]
            sw = [i for i in sc if "_w0_" in names[i]]
            best, _ = cv_choose(F[tr_i], y[tr_i], run[tr_i], {"13 windows": sc, "whole cycle": sw})
            cols = sc if best[0] == "13 windows" else sw
            p = MomentLDA(best[1]).fit(F[np.ix_(tr_i, cols)], y[tr_i]).predict(F[np.ix_(dv_i, cols)])
            f1 = macro_f1(y[dv_i], p); row.append(f1)
            results["single_sensor"].setdefault(s, {})[t] = {"dev_macro_f1": f1, "set": best[0], "k": best[1]}
        say(f"{s:6s} " + " ".join(f"{v:12.3f}" for v in row))

    say("\nThese are development-pool results for a baseline in the published style; they do not replicate")
    say("the 1% figure in Goodarzi et al., which used a random split and the accumulator only.")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/lda_dev.txt").write_text("\n".join(lines) + "\n")
    Path("reports/lda_dev.json").write_text(json.dumps(results, indent=1, default=float))
    say("Wrote reports/lda_dev.txt and reports/lda_dev.json")

if __name__ == "__main__":
    main()

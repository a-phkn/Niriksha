"""Niriksha: XGBoost quantile reference model. Run in the niriksha-xgb environment (no PyTorch).
Uses train.py's own data, split, per-car scaling and lagged-input functions, so XGBoost gets exactly
the same data as the other models. Quantile regression (5th/50th/95th percentiles) with early stopping
on the tuning slice. Settings: XGBoost defaults except those listed below (our choices).
Usage: python -B train/xgb_train.py --fold 0 --target eLoad --seed 0
"""
import argparse, os, sys, time
import numpy as np, xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=0); ap.add_argument("--target", default="eLoad")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--window", type=int, default=30)
ap.add_argument("--stride", type=int, default=1); ap.add_argument("--out", default="results")
ap.add_argument("--rounds", type=int, default=1000); ap.add_argument("--early", type=int, default=20)
a = ap.parse_args()
X, car, ti, idx, F, Y, MU, SD, _ = T.setup(a)
A = {p: T.lagged(F, idx[p], a.window) for p in idx}
t0 = time.time()
m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(T.Q), tree_method="hist",
                     n_estimators=a.rounds, learning_rate=0.1, max_depth=6, random_state=a.seed,
                     early_stopping_rounds=a.early, n_jobs=os.cpu_count())
m.fit(A["train"], Y[idx["train"]], eval_set=[(A["tune"], Y[idx["tune"]])], verbose=False)
preds = {p: np.sort(m.predict(A[p]), 1) for p in ("cal", "test")}     # quantile order enforced
T.save(a, "xgb", X, car, ti, idx, preds, MU, SD,
       {"xgboost": xgb.__version__, "best_iteration": int(m.best_iteration), "rounds_max": a.rounds,
        "early_stopping_rounds": a.early, "learning_rate": 0.1, "max_depth": 6,
        "train_seconds": round(time.time() - t0, 1), "train_windows": int(len(idx["train"]))})

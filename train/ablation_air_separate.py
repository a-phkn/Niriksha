"""Planned ablation "Load and airflow hidden separately" (team brief, Ablation studies: 4 extra training runs,
question: how much does their definitional link inflate accuracy?).

One run per fold: the per-reading temporal CNN for engine load (train.py stage `dl`, seed 0, Mac GPU), identical to the
existing results/fold*/cnn_eLoad_W30_s0 runs in every respect except one: airflow is NOT hidden when predicting load
(HIDE["eLoad"] = ["eLoad"] instead of ["eLoad", "maf"]). The difference in error is the effect of seeing airflow.
Stated deviation: the brief runs ablations on the primary CNN; here the per-reading CNN is used because it gives an
exact one-change comparison against an existing run, without editing the frozen masked-model code.
train/train.py is not modified; results go to results_airsep/ (nothing in results/ is touched).
Usage: caffeinate -i /opt/anaconda3/envs/niriksha/bin/python -B train/ablation_air_separate.py 0 1 2 3
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train as T
T.HIDE["eLoad"] = ["eLoad"]                     # the one change: airflow stays visible when load is predicted
for fold in [int(x) for x in sys.argv[1:]]:
    out = os.path.join(T.ROOT, "results_airsep", f"fold{fold}", "cnn_eLoad_W30_s0.json")
    if os.path.exists(out): print("skip (done): fold", fold); continue
    a = argparse.Namespace(stage="dl", fold=fold, target="eLoad", model="cnn", seed=0, window=30, device="mps",
                           threads=2, stride=1, max_epochs=T.MAX_EPOCHS, out="results_airsep")
    T.dl(a)

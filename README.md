# Niriksha

**Uncertainty-Aware Deep Learning for Vehicle Health Monitoring in Indian Driving Conditions** (based on the MoodDrive proposal)

**Live demo dashboard:** [a-phkn.github.io/Niriksha/dashboard](https://a-phkn.github.io/Niriksha/dashboard/) (replay of saved test drives, not a live car)

Niriksha (Sanskrit *nirīkṣaṇa*, "observation, inspection") is a deep-learning monitor for car engine readings read through the OBD port.
A masked temporal model (temporal CNN, with a GRU comparison) predicts a hidden reading (engine load, throttle or airflow) from the other
readings and recent driving history, gives a calibrated range, and raises an alert in Kannada, Hindi or English when the real reading stays
outside that range. The project evaluates prediction accuracy, range reliability and alert rate on cars never seen in training.

## Folder layout

| Folder / file | Contents |
| --- | --- |
| `data_levin/` | Raw LEVIN CSVs, one per car. Never modified. |
| `audit/levin_audit.py` | Data audit (read-only on raw data). |
| `reports/levin_audit.txt` | Audit results: usable hours, frozen-logger checks, file hashes. |
| `prep/build_clean.py` | Phase 1 step 1: clean dataset and frozen car-wise folds. |
| `data_clean/` | Output of step 1: `car_<id>.csv` files and `folds.json`. |
| `reports/clean_summary.txt` | Dataset summary table, folds and output hashes. |
| `pilot/pilot.py` | Phase 1 step 2: pilot on fold-0 training cars (ridge vs temporal CNN). Results in `pilot/results_full/`, report `reports/pilot_full.txt`. |
| `alerts/` | Phase 1 step 3: English, Hindi and Kannada alert templates with an automatic fact-check. Examples in `reports/alert_examples.txt`. |
| `archive_maintai/` | Earlier MaintAI work (UCI hydraulic data, models, reports). Kept for reference. |

## Environments

Two conda environments, kept separate because PyTorch (pip) and conda-forge XGBoost each load their own
OpenMP library; loading both in one process aborts with "OMP: Error #15". Do not use KMP_DUPLICATE_LIB_OK.

```bash
# deep learning: CNN, GRU, pilot, checks
conda create -n niriksha python=3.11 -y
conda activate niriksha
pip install torch==2.7.1 numpy==2.4.6

# XGBoost reference model only (no PyTorch)
conda create -n niriksha-xgb -c conda-forge python=3.11 xgboost=3.4.2 numpy=2.4.6 -y
```

Verified 27 Oct 2026: the `niriksha` environment reproduces the pilot GPU result exactly
(engine load, 30 s window, seed 0: MAE 12.913748741149902). The older `maintai` environment no longer runs PyTorch.

Scaling (measured, `reports/scaling_check.txt`): per-car scaling from each car's first 30 minutes (never scored)
lowered unseen-car error in 9 of 9 cases (mean -29.7%) and is used for all models in Phase 2.

Devices (measured, `pilot/timing_mac.json`, `pilot/timing_mac_gru.json`): temporal CNN on the Mac GPU (`--device mps`,
~62,000 windows/s); GRU on the CPU with 2 threads (~32,000 windows/s; slower on the GPU at ~11,000/s because it reads
each window step by step).

## How to run

```bash
conda activate niriksha
cd ~/Desktop/Niriksha
python3 -B prep/build_clean.py                                   # step 1: clean data + folds (~1 min)
python -B pilot/pilot.py all --stride 1 --out pilot/results_full --report pilot_full.txt   # step 2: pilot (CPU)
python -B pilot/pilot.py cnn --target eLoad --window 30 --stride 1 --device mps --seed 0 --out pilot/results_mps_a   # one model on the GPU
python -B pilot/timing.py --label mac                             # timing test (add --gru for the GRU)
python -B pilot/scaling_check.py --device mps                     # pooled vs per-car warm-up scaling (~8 min)
python3 -B alerts/alerts.py                                       # step 3: alert messages + fact-check
python3 -B alerts/fill_real.py                                    # item 10: messages from real alerts (needs results/)
```

Training (Phase 1 item 5 onward). `run_fold.sh` switches environments itself, so it can start from any terminal in the project folder:

```bash
caffeinate -i bash train/run_fold.sh 0 0       # fold 0, seed 0: masked CNN + GRU, XGBoost, linear models, ablations
caffeinate -i bash train/run_fold.sh 0 1 2     # fold 0, seeds 1 and 2
DRY=1 bash train/run_fold.sh 1 0 1 2           # print what a fold would run, without running it
```

- `train/train.py masked` is the main model (one masked model per fold); `dl` is one model per reading (H3 comparison).
- Every masked run checks for leakage: shifting the hidden readings must not change any prediction, or the run stops.
- Analysis: `analysis/phase1_analysis.py results`, `analysis/extra_checks.py`, `analysis/alert_rule.py . select` / `. 45 percar`, `analysis/alert_detail.py .`; output in `reports/phase1_results.txt`.
- `results/fold0_v1/` keeps the first fold 0 run (27 Oct 2026, before the corrections in the team brief).

## Phase 2 (19 Nov – 1 Dec 2026)

All scripts read saved results only, unless marked "trains". Run from the project folder.
Environments: E = `/opt/anaconda3/envs/niriksha` (PyTorch), X = `/opt/anaconda3/envs/niriksha-xgb` (SciPy),
B = `/opt/anaconda3/bin/python` (PyTorch + matplotlib, for figures and the demo).

| Script | Env | Output (reports/) | What it does |
| --- | --- | --- | --- |
| `analysis/fault_injection.py .` | X | `phase2_faults.txt` | 5/10/20% faults (additional analysis) |
| `analysis/fault_sweep.py .` | X | `phase2_fault_sweep.txt` | fault-size sweep 10–100% |
| `analysis/fault_original_plan.py .` | X | `phase2_faults_original_plan.txt` | OFFICIAL secondary result (the brief's fault plan) |
| `analysis/fault_metrics.py .` | X | `phase2_fault_metrics.txt` | recall, precision, F, ROC-AUC, PR-AUC |
| `analysis/posthoc_cnn_xgb.py .` | X | `phase2_posthoc_cnn_xgb.txt` | post-hoc: CNN vs XGBoost, equal alert rates |
| `analysis/alert_rate_models.py .` | E | `alert_rate_models.txt` | alerts per hour, every model |
| `analysis/names_right_reading.py .` | E | `names_right_reading.txt` | does the alert name the damaged reading |
| `train/ablation_air_separate.py 0 1 2 3` | E | `results_airsep/` | TRAINS: load CNN with airflow visible (4 runs) |
| `analysis/air_separate_compare.py .` | X | `ablation_air_separate.txt` | that ablation vs the existing run |
| `analysis/stopgo_gate.py .` | E | `stopgo_gate.txt` | post-hoc: pause monitoring while stopped |
| `analysis/cusum_feasibility.py .` | E | (diagnostic) | CUSUM check, dropped |
| `analysis/drift_monitor.py .` | E | `drift_monitor.txt` | post-hoc: long-window drift check (future work) |

Other result folders: `results_xgb5000/` (XGBoost re-run, 5,000 rounds), `results_xgb20000/` (fold 3 load only).

Saved predictions (`*.npz`, about 5 GB) are not in the git repository; the trained masked-model weights
(`results/fold*/m*_W30_s*.pt`, 720 KB) are. To regenerate the predictions, run `train/run_fold.sh` (hours); the demo and
the analysis scripts above need them. The raw LEVIN data (`data_levin/`) is not included either: see the credit below.
For the final presentation: `demo/monitor_demo.py`, `analysis/make_figures.py`, `analysis/baseline_table.py` (env B).

### Dashboard (demo replay)
`dashboard/index.html` replays saved test drives of unseen cars (43, 12, 4) with and without an injected sensor fault:
expected range vs measured value, 45 s alert rule, short fact-checked alert in English, Hindi or Kannada, alert sound.
It is a replay of saved test results, not a live car. Open the file in a browser; nothing to install.
Its data (`dashboard/data/`) comes from `demo/monitor_demo.py --fold F --car C [--fault reading:kind:size] --export`.
The scripts added on 1 Dec (posthoc_cnn_xgb, alert_rate_models, names_right_reading, air_separate_compare,
stopgo_gate) print a check line that must reproduce an earlier result before their new numbers are used.

## Data credit and licence

LEVIN Vehicle Telematics Data by Yuñ Solutions (Pune), https://github.com/YunSolutions/levin-openData.
Licensed CC BY-NC-SA per its README (non-commercial use, credit the source, share derived data under the same licence).
The collection location of the vehicles is not documented; no claim is made that the data was recorded on Indian roads.

## Project documents

- Team brief: https://claude.ai/artifact/PpjcwKJSNfK1no7KDxrX6y
- Data audit: `reports/levin_audit.txt`

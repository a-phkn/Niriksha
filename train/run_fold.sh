#!/usr/bin/env bash
# Niriksha: run one fold for the given seeds, every model, on the Mac (one environment = comparable results).
#   bash train/run_fold.sh 0 0          -> fold 0, seed 0
#   bash train/run_fold.sh 0 1 2        -> fold 0, seeds 1 and 2
# Seed 0 also runs the ablations (plan: ablations use the primary CNN with one seed):
#   no-history masked CNN, and one CNN per reading (the "separate models" arm of H3).
# Safe to re-run: a run whose result file exists is skipped. DRY=1 only prints the commands.
set -euo pipefail
cd "$(dirname "$0")/.."
FOLD=${1:?usage: bash train/run_fold.sh FOLD SEED [SEED ...]}; shift; SEEDS=("${@:-0}")
OUT=results; LOG="$OUT/fold$FOLD/run_log.txt"; mkdir -p "$OUT/fold$FOLD"
[ "${DRY:-0}" = 1 ] && LOG=/dev/null
run() {  # run <env> <result-tag> <command...>
  local envname=$1 tag=$2; shift 2
  if [ -f "$OUT/fold$FOLD/$tag.json" ]; then echo "skip (done): $tag" | tee -a "$LOG"; return; fi
  echo "=== $(date '+%H:%M:%S') start $tag [$envname]" | tee -a "$LOG"
  if [ "${DRY:-0}" = 1 ]; then echo "conda run --no-capture-output -n $envname $*"; return; fi
  conda run --no-capture-output -n "$envname" "$@" 2>&1 | tee -a "$LOG"
}
if [ "${DRY:-0}" != 1 ]; then
  conda run -n niriksha python -c "import torch,sys; ok=torch.backends.mps.is_available(); print('MPS available:',ok); sys.exit(0 if ok else 1)" \
    || { echo "STOP: Mac GPU (MPS) not available in niriksha"; exit 1; }
  conda run -n niriksha-xgb python -c "import xgboost; print('xgboost', xgboost.__version__)" \
    || { echo "STOP: xgboost missing in niriksha-xgb"; exit 1; }
  [ -f train/cache/all.npz ] || conda run --no-capture-output -n niriksha python -B train/train.py prep
fi
C="--fold $FOLD"
for S in "${SEEDS[@]}"; do
  # main model first: if anything is wrong it shows up in minutes
  run niriksha mcnn_eLoad_W30_s$S python -B train/train.py masked --model cnn --device mps $C --seed $S --out $OUT
  run niriksha mgru_eLoad_W30_s$S python -B train/train.py masked --model gru --device cpu --threads 2 $C --seed $S --out $OUT
  for T in eLoad tPos maf; do
    run niriksha-xgb xgb_${T}_W30_s$S  python -B train/xgb_train.py $C --target $T --seed $S --out $OUT
    run niriksha     linq_${T}_W30_s$S python -B train/train.py linear $C --target $T --seed $S --threads 2 --out $OUT
  done
  if [ "$S" = 0 ]; then
    run niriksha mcnn_eLoad_W1_s0 python -B train/train.py masked --model cnn --device mps --window 1 $C --seed 0 --out $OUT
    for T in eLoad tPos maf; do
      run niriksha cnn_${T}_W30_s0 python -B train/train.py dl --model cnn --device mps $C --target $T --seed 0 --out $OUT
    done
  fi
done
echo "=== $(date '+%H:%M:%S') fold $FOLD seeds ${SEEDS[*]} finished. Results in $OUT/fold$FOLD/" | tee -a "$LOG"

#!/usr/bin/env bash
# Training for an UNKNOWN map: getting stuck is counted from the last new cell the robot entered
# (tb3-train --explore), not from the true path to the goal, which a robot without a map can't know.
# Both runs continue the same model on the last stage; the only difference is the bonus for new cells.
#
#   bash scripts/train_explore.sh              both runs, one after another (2 x 10M steps, ~7 h)
#   bash scripts/train_explore.sh bonus        only the run with the bonus for new cells
#   bash scripts/train_explore.sh nobonus      only the reference without it
#   STEPS=6000000 bash scripts/train_explore.sh      another number of steps
#
#   nohup bash scripts/train_explore.sh > explore.log 2>&1 &      then: tail -f explore.log
#
# After each training: benchmark on the new maps (scripts/bench_new_maps.sh), results in
# tests/benchmark/_seed30000/. Finished runs are skipped. A run stopped DURING training must be
# deleted first: rm -r runs/explore_<name>
set -u
cd "$(dirname "$0")/.."

INIT=${INIT:-runs/csw_stallend75_s4_cont/best_model.zip}
STEPS=${STEPS:-10000000}     # per run, more steps on top of the model's own (~1070 steps/s on the 8-core PC, plus evaluations)
N_ENVS=${N_ENVS:-8}
N_STEPS=${N_STEPS:-4864}     # 8 x 4864 = 38,912 samples per PPO update, as in the earlier csw runs
SEED=${SEED:-2}
# A collision must cost more than the worst way to get stuck (here -47.8), or crashing is the way out
REWARD="stall_end=-25 collision=-100"
PY=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

[ -x "$PY" ] || { echo "ERROR: $PY not found, create the venv first (see README)"; exit 1; }
[ -f "$INIT" ] || { echo "ERROR: model $INIT not found"; exit 1; }
selected=("$@")
[ $# -eq 0 ] && selected=(bonus nobonus)
for name in "${selected[@]}"; do
  case $name in bonus | nobonus) ;; *) echo "Unknown run: $name (use: bonus, nobonus)"; exit 1 ;; esac
done

mkdir -p runs/_logs
for name in "${selected[@]}"; do
  run=explore_$name
  bonus=2; [ "$name" = nobonus ] && bonus=0
  if [ -f "runs/$run/final_model.zip" ]; then
    echo "=== $run: already trained"
  else
    echo "=== $run: training, start $(date '+%F %T'), log: runs/_logs/$run.log"
    # shellcheck disable=SC2086
    if ! $PY -m tb3_nav.train_ppo --init-model "$INIT" --run-name "$run" --explore --stage -1 \
        --reward $REWARD explore=$bonus --timesteps "$STEPS" --seed "$SEED" \
        --n-envs "$N_ENVS" --n-steps "$N_STEPS" --batch-size 256 \
        --save-freq 1000000 --eval-freq 1000000 --eval-episodes 30 > "runs/_logs/$run.log" 2>&1; then
      echo "!!! $run: training failed:"; tail -5 "runs/_logs/$run.log"
      continue
    fi
  fi
  bash scripts/bench_new_maps.sh "$run" "$run/best"
done
echo "=== all finished $(date '+%F %T'): tests/benchmark/_seed30000/comparison.png"

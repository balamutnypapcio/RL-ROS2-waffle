#!/usr/bin/env bash
# Reward sweep of the NEW reward (continuous path progress + stall penalty / stall end) with the
# 5x5 visit map, as in cs_vm5_s0. Every variant changes ONE thing against the control, is trained
# FROM SCRATCH and benchmarked. The queue runs seed by seed (all variants with seed 0, then seed 1, ...),
# so whenever it is stopped, the finished seeds are complete for every variant.
#
#   bash scripts/cs_sweep.sh                       list the variants and what is done
#   tmux new -s csw 'bash scripts/cs_sweep.sh all' run everything (6 runs at once, ~30 cores)
#   SEEDS="0 1" bash scripts/cs_sweep.sh control vm0
#   touch runs/_logs/csw_STOP                     stop starting new runs (running ones finish)
#
# Run names: csw_<variant>_s<seed>. A finished run (benchmark exists) is skipped, so the script can be
# stopped and started again: a run without final_model.zip is trained again from scratch, a run with
# final_model.zip but no benchmark only gets the benchmark.
#
# Settings = cs_vm5_s0 except the number of environments: N_ENVS envs per run with
# n_steps = 38912 / N_ENVS, so every PPO update has 38,912 samples as in cs_vm5_s0 (19 x 2048) and
# the run makes the same 90 updates in 3.5M steps. 4 envs per run use the cores ~2x better than 19
# (panamint: ~44 vs ~21 steps/s per core, the single-thread PPO update limits large runs).
# Time (panamint, 4 envs ~240 steps/s): ~4 h training + ~15 min evaluation and benchmark per run;
# 6 runs at once -> one seed of all 16 variants in ~11-12 h.
# Disk: no checkpoints, ~5 MB per run (models, plots, benchmark).
set -u
cd "$(dirname "$0")/.."

PREFIX=csw
STEPS=${STEPS:-3500000}
STARTS=(0 225000 450000 1050000 1800000)  # as cs_vm5_s0; minimum starts, a stage also needs 50% success
JOBS=${JOBS:-6}
N_ENVS=${N_ENVS:-4}
SEEDS=(${SEEDS:-0 1 2 3 4 5 6 7 8 9})
SAMPLES=38912                             # samples per PPO update in cs_vm5_s0 (19 envs x 2048)
BATCH=256
STOP=runs/_logs/${PREFIX}_STOP
MAX_FAILED=${MAX_FAILED:-4}               # stop starting runs after this many failures (e.g. disk quota)
PY=.venv/bin/python

die() { echo "ERROR: $*" >&2; exit 1; }
[ $((SAMPLES % N_ENVS)) -eq 0 ] || die "N_ENVS=$N_ENVS does not divide $SAMPLES"
N_STEPS=$((SAMPLES / N_ENVS))
[ $((SAMPLES % BATCH)) -eq 0 ] || die "batch $BATCH does not divide $SAMPLES"

COMMON=(--timesteps "$STEPS" --n-envs "$N_ENVS" --n-steps "$N_STEPS" --batch-size "$BATCH"
        --stage-starts "${STARTS[@]}" --visit-map 5
        --save-freq 1000000000 --eval-freq 1000000 --eval-episodes 10)

# One thread per process: with many processes, more threads only fight for the cores
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

# name | extra tb3-train arguments (after COMMON, so they win) | description
# Defaults (nav_env.REWARD): progress 10, time -0.01, goal 30, collision -50, proximity -0.1,
# stall -0.02, stall_end -25. Worst stall cost -35.8; coll15 and stallend75 make a crash the cheaper
# way out (nav_env prints a warning), that is part of the test.
VARIANTS=(
  "control||no change (reference)"
  "vm0|--visit-map 0|no visit map (memory off, 42 inputs)"
  "progress3|--reward progress=3|progress 10 -> 3"
  "progress30|--reward progress=30|progress 10 -> 30"
  "goal10|--reward goal=10|goal 30 -> 10"
  "goal100|--reward goal=100|goal 30 -> 100"
  "coll15|--reward collision=-15|collision -50 -> -15"
  "coll150|--reward collision=-150|collision -50 -> -150"
  "time0|--reward time=0|time -0.01 -> 0 (off)"
  "time0.03|--reward time=-0.03|time -0.01 -> -0.03"
  "prox0|--reward proximity=0|proximity -0.1 -> 0 (off)"
  "prox0.3|--reward proximity=-0.3|proximity -0.1 -> -0.3"
  "stall0|--reward stall=0|stall penalty -0.02 -> 0 (off, stall end stays)"
  "stall0.06|--reward stall=-0.06|stall penalty -0.02 -> -0.06"
  "stallend8|--reward stall_end=-8|stall end -25 -> -8"
  "stallend75|--reward stall_end=-75|stall end -25 -> -75"
)

run_name() { echo "${PREFIX}_$1_s$2"; }
done_run() { [ -f "tests/benchmark/$(run_name "$1" "$2")/summary.json" ]; }

list_variants() {
  echo "Variants ($STEPS steps, $N_ENVS envs x n_steps $N_STEPS, seeds ${SEEDS[*]}), done seeds in []:"
  for v in "${VARIANTS[@]}"; do
    IFS='|' read -r name _ desc <<< "$v"
    done_seeds=""
    for s in "${SEEDS[@]}"; do done_run "$name" "$s" && done_seeds+="$s "; done
    printf "  %-11s %-52s [%s]\n" "$name" "$desc" "${done_seeds% }"
  done
  echo "Usage: bash $0 all | <name> [<name> ...]     stop: touch $STOP"
}

[ $# -eq 0 ] && { list_variants; exit 0; }
if [ "$1" = "all" ]; then
  selected=(); for v in "${VARIANTS[@]}"; do selected+=("${v%%|*}"); done
else
  selected=("$@")
fi
for name in "${selected[@]}"; do      # check all names first, a typo must not stop half of the sweep
  found=0; for v in "${VARIANTS[@]}"; do [ "${v%%|*}" = "$name" ] && found=1; done
  [ $found -eq 0 ] && { echo "Unknown variant: $name"; list_variants; exit 1; }
done
[ -x "$PY" ] || die "$PY not found: create the venv first (see README)"
mkdir -p runs/_logs
rm -f "$STOP"

run_variant() {   # <name> <seed>
  local name=$1 seed=$2 extra="" run log
  run=$(run_name "$name" "$seed")
  log=runs/_logs/$run.log
  for v in "${VARIANTS[@]}"; do [ "${v%%|*}" = "$name" ] && IFS='|' read -r _ extra _ <<< "$v"; done
  if [ ! -f "runs/$run/final_model.zip" ]; then
    rm -rf "runs/$run"                # a run stopped during training starts again
    echo "=== $run: start $(date '+%a %T') (seed $seed $extra), log: $log"
    # nice: shared machine, other users' jobs go first
    # shellcheck disable=SC2086
    if ! nice -n 10 $PY -m tb3_nav.train_ppo "${COMMON[@]}" --run-name "$run" --seed "$seed" $extra > "$log" 2>&1; then
      echo "!!! $run: training failed, see $log"; touch "runs/_logs/$run.failed"; return 1
    fi
  fi
  if nice -n 10 $PY -m tb3_nav.benchmark "runs/$run/final_model.zip" --name "$run" --workers "$N_ENVS" >> "$log" 2>&1; then
    echo "=== $run: done $(date '+%a %T')"; rm -f "runs/_logs/$run.failed"
  else
    echo "!!! $run: benchmark failed, see $log"; touch "runs/_logs/$run.failed"; return 1
  fi
}

echo "=== $PREFIX sweep: $(date '+%F %T'), ${#selected[@]} variants x ${#SEEDS[@]} seeds, $JOBS at once"
for seed in "${SEEDS[@]}"; do          # all variants with seed 0 first, then seed 1, ...
  for name in "${selected[@]}"; do
    done_run "$name" "$seed" && continue
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done   # at most JOBS runs at once
    if [ -f "$STOP" ]; then echo "=== $STOP found: no new runs, waiting for the running ones"; break 2; fi
    n_failed=$(find runs/_logs -name "${PREFIX}_*.failed" | wc -l)
    if [ "$n_failed" -ge "$MAX_FAILED" ]; then echo "!!! $n_failed runs failed: stopped (disk quota? see runs/_logs/*.failed)"; break 2; fi
    run_variant "$name" "$seed" &
    sleep 5                            # do not start all runs in the same second
  done
done
wait
$PY -m tb3_nav.benchmark --compare-only > /dev/null   # benchmarks finishing together may race on comparison.csv
echo "=== $PREFIX sweep finished $(date '+%F %T')"

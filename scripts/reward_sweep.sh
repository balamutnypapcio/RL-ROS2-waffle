#!/usr/bin/env bash
# Reward sweep: every variant is trained FROM SCRATCH with ONE reward weight changed
# (x3 up, /3 down, or 0 for the small penalties), then benchmarked.
# At most JOBS variants run at the same time, each with N_ENVS environments,
# so the sweep uses about JOBS * (N_ENVS + 1) cores (shared machine: keep it polite).
#
#   bash scripts/reward_sweep.sh                                    list the variants
#   JOBS=4 N_ENVS=4 bash scripts/reward_sweep.sh control goal100    run these (~20 cores)
#   JOBS=8 N_ENVS=4 bash scripts/reward_sweep.sh all                run all (~40 cores)
#
# Defaults (nav_env.REWARD): progress=10 time=-0.01 goal=30 collision=-50 proximity=-0.1
# Compare every variant with control; control vs control_s1 (other seed) = seed noise.
# Variants whose benchmark exists are skipped (stopped during training: rm -r runs/<run> first).
set -u
cd "$(dirname "$0")/.."

PREFIX=rw
STEPS=2000000
STARTS=(0 150000 300000 700000 1200000)   # short curriculum, one start per stage in STAGES
JOBS=${JOBS:-4}
N_ENVS=${N_ENVS:-4}
SEEDS=(${SEEDS:-0})
COMMON=(--timesteps "$STEPS" --n-envs "$N_ENVS" --stage-starts "${STARTS[@]}"
        --save-freq 500000 --eval-freq 500000 --eval-episodes 10)

# One thread per process: with many processes, more threads only fight for the cores
# (panamint, 8 envs: 66 -> 360 steps/s).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

# name | extra tb3-train arguments | description
VARIANTS=(
  "control||no change (reference)"
  "control_s1||no change, other seed (seed noise)"
  "progress3|--reward progress=3|progress 10 -> 3"
  "progress30|--reward progress=30|progress 10 -> 30"
  "goal10| --reward goal=10|goal bonus 30 -> 10"
  "goal100|--reward goal=100|goal bonus 30 -> 100"
  "coll15|--reward collision=-15|collision -50 -> -15"
  "coll150|--reward collision=-150|collision -50 -> -150"
  "time0|--reward time=0|time penalty -0.01 -> 0 (off)"
  "time0.03|--reward time=-0.03|time penalty -0.01 -> -0.03"
  "prox0|--reward proximity=0|proximity penalty -0.1 -> 0 (off)"
  "prox0.3|--reward proximity=-0.3|proximity penalty -0.1 -> -0.3"
)

list_variants() {
  echo "Variants ($STEPS steps each, from scratch):"
  for v in "${VARIANTS[@]}"; do
    IFS='|' read -r name _ desc <<< "$v"
    mark="   "; [ -f "tests/benchmark/${PREFIX}_$name/summary.json" ] && mark="[x]"
    printf "  %s %-11s %s\n" "$mark" "$name" "$desc"
  done
  echo "[x] = already done.  Usage: JOBS=4 N_ENVS=4 bash $0 <name> [<name> ...] | all"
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

PY=.venv/bin/python
mkdir -p runs/_logs

run_name() { if [ "$2" = 0 ]; then echo "${PREFIX}_$1"; else echo "${PREFIX}_$1_s$2"; fi; }

run_variant() {
  local name=$1 seed=$2 extra="" run
  run =$(run_name "$name" "$seed")
  for v in "${VARIANTS[@]}"; do [ "${v%%|*}" = "$name" ] && IFS='|' read -r _ extra _ <<< "$v"; done
  echo "=== $run: start $(date +%T) (seed $seed $extra), log: runs/_logs/$run.log"
  # nice: shared machine, other users' jobs go first
  # shellcheck disable=SC2086
  if nice -n 10 $PY -m tb3_nav.train_ppo "${COMMON[@]}" --run-name "$run"--seed "$seed"  $extra > "runs/_logs/$run.log" 2>&1 &&
     nice -n 10 $PY -m tb3_nav.benchmark "runs/$run/final_model.zip" --name "$run" --workers "$N_ENVS" >> "runs/_logs/$run.log" 2>&1; then
    echo "=== $run: done $(date +%T)"
  else
    echo "!!! $run: failed, see runs/_logs/$run.log"
  fi
}
for seed in "${SEEDS[@]}"; do            # all variants with seed 0 first, then seed 1, ...
  for name in "${selected[@]}"; do
    run=$(run_name "$name" "$seed")
    if [ -f "tests/benchmark/$run/summary.json" ]; then echo "=== $run: already done, skipped"; continue; fi
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done   # at most JOBS variants at once
    run_variant "$name" "$seed" &
  done
done
wait
$PY -m tb3_nav.benchmark --compare-only > /dev/null   # benchmarks finishing together may race on comparison.csv
echo "=== finished $(date +%T)"

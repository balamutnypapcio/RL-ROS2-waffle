#!/usr/bin/env bash
# One training run of the continuous path reward + stall termination (Part V of the project log),
# then the standard benchmark. Fits in 4 h of wall time on at most MAX_CORES cores.
#
#   bash scripts/train_continuous_stall.sh                 train cs_s0 (200 min) + benchmark
#   MEASURE=1 bash scripts/train_continuous_stall.sh       only measure steps/s (2 PPO updates, ~5 min)
#   SEED=1 EST_STEPS=6000000 bash scripts/train_continuous_stall.sh
#   RUN=cs_vm5_s0 VISIT_MAP=5 TIMESTEPS=3500000 ...    with a 5x5 visit map, stop at 3.5M steps
#
# VISIT_MAP: memory input, visit-map window side (odd, 0 = off). TIMESTEPS: step limit
# (default 1.5 x EST_STEPS, so the time limit ends the run); EST_STEPS sets the stage starts.
#
#   overnight: tmux new -s cs 'bash scripts/train_continuous_stall.sh'
#          or: nohup bash scripts/train_continuous_stall.sh > /dev/null 2>&1 &
#   progress:  tail -f runs/_logs/cs_s0.log
#
# Budget (TOTAL_MINUTES = 240):
#   training   --max-minutes 200 (wall time from the start of train_ppo; an evaluation or a PPO update
#              running at the limit finishes first: up to ~5 min more)
#   benchmark  final_model.zip, then the ~2M checkpoint if >= BENCH_MIN_MINUTES are left; every
#              benchmark is killed (timeout) at TOTAL_MINUTES after the start of this script.
#
# Speed (measured 2 Dec 2026, PPO n_steps 2048, batch 256):
#   laptop i3-1115G4 (4 cores):  4 envs 1109 steps/s (collection only) / 944 (with one update),
#                                18 envs 1304 / 1089 (4 cores are the limit).
#   panamint (Opteron 6276), reward sweep rw_*, 4 envs: 260-290 / 235-260 steps/s at the same
#                                point of training -> panamint cores are ~4x slower than the laptop.
#   From the laptop split (one vec-env step 3.6 ms, PPO update 0.31 ms per sample, x4 on panamint):
#     18 envs on panamint ~ 1 / (16 ms / 18 + 1.25 ms) ~ 470 steps/s (the single-thread update
#     takes ~60% of the time). 200 min x 470/s ~ 5.6M steps, minus evaluations (3 x 30 episodes
#     on the last stage, 2-5 min each) -> EST_STEPS = 5M.
#   panamint, MEASURE=1 with 18 envs (2 Dec): 526 steps/s after 2 rollouts + 1 update (stage 0);
#   training runs 1 rollout + 1 update, so it is slower: MEASURE=1 now prints that value.
#   Run MEASURE=1 first and pass EST_STEPS=... if the estimate printed there is far from 5M.
# Benchmark (600 episodes): rw_* on panamint with 4 workers took 430-870 s (1700-3500 worker-s),
#   with 19 workers ~2-4 min + model loading -> <= ~5 min each; both fit in the 40 min left.
#
# Stage starts are MINIMUM starts (the curriculum also needs 50% training success, or forces the
# stage after 3x its planned length). They are the sweep's (0 150k 300k 700k 1.2M of 2M) scaled
# to EST_STEPS, the steps the run is expected to reach in 200 min, not to --timesteps: --timesteps
# (1.5 x EST_STEPS) is only an upper limit, so the time limit ends the run, and stages scaled to
# it would start too late if the estimate is right.
set -u
cd "$(dirname "$0")/.."

SEED=${SEED:-0}
RUN=${RUN:-cs_s$SEED}
N_ENVS=${N_ENVS:-18}                 # 18 env processes + the main process ~ MAX_CORES
MAX_CORES=${MAX_CORES:-20}
TRAIN_MINUTES=${TRAIN_MINUTES:-200}
TOTAL_MINUTES=${TOTAL_MINUTES:-240}
BENCH_MIN_MINUTES=${BENCH_MIN_MINUTES:-8}   # start the 2M benchmark only with this much time left
EST_STEPS=${EST_STEPS:-5000000}
TIMESTEPS=${TIMESTEPS:-$((EST_STEPS * 3 / 2))}
VISIT_MAP=${VISIT_MAP:-0}
N_STEPS=2048                         # PPO_KWARGS in train_ppo.py, passed explicitly for the check below
BATCH=256
COMPARE_AT=2000000                   # checkpoint for the comparison with rw_control / rw_control_s1
PY=.venv/bin/python

# One thread per process: with many processes, more threads only fight for the cores
# (panamint, 8 envs: 66 -> 360 steps/s).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

die() { echo "ERROR: $*" >&2; exit 1; }
[ -x "$PY" ] || die "$PY not found: create the venv first (see README)"
[ $((N_ENVS + 1)) -le "$MAX_CORES" ] || die "N_ENVS=$N_ENVS + main process > MAX_CORES=$MAX_CORES"
[ $((N_STEPS * N_ENVS % BATCH)) -eq 0 ] || die "batch $BATCH does not divide n_steps x n_envs = $((N_STEPS * N_ENVS))"
mkdir -p runs/_logs

if [ "${MEASURE:-0}" = 1 ]; then
  # Two PPO updates on stage 0, no evaluation / checkpoints: steps/s with N_ENVS on this machine
  name=_measure_$(date +%Y%m%d_%H%M%S)
  steps=$((2 * N_STEPS * N_ENVS))
  echo "Measuring $steps steps with $N_ENVS envs -> runs/_logs/$name.log"
  nice -n 10 $PY -m tb3_nav.train_ppo --timesteps "$steps" --n-envs "$N_ENVS" --run-name "$name" --visit-map "$VISIT_MAP" \
      --n-steps "$N_STEPS" --batch-size "$BATCH" --save-freq 1000000000 --eval-freq 1000000000 \
      > "runs/_logs/$name.log" 2>&1 || die "measurement failed, see runs/_logs/$name.log"
  # SB3 prints fps (steps / time since start) after each rollout, BEFORE that rollout's update:
  # fps1 = 1 rollout, fps2 = 2 rollouts + 1 update. Training = 1 rollout + 1 update each time,
  # so steady steps/s = S / (C + U) = 1 / (2 / fps2 - 1 / fps1).
  read -r fps1 fps2 <<< "$(grep -E '^\|\s+fps' "runs/_logs/$name.log" | tr -dc '0-9\n' | head -2 | tr '\n' ' ')"
  [ -n "${fps2:-}" ] || die "no two fps values in runs/_logs/$name.log"
  steady=$(awk -v a="$fps1" -v b="$fps2" 'BEGIN { printf "%d", 1 / (2 / b - 1 / a) }')
  # 0.9: evaluations and the time limit overshoot
  echo "steps/s: rollout only $fps1, 2 rollouts + 1 update $fps2 -> training (rollout + update) $steady"
  echo "-> EST_STEPS=$((steady * TRAIN_MINUTES * 60 * 9 / 10)) for $TRAIN_MINUTES min"
  echo "(the run folder runs/$name can be deleted)"
  exit 0
fi

LOG=runs/_logs/$RUN.log
[ -e "runs/$RUN" ] && die "runs/$RUN already exists (choose RUN=... or remove it)"
[ -e "tests/benchmark/$RUN" ] && die "tests/benchmark/$RUN already exists"

say() { echo "$*" | tee -a "$LOG"; }
t0=$(date +%s)
deadline=$((t0 + TOTAL_MINUTES * 60))
left() { echo $((deadline - $(date +%s))); }

STARTS=(0 $((EST_STEPS * 75 / 1000)) $((EST_STEPS * 150 / 1000)) $((EST_STEPS * 350 / 1000)) $((EST_STEPS * 600 / 1000)))
# checkpoint every ~1M steps, landing on the first multiple of N_ENVS at or after 1M / 2M
# (CheckpointCallback counts vec-env steps of N_ENVS env steps)
SAVE_FREQ=$(( (COMPARE_AT / 2 + N_ENVS - 1) / N_ENVS * N_ENVS ))
CKPT_2M=runs/$RUN/checkpoints/ppo_$((2 * SAVE_FREQ))_steps.zip
BENCH_WORKERS=$((MAX_CORES - 1))

say "=== $RUN: start $(date '+%F %T') on $(hostname), log: $LOG"
say "    $N_ENVS envs, visit map ${VISIT_MAP}, max $TRAIN_MINUTES min, timesteps <= $TIMESTEPS, stage starts (min) ${STARTS[*]},"
say "    checkpoints every $SAVE_FREQ steps, benchmarks with $BENCH_WORKERS workers, all done by $(date -d @$deadline '+%T')"

# nice: shared machine, other users' jobs go first
if ! nice -n 10 $PY -m tb3_nav.train_ppo --run-name "$RUN" --seed "$SEED" \
    --timesteps "$TIMESTEPS" --max-minutes "$TRAIN_MINUTES" --n-envs "$N_ENVS" --visit-map "$VISIT_MAP" \
    --n-steps "$N_STEPS" --batch-size "$BATCH" --stage-starts "${STARTS[@]}" \
    --save-freq "$SAVE_FREQ" --eval-freq 1000000 --eval-episodes 30 >> "$LOG" 2>&1; then
  say "!!! training failed, see $LOG"
  exit 1
fi
[ -f "runs/$RUN/final_model.zip" ] || { say "!!! no runs/$RUN/final_model.zip, see $LOG"; exit 1; }
say "=== training done $(date +%T), $(( $(left) / 60 )) min left"

bench() {   # <model.zip> <result name>; killed at the deadline (timeout, workers exit with it)
  local secs
  secs=$(left)
  if [ "$secs" -le 60 ]; then say "!!! no time left for the benchmark $2"; return 1; fi
  say "=== benchmark $2 ($1), timeout $((secs / 60)) min"
  if timeout "$secs" nice -n 10 $PY -m tb3_nav.benchmark "$1" --name "$2" --workers "$BENCH_WORKERS" >> "$LOG" 2>&1; then
    say "=== benchmark $2 done $(date +%T): tests/benchmark/$2/"
  else
    say "!!! benchmark $2 failed or timed out, see $LOG"
    return 1
  fi
}

bench "runs/$RUN/final_model.zip" "$RUN"
if [ ! -f "$CKPT_2M" ]; then
  say "--- no 2M checkpoint ($CKPT_2M): the run stopped earlier"
elif [ $(( $(left) / 60 )) -lt "$BENCH_MIN_MINUTES" ]; then
  say "--- skipped the 2M benchmark: less than $BENCH_MIN_MINUTES min left"
else
  bench "$CKPT_2M" "${RUN}_2M"
fi

$PY -m tb3_nav.benchmark --compare-only >> "$LOG" 2>&1
say "=== $RUN: start $(date -d @$t0 '+%F %T'), end $(date '+%F %T') ($(( ($(date +%s) - t0) / 60 )) min)"
say "    run:        runs/$RUN/ (config.json: stage_changes, stopped_by; plots/training.png)"
results=""
for name in "$RUN" "${RUN}_2M"; do
  [ -f "tests/benchmark/$name/summary.json" ] && results+="tests/benchmark/$name/ "
done
say "    benchmark:  ${results:-none (see the log)}"
say "    comparison: tests/benchmark/comparison.png, comparison.csv"

#!/usr/bin/env bash
# Continue training a saved model (default: cs_vm5_s0, 5x5 visit map) for STEPS more env steps
# on the LAST curriculum stage (random + rooms + maze), then the standard benchmark.
# Uses at most MAX_CORES cores (default 40: 39 env processes + the main process).
#
#   bash scripts/continue_training.sh
#   INIT=runs/cs_vm5_s0/best_model.zip RUN=cs_vm5_s0_contbest bash scripts/continue_training.sh
#
#   tmux new -s cont 'bash scripts/continue_training.sh'      (detach: Ctrl+b, d)
#   tail -f runs/_logs/cs_vm5_s0_cont.log
#
# What is kept from the model: weights, optimizer state, step counter, PPO hyperparameters
# (learning rate, gamma, ...), visit map (read from the number of inputs). The reward is read from the model's config.json
#                     , as in cs_vm5_s0. What changes:
#   --stage -1        whole run on the last stage (with --init-model and no --stage the curriculum
#                     would start again from the easiest stage)
#   --n-steps 1024    with 39 envs: 39,936 samples per PPO update, about the same as cs_vm5_s0
#                     (2048 x 19 = 38,912), so the updates are as large and as frequent as before
#   --seed 1          other maps than in the first training
#
# Speed estimate on panamint (cs_s0 / MEASURE with 18-19 envs: one vec-env step ~27 ms, PPO update
# 0.885 ms per sample, one thread): 39 envs ~ 1 / (27 ms / 39 + 0.885 ms) ~ 620 steps/s
# -> 4M steps ~ 110 min + evaluations (30 episodes on the last stage every 1M steps) ~ 2 h.
# More torch threads for the update don't help this small network (laptop: 2 threads -15%,
# 4 threads slower). TRAIN_MINUTES is only a safety limit, the run should end by the step count.
# Benchmarks: 600 episodes on 39 workers, ~3-5 min each.
set -u
cd "$(dirname "$0")/.."

INIT=${INIT:-runs/cs_vm5_s0/final_model.zip}
RUN=${RUN:-cs_vm5_s0_cont}
STEPS=${STEPS:-4000000}              # MORE steps on top of the model's own
SEED=${SEED:-1}
N_ENVS=${N_ENVS:-39}
MAX_CORES=${MAX_CORES:-40}
N_STEPS=${N_STEPS:-1024}
BATCH=256
TRAIN_MINUTES=${TRAIN_MINUTES:-200}
TOTAL_MINUTES=${TOTAL_MINUTES:-230}
BENCH_MIN_MINUTES=${BENCH_MIN_MINUTES:-8}   # start the mid-run benchmark only with this much time left
PY=.venv/bin/python

# One thread per process: with many processes, more threads only fight for the cores
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

die() { echo "ERROR: $*" >&2; exit 1; }
[ -x "$PY" ] || die "$PY not found: create the venv first (see README)"
[ -f "$INIT" ] || die "model $INIT not found"
[ $((N_ENVS + 1)) -le "$MAX_CORES" ] || die "N_ENVS=$N_ENVS + main process > MAX_CORES=$MAX_CORES"
[ $((N_STEPS * N_ENVS % BATCH)) -eq 0 ] || die "batch $BATCH does not divide n_steps x n_envs = $((N_STEPS * N_ENVS))"
[ -e "runs/$RUN" ] && die "runs/$RUN already exists (choose RUN=... or remove it)"
# Reward weights of the model's own run (reward_overrides in config.json next to the model),
# e.g. "stall=-0.06"; REWARD="..." overrides them, REWARD="" = default nav_env.REWARD
if [ -z "${REWARD+x}" ]; then
  REWARD=$($PY -c "import json, sys; c = json.load(open(sys.argv[1])); print(' '.join(f'{k}={v}' for k, v in c.get('reward_overrides', {}).items()))" "$(dirname "$INIT")/config.json" 2>/dev/null)
fi
REWARD_ARGS=(); [ -n "$REWARD" ] && REWARD_ARGS=(--reward $REWARD)
mkdir -p runs/_logs

LOG=runs/_logs/$RUN.log
say() { echo "$*" | tee -a "$LOG"; }
t0=$(date +%s)
deadline=$((t0 + TOTAL_MINUTES * 60))
left() { echo $((deadline - $(date +%s))); }
say "    reward: ${REWARD:-default (nav_env.REWARD)}"

# steps and inputs of a model .zip, read without loading the network
model_info() { $PY -c "from tb3_nav.benchmark import model_info; i = model_info('$1'); print(i['num_timesteps'], i['n_inputs'])"; }
millions() { awk -v s="$1" 'BEGIN { m = s / 1e6; if (m == int(m)) printf "%dM", m; else printf "%.1fM", m }'; }

read -r START INPUTS <<< "$(model_info "$INIT")"
[ -n "${INPUTS:-}" ] || die "can't read the step count of $INIT"
# checkpoint every ~1M steps (a multiple of N_ENVS: CheckpointCallback counts vec-env steps)
SAVE_FREQ=$(( (1000000 + N_ENVS - 1) / N_ENVS * N_ENVS ))
CKPT_MID=runs/$RUN/checkpoints/ppo_$((START + 2 * SAVE_FREQ))_steps.zip   # ~2M steps into this run
BENCH_WORKERS=$((MAX_CORES - 1))

say "=== $RUN: start $(date '+%F %T') on $(hostname), log: $LOG"
say "    from $INIT ($(millions "$START") steps, $INPUTS inputs), +$STEPS steps on the last stage,"
say "    $N_ENVS envs, n_steps $N_STEPS ($((N_STEPS * N_ENVS)) samples per update), seed $SEED,"
say "    checkpoints every $SAVE_FREQ steps, benchmarks with $BENCH_WORKERS workers, all done by $(date -d @$deadline '+%T')"

# nice: shared machine, other users' jobs go first
if ! nice -n 10 $PY -m tb3_nav.train_ppo --init-model "$INIT" --run-name "$RUN" --seed "$SEED" "${REWARD_ARGS[@]}" \
    --stage -1 --timesteps "$STEPS" --max-minutes "$TRAIN_MINUTES" --n-envs "$N_ENVS" \
    --n-steps "$N_STEPS" --batch-size "$BATCH" \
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
  if [ -f "tests/benchmark/$2/summary.json" ]; then say "--- tests/benchmark/$2 exists, benchmark skipped"; return 1; fi
  say "=== benchmark $2 ($1), timeout $((secs / 60)) min"
  if timeout "$secs" nice -n 10 $PY -m tb3_nav.benchmark "$1" --name "$2" --workers "$BENCH_WORKERS" >> "$LOG" 2>&1; then
    say "=== benchmark $2 done $(date +%T): tests/benchmark/$2/"
  else
    say "!!! benchmark $2 failed or timed out, see $LOG"
    return 1
  fi
}

# result names with the model's total steps, e.g. cs_vm5_s0_cont_7.5M
read -r END _ <<< "$(model_info "runs/$RUN/final_model.zip")"
bench "runs/$RUN/final_model.zip" "${RUN}_$(millions "$END")"
if [ ! -f "$CKPT_MID" ]; then
  say "--- no mid-run checkpoint ($CKPT_MID)"
elif [ $(( $(left) / 60 )) -lt "$BENCH_MIN_MINUTES" ]; then
  say "--- skipped the mid-run benchmark: less than $BENCH_MIN_MINUTES min left"
else
  bench "$CKPT_MID" "${RUN}_$(millions "$((START + 2 * SAVE_FREQ))")"
fi

$PY -m tb3_nav.benchmark --compare-only >> "$LOG" 2>&1
say "=== $RUN: start $(date -d @$t0 '+%F %T'), end $(date '+%F %T') ($(( ($(date +%s) - t0) / 60 )) min)"
say "    run:        runs/$RUN/ (config.json: stopped_by, end_timesteps; plots/training.png)"
results=""
for f in tests/benchmark/"${RUN}"_*/summary.json; do
  [ -f "$f" ] && results+="$(dirname "$f")/ "
done
say "    benchmark:  ${results:-none (see the log)}"
say "    comparison: tests/benchmark/comparison.png, comparison.csv (compare with tests/benchmark/cs_vm5_s0*)"

#!/usr/bin/env bash
# Benchmark models on OTHER maps than the standard benchmark, to check that a good result
# was not luck on the standard 600 maps.
#
#   bash scripts/bench_new_maps.sh                          the default list below
#   bash scripts/bench_new_maps.sh cs_vm5_s0_cont           only this run (runs/<name>/final_model.zip)
#   bash scripts/bench_new_maps.sh cs_vm5_s0_cont/best      its best_model.zip
#   SEED=40000 EPISODES=200 bash scripts/bench_new_maps.sh  yet other maps, fewer of them
#
# Results: tests/benchmark/_seed<SEED>/ (comparison.png, comparison.csv), separate from the standard ones.
# Models that already have a result there are skipped, so the script can be stopped and started again.
set -u
cd "$(dirname "$0")/.."

SEED=${SEED:-30000}          # map seeds SEED, SEED+1, ... (20000 = the standard maps)
EPISODES=${EPISODES:-400}    # maps per map type (random, rooms, maze)
DEFAULT=(
  csw_stallend75_s4_cont
  csw_stallend75_s7_cont
  world2_s0
  csw_control_s0_cont
  csw_stallend75_s4_cont/best
  csw_stallend75_s7_cont/best
)
OLD_COMMIT=e95fc37           # last code that runs 43-input models (world2_s0); it makes the same maps

ROOT=$PWD
PY=$ROOT/.venv/bin/python
OUT=$ROOT/tests/benchmark/_seed$SEED
[ -x "$PY" ] || { echo "ERROR: $PY not found, create the venv first (see README)"; exit 1; }
if pgrep -f "tb3_nav.benchmark|tb3-bench" > /dev/null; then
  echo "Another benchmark is still running. Wait until it ends, then start this script again."
  exit 1
fi

OLD_DIR=""
cleanup() { [ -n "$OLD_DIR" ] && git worktree remove --force "$OLD_DIR" 2> /dev/null; }
trap cleanup EXIT

show() { grep --line-buffered -E "episodes,|goal|WARN|Error|ERROR"; }

selected=("$@")
[ $# -eq 0 ] && selected=("${DEFAULT[@]}")
for item in "${selected[@]}"; do
  run=${item%/best}
  if [ "$run" = "world2_s0" ]; then
    model=$ROOT/runs/_old_models/world2_s0/best_model.zip
    name=world2_s0_37M
  elif [ "$run" != "$item" ]; then
    model=$ROOT/runs/$run/best_model.zip
    name=${run}_best
  else
    model=$ROOT/runs/$run/final_model.zip
    name=""
  fi
  if [ ! -f "$model" ]; then
    echo "!!! $item: no file $model, skipped"
    continue
  fi
  if [ -z "$name" ]; then    # <run>_<steps>, e.g. csw_stallend75_s4_cont_9.5M
    name=${run}_$($PY -c "from pathlib import Path; from tb3_nav.benchmark import model_info; print(f\"{model_info(Path('$model'))['num_timesteps'] / 1e6:.1f}M\")")
  fi
  if [ -f "$OUT/$name/summary.json" ]; then
    echo "=== $name: already done, skipped"
    continue
  fi

  echo "=== $name: $((3 * EPISODES)) maps, start $(date +%T)"
  if [ "$run" = "world2_s0" ]; then
    OLD_DIR=$(mktemp -d)/code
    git worktree add -q --detach "$OLD_DIR" "$OLD_COMMIT" || { echo "!!! can't check out $OLD_COMMIT"; OLD_DIR=""; continue; }
    sed -i "s/^SEED_OFFSET = 20_000/SEED_OFFSET = $SEED/" "$OLD_DIR/src/tb3_nav/benchmark.py"
    (cd "$OLD_DIR" && PYTHONPATH=$OLD_DIR/src "$PY" -m tb3_nav.benchmark "$model" --name "$name" --episodes "$EPISODES" --out "$OUT" 2>&1 | show)
    cleanup; OLD_DIR=""
  else
    "$PY" -m tb3_nav.benchmark "$model" --name "$name" --episodes "$EPISODES" --seed-offset "$SEED" --out "$OUT" 2>&1 | show
  fi
done

"$PY" -m tb3_nav.benchmark --compare-only --out "$OUT" | grep -E "WARN|comparison"
echo "=== finished $(date +%T)"

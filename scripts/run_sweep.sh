#!/bin/bash
# Run one configuration on one seed over the 80 LIBERO-PRO tasks (8 suites x tasks 0-9), LANES episodes in parallel.
#   CONFIG=atomharness SEED=7 NAME=atomharness_s7 [LANES=6] [CELLS=<file of "suite task" lines>] [RUNS=runs] \
#     [VLA_EP=...] [SAM3_EP=...] bash scripts/run_sweep.sh
# Output: $RUNS/$NAME/<suite>/t<k>/ (result.json, episode.mp4, logs) and $RUNS/$NAME/<suite>/t<k>.log; one line per episode
# in $RUNS/$NAME.log. Resumable: an episode with result.json is skipped. An episode that ends without result.json (an
# infrastructure failure: a service or the simulator died) is started once more; an episode with result.json is never re-run.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SEED=${SEED:?}; NAME=${NAME:?}; CONFIG=${CONFIG:-atomharness}; CELLS=${CELLS:-all}; LANES=${LANES:-6}
RUNS=${RUNS:-runs}; START_HOLD_S=${START_HOLD_S:-5}
export CONFIG
SUITES="libero_goal_swap libero_goal_task libero_spatial_swap libero_spatial_task libero_object_swap libero_object_task
libero_10_swap libero_10_task"
case $CELLS in all|/*) ;; *) CELLS=$(pwd)/$CELLS;; esac
cd "$ROOT" || exit 2
OUT=$RUNS/$NAME; LOG=$OUT.log; mkdir -p "$OUT"

run_cell() {  # <suite> <task>
  local suite=$1 t=$2 short out attempt=0 res
  short=${suite#libero_}; out=$OUT/$short/t$t
  mkdir -p "$OUT/$short"
  exec 8>"$OUT/$short/t$t.claim"                 # another runner on the same output directory skips this episode
  if ! flock -n 8; then exec 8>&-; echo "$(date '+%m-%d %H:%M') $short t$t busy (other runner)" >> "$LOG"; return 0; fi
  while [ $attempt -lt 2 ] && [ ! -f "$out/result.json" ]; do
    exec 9>"$OUT/.start.lock"; flock 9           # the lanes start their episodes one after another
    rm -rf "$out"; mkdir -p "$out"
    bash scripts/run_episode.sh "$suite" "$t" "$SEED" "$ROOT/$out" > "$OUT/$short/t$t.log" 2>&1 < /dev/null 9>&- 8>&- &
    local pid=$!
    sleep "$START_HOLD_S"; flock -u 9; exec 9>&-
    wait $pid 2>/dev/null
    attempt=$((attempt + 1))
  done
  res=$( [ -f "$out/result.json" ] && python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(r.get('terminated'), r.get('wall_s'), r.get('llm_calls'))" "$out/result.json" || echo none)
  echo "$(date '+%m-%d %H:%M') $short t$t result=$res" >> "$LOG"
  flock -u 8; exec 8>&-
}

JOBS=$(mktemp); trap 'rm -f $JOBS' EXIT
if [ "$CELLS" = all ]; then
  for suite in $SUITES; do for t in 0 1 2 3 4 5 6 7 8 9; do echo "$suite $t"; done; done > "$JOBS"
else
  grep -vE '^[[:space:]]*(#|$)' "$CELLS" > "$JOBS"
fi
echo "$(date '+%m-%d %H:%M') start $NAME config=$CONFIG seed=$SEED episodes=$(grep -c . "$JOBS") lanes=$LANES" >> "$LOG"
for lane in $(seq 0 $((LANES - 1))); do
  ( n=0
    while read -r suite t _; do
      [ -z "$suite" ] && continue
      [ $((n % LANES)) = "$lane" ] && run_cell "$suite" "$t" < /dev/null
      n=$((n + 1))
    done < "$JOBS" ) &
  sleep 1
done
wait
echo "$(date '+%m-%d %H:%M') done $NAME" >> "$LOG"

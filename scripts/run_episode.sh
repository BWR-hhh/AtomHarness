#!/bin/bash
# One LIBERO-PRO episode.
#   CONFIG=atomharness|no_agent|no_vla|vla_alone  [VLA_EP=...] [SAM3_EP=...] [CUDA_DEV=0] \
#     bash scripts/run_episode.sh <suite> <task> <seed> <out_dir> [extra run.py args]
# <seed> selects the initial state of the task (initial state index = seed % 50).
# atomharness = the full system; no_agent = without the LLM agent; no_vla = every atom by the harness (the VLA is never
# asked); vla_alone = the frozen VLA end to end with the full task instruction.
# The VLA and SAM 3 services must be running (scripts/run_eval.sh starts them). DRY_RUN=1 prints the command.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python}
CONFIG=${CONFIG:-atomharness}
VLA_EP=${VLA_EP:-http://127.0.0.1:8223}; SAM3_EP=${SAM3_EP:-http://127.0.0.1:8114}; CUDA_DEV=${CUDA_DEV:-0}
[ $# -ge 4 ] || { echo "usage: bash scripts/run_episode.sh <suite> <task> <seed> <out_dir> [extra run.py args]" >&2; exit 2; }
suite=$1; task=$2; seed=$3; out=$4; shift 4
case $out in /*) ;; *) out=$(pwd)/$out;; esac
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-2}
export MUJOCO_GL=${MUJOCO_GL:-egl} LIBERO_TYPE=pro
case $CONFIG in
  atomharness) flags=(--agent-takeover) ;;
  no_agent)    flags=() ;;
  no_vla)      flags=(--no-vla-chunks) ;;
  vla_alone)   flags=() ;;
  *) echo "unknown CONFIG $CONFIG (atomharness|no_agent|no_vla|vla_alone)" >&2; exit 2 ;;
esac
if [ "$CONFIG" = vla_alone ]; then
  cmd=("$PY" baselines/vla_alone.py --suite "$suite" --task "$task" --seed "$seed" --out "$out"
       --vla-endpoint "$VLA_EP" --cuda-device "$CUDA_DEV")
else
  cmd=("$PY" -m robots.libero.atomharness.run --suite "$suite" --task "$task" --seed "$seed"
       --vla-endpoint "$VLA_EP" --sam3-endpoint "$SAM3_EP" --cuda-device "$CUDA_DEV"
       --output-dir "$out" --max-episode-steps 10000 "${flags[@]}" "$@")
fi
if [ "${DRY_RUN:-0}" = 1 ]; then echo "cd $ROOT && ${cmd[*]}"; exit 0; fi
cd "$ROOT" || exit 2
if [ "$CONFIG" != vla_alone ]; then
  [ -f .env ] && { set -a; . ./.env; set +a; }
  [ -n "${OPENAI_API_KEY:-}" ] || { echo "OPENAI_API_KEY is not set (copy .env.example to .env)" >&2; exit 2; }
fi
mkdir -p "$out"
exec "${cmd[@]}"

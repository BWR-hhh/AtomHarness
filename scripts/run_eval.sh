#!/bin/bash
# Start the VLA and SAM 3 services on one GPU, run one configuration on one seed (80 episodes), stop the services.
#   bash scripts/run_eval.sh <atomharness|no_agent|no_vla|vla_alone> <seed> [LANES=6]
# The paper's LIBERO-PRO evaluation = the four configurations x the seeds of scripts/seeds.txt (7-16), 800 episodes each.
# Environment: PI05_CHECKPOINT_PATH, SAM3_CHECKPOINT_PATH, OPENAI_BASE_URL, OPENAI_API_KEY (.env), PYTHON (default python).
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
CONFIG=${1:?config}; SEED=${2:?seed}; NAME=${NAME:-${CONFIG}_s$SEED}
[ -f .env ] && { set -a; . ./.env; set +a; }
PY=${PYTHON:-python}; export PYTHON=$PY
CKPT=${PI05_CHECKPOINT_PATH:?PI05_CHECKPOINT_PATH is not set}; SAM=${SAM3_CHECKPOINT_PATH:?SAM3_CHECKPOINT_PATH is not set}
[ -e "$CKPT/model.safetensors" ] || { echo "missing checkpoint $CKPT"; exit 3; }
[ -e "$SAM" ] || { echo "missing checkpoint $SAM"; exit 3; }
export MUJOCO_GL=egl LIBERO_TYPE=pro OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
read -r VPORT SPORT < <($PY -c "import socket
s=[socket.socket() for _ in range(2)]
[x.bind(('127.0.0.1',0)) for x in s]; print(*[x.getsockname()[1] for x in s])")
mkdir -p runs/services
PI05_CHECKPOINT_PATH=$CKPT setsid $PY tools/serve_gpu.py vla --transport http --host 127.0.0.1 --port "$VPORT" \
  --cuda-device 0 --embodiment libero > runs/services/vla_$NAME.log 2>&1 < /dev/null &
VPID=$!
SAM3_CHECKPOINT_PATH=$SAM setsid $PY tools/serve_gpu.py sam3 --transport http --host 127.0.0.1 --port "$SPORT" \
  --cuda-device 0 > runs/services/sam3_$NAME.log 2>&1 < /dev/null &
SPID=$!
stop() { kill $VPID $SPID 2>/dev/null; sleep 5; kill -9 $VPID $SPID 2>/dev/null; }
trap stop EXIT
up() { [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/")" = 501 ]; }   # the RPC servers answer GET / with 501
for _ in $(seq 1 90); do up "$VPORT" && up "$SPORT" && break; sleep 10; done
if ! (up "$VPORT" && up "$SPORT"); then
  echo "services not up after 15 min"; tail -20 runs/services/vla_$NAME.log runs/services/sam3_$NAME.log; exit 3
fi
echo "$(date '+%m-%d %H:%M:%S') services up (VLA $VPORT, SAM 3 $SPORT)"
CONFIG=$CONFIG SEED=$SEED NAME=$NAME LANES=${LANES:-6} VLA_EP=http://127.0.0.1:$VPORT SAM3_EP=http://127.0.0.1:$SPORT \
  CUDA_DEV=0 bash scripts/run_sweep.sh
cat runs/$NAME.log
grep -qE 'result=(True|False)' runs/$NAME.log || { echo "no episode finished"; exit 5; }

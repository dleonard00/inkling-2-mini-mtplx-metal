#!/usr/bin/env bash
# Control script for Inkling-2-Mini-MTPLX Bare-Metal Metal 4.1 + NAX + DFlash2/DSpark Engine (Single-Mac).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

HOST="${HOST:-${INK2_HOST:-0.0.0.0}}"
PORT="${PORT:-${INK2_PORT:-8120}}"
MODEL_ID="${MODEL_ID:-${INK2_MODEL_ID:-Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality}}"
if [[ -n "${MODEL_DIR:-}" ]]; then
  MODEL_DIR="$MODEL_DIR"
elif [[ -n "${INK2_MODEL_DIR:-}" ]]; then
  MODEL_DIR="$INK2_MODEL_DIR"
elif [[ -d "$HOME/apps/ai/models/thinking-machines/Inkling-2-Mini-MTPLX-Optimized-Quality" ]]; then
  MODEL_DIR="$HOME/apps/ai/models/thinking-machines/Inkling-2-Mini-MTPLX-Optimized-Quality"
elif [[ -d "$HOME/apps/ai/models/mtplx/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality" ]]; then
  MODEL_DIR="$HOME/apps/ai/models/mtplx/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality"
elif [[ -d "/Users/Shared/ai/models/thinking-machines/Inkling-2-Mini-MTPLX-Optimized-Quality" ]]; then
  MODEL_DIR="/Users/Shared/ai/models/thinking-machines/Inkling-2-Mini-MTPLX-Optimized-Quality"
elif [[ -d "/Users/Shared/ai/models/mtplx/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality" ]]; then
  MODEL_DIR="/Users/Shared/ai/models/mtplx/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality"
else
  MODEL_DIR="$HOME/models/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality"
fi

if [[ -z "${INK_DFLASH2_DIR:-}" ]]; then
  if [[ -d "$HOME/apps/ai/models/thinking-machines/Inkling-2-Mini-EXL3-Liberated/dflash2" ]]; then
    export INK_DFLASH2_DIR="$HOME/apps/ai/models/thinking-machines/Inkling-2-Mini-EXL3-Liberated/dflash2"
  elif [[ -d "$HOME/apps/ai/models/dflash2/Inkling-2-Mini-dflash2" ]]; then
    export INK_DFLASH2_DIR="$HOME/apps/ai/models/dflash2/Inkling-2-Mini-dflash2"
  elif [[ -d "/Users/Shared/ai/models/thinking-machines/Inkling-2-Mini-EXL3-Liberated/dflash2" ]]; then
    export INK_DFLASH2_DIR="/Users/Shared/ai/models/thinking-machines/Inkling-2-Mini-EXL3-Liberated/dflash2"
  elif [[ -d "/Users/Shared/ai/models/dflash2/Inkling-2-Mini-dflash2" ]]; then
    export INK_DFLASH2_DIR="/Users/Shared/ai/models/dflash2/Inkling-2-Mini-dflash2"
  fi
fi

DRAFT_K="${DRAFT_K:-${INK2_DRAFT_K:-7}}"
USE_PY="${INKLING_USE_PYTHON_SERVER:-0}"
EXTRA_ARGS=()

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$PYTHON_BIN"
elif [[ -n "${INK2_PYTHON:-}" ]]; then
  PYTHON_BIN="$INK2_PYTHON"
elif [[ -x "${DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${DIR}/.venv/bin/python"
else
  PYTHON_BIN="python3"
fi

usage() {
  cat <<EOF
Usage: $0 {start|run|stop|restart|status} [options]

Commands:
  start     Start the HTTP server in the background and wait for /health
  run       Run the HTTP server in the foreground
  stop      Stop the running HTTP server on PORT
  restart   Stop then start the HTTP server
  status    Check whether the HTTP server is responding on /health

Options:
  --host HOST             Bind host (default: $HOST)
  --port PORT             Bind port (default: $PORT)
  --model-dir PATH        Target model weights directory (default: $MODEL_DIR)
  --model-id NAME         Served OpenAI/Anthropic model ID (default: $MODEL_ID)
  --draft-k K             Speculative draft horizon K (default: $DRAFT_K)
  --max-ctx N             Max global KV context length (4096..131072)
  --drafter MODE          Drafter mode: auto|dflash2|dspark|none
  --dflash2-dir PATH      NVFP4 DFlash2 checkpoint directory
  --no-dspark             Disable speculative decoding (pure AR)
  --bf16-head             Keep DSpark draft head in BF16 instead of Q4
  --q4-df2-head           Use Q4-32K shortlist head for DFlash2 instead of BF16-32K
  --no-bayes-pruner       Disable Bayes-optimal verify-depth pruner
  --q4-markov             Use Q4 Markov head instead of exact Q8
  -h, --help              Show this help message

Environment variables:
  MODEL_DIR / INK2_MODEL_DIR, HOST / INK2_HOST, PORT / INK2_PORT, MODEL_ID / INK2_MODEL_ID,
  DRAFT_K / INK2_DRAFT_K, PYTHON_BIN / INK2_PYTHON, INKLING_USE_PYTHON_SERVER=0|1,
  INK_DFLASH2_DIR, INK_MAX_CTX, INK_MAX_SLOTS, INK_GPU_TOPK_MODE=hybrid|all|off,
  INK_MAX_TREE_BR, INK_MAX_TREE_B, INK_C4_MAX_M, INK_TREE_PENALTY_MS
EOF
}

CMD=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    start|run|stop|restart|status)
      CMD="$1"; shift ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --draft-k) DRAFT_K="$2"; shift 2 ;;
    --max-ctx|--drafter|--dflash2-dir|--max-tree-br|--max-tree-b|--c4-max-m|--c8-max-m|--tree-penalty-ms)
      EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
    --no-dspark|--bf16-head|--q4-df2-head|--no-bayes-pruner|--q4-markov|--no-ngram)
      EXTRA_ARGS+=("$1"); shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$CMD" ]] || { usage >&2; exit 2; }

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

METALLIB_PATH="$DIR/build/inkling2_mtplx.metallib"
ensure_built() {
  if [[ ! -f "$DIR/build/inkling2_mtplx.metallib" ]]; then
    if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
      echo "Building inkling2_mtplx.metallib..."
      make -j8 metallib
    else
      METALLIB_PATH="$DIR/metal/kernels_inkling2.metal"
    fi
  fi
  if [[ "$USE_PY" == "1" ]]; then
    if [[ ! -f "$DIR/build/libinkling2_mini_metal.dylib" ]]; then
      echo "Building libinkling2_mini_metal.dylib..."
      make -j8 dylib
    fi
  else
    if [[ ! -x "$DIR/build/inkling2-mtplx-http" ]]; then
      echo "Building inkling2-mtplx-http..."
      make -j8 http
    fi
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_run() {
  ensure_built
  if [[ "$USE_PY" == "1" ]]; then
    exec "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-id "$MODEL_ID" \
      --draft-k "$DRAFT_K" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  else
    exec "$DIR/build/inkling2-mtplx-http" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-id "$MODEL_ID" \
      --draft-k "$DRAFT_K" \
      --metallib "$METALLIB_PATH" \
      --repo-dir "$DIR" \
      --python "$PYTHON_BIN" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  fi
}

cmd_start() {
  if url_ready; then echo "inkling2-mini-mtplx-metal already running at ${URL}"; return 0; fi
  ensure_built
  if [[ "$USE_PY" == "1" ]]; then
    nohup caffeinate -dims "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-id "$MODEL_ID" \
      --draft-k "$DRAFT_K" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
      </dev/null >>"$LOG_FILE" 2>&1 &
  else
    nohup caffeinate -dims "$DIR/build/inkling2-mtplx-http" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-id "$MODEL_ID" \
      --draft-k "$DRAFT_K" \
      --metallib "$METALLIB_PATH" \
      --repo-dir "$DIR" \
      --python "$PYTHON_BIN" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
      </dev/null >>"$LOG_FILE" 2>&1 &
  fi
  echo $! >"$PID_FILE"
  for _ in $(seq 1 240); do
    if url_ready; then echo "inkling2-mini-mtplx-metal ready at ${URL}"; return 0; fi
    sleep 0.25
  done
  echo "ERROR: inkling2-mini-mtplx-metal did not become ready on ${URL}" >&2
  tail -n 40 "$LOG_FILE" >&2 || true
  return 1
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.25
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "$CMD" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  run) cmd_run ;;
esac

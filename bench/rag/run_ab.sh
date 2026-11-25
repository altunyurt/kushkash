#!/usr/bin/env bash
# One-shot A/B: for each cache type, start the server in the background, wait until it answers, run the RAG
# client in both modes, stop the server. Then compare. Works in Colab (one GPU: servers run one after another).
#
#   bash bench/rag/run_ab.sh                     # auto vs kush4, built-in corpus
#   CACHES="auto kush4 kush8" bash bench/rag/run_ab.sh
#   KV_GIB=4 bash bench/rag/run_ab.sh            # same pinned KV budget for every cache (reproducible capacity)
#   CLIENT_ARGS="--docs ./mydocs --questions q.jsonl" bash bench/rag/run_ab.sh
#   CONCURRENCY=32 bash bench/rag/run_ab.sh      # also run a load test per cache
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi     # started with sh: rerun under bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CACHES="${CACHES:-auto kush4}"
PORT="${PORT:-8000}"
CONCURRENCY="${CONCURRENCY:-}"
CLIENT_ARGS="${CLIENT_ARGS:-}"
OUT="${OUT:-$PWD/rag_ab}"
mkdir -p "$OUT"
URL="http://localhost:$PORT/v1"

wait_ready() {           # up to 15 min: first start downloads weights and builds kernels
  for _ in $(seq 1 180); do
    curl -sf "$URL/models" >/dev/null && return 0
    kill -0 "$1" 2>/dev/null || { echo "server exited; last log lines:"; tail -30 "$2"; return 1; }
    sleep 5
  done
  echo "server not ready after 15 min"; return 1
}

for kv in $CACHES; do
  echo "=================== $kv ==================="
  PORT="$PORT" "$HERE/serve.sh" "$kv" > "$OUT/server_$kv.log" 2>&1 &
  pid=$!
  trap 'kill $pid 2>/dev/null || true' EXIT
  wait_ready "$pid" "$OUT/server_$kv.log"
  grep -E "GPU KV cache size|Available KV cache memory" "$OUT/server_$kv.log" | tail -2 || true
  # --logprobs: rag_compare.py then tells near ties of the baseline from confident losses
  # shellcheck disable=SC2086
  python3 "$HERE/rag_client.py" --base-url "$URL" --tag "$kv" --mode rag --logprobs --out "$OUT/rag_$kv.jsonl" $CLIENT_ARGS | tail -8
  # shellcheck disable=SC2086
  python3 "$HERE/rag_client.py" --base-url "$URL" --tag "$kv" --mode doc-chat --logprobs --out "$OUT/doc_$kv.jsonl" $CLIENT_ARGS | tail -8
  if [[ -n "$CONCURRENCY" ]]; then
    # shellcheck disable=SC2086
    python3 "$HERE/rag_client.py" --base-url "$URL" --tag "$kv" --mode rag --logprobs --concurrency "$CONCURRENCY" \
      --out "$OUT/load_$kv.jsonl" $CLIENT_ARGS | tail -8
  fi
  kill "$pid"; wait "$pid" 2>/dev/null || true
  trap - EXIT
  sleep 5                # let the GPU memory free up before the next server
done

set -- $CACHES
for mode in rag doc ${CONCURRENCY:+load}; do
  files=(); for kv in "$@"; do files+=("$OUT/${mode}_$kv.jsonl"); done
  echo; echo "### $mode"; python3 "$HERE/rag_compare.py" "${files[@]}"
done
echo; echo "results and server logs: $OUT"

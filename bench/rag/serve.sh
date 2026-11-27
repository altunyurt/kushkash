#!/usr/bin/env bash
# Start a vLLM OpenAI-compatible server for the RAG test, with kushkash or vLLM's default cache.
#
#   ./serve.sh kush4            # kushkash 4-bit KV cache
#   ./serve.sh kush8            # kushkash 8-bit
#   ./serve.sh auto             # vLLM default 16-bit cache (baseline)
#
# Environment overrides (defaults in brackets):
#   MODEL [Qwen/Qwen2.5-7B-Instruct]   PORT [8000]   MAX_LEN [32768]
#   KV_GIB []        pin the KV cache size in GiB: same budget for every run, reproducible capacity
#   RAM_GIB []       RAM as a second cache tier (vLLM CPU offloading), e.g. 10
#   MAX_SEQS []      cap concurrent requests
#   EXTRA []         any further vllm serve flags
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi     # started with sh: rerun under bash
set -euo pipefail

KV="${1:-kush4}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-32768}"

args=(serve "$MODEL" --port "$PORT" --max-model-len "$MAX_LEN" --enable-prefix-caching
      --served-model-name rag-model)

case "$KV" in
  kush4|kush8)
    export KUSHKASH_BITS="${KV#kush}"
    args+=(--attention-backend CUSTOM) ;;
  auto) ;;
  *) echo "usage: $0 kush4|kush8|auto" >&2; exit 2 ;;
esac

[[ -n "${KV_GIB:-}" ]]   && args+=(--kv-cache-memory-bytes "$(python3 -c "print(int(${KV_GIB} * 2**30))")")
[[ -n "${RAM_GIB:-}" ]]  && args+=(--kv-offloading-size "$RAM_GIB")
[[ -n "${MAX_SEQS:-}" ]] && args+=(--max-num-seqs "$MAX_SEQS")
# shellcheck disable=SC2206
[[ -n "${EXTRA:-}" ]]    && args+=($EXTRA)

echo "[serve.sh] cache=$KV  model=$MODEL  port=$PORT"
echo "[serve.sh] vllm ${args[*]}"
exec vllm "${args[@]}"

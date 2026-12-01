#!/usr/bin/env bash
# run-variant.sh LABEL SERVER_BINARY "TESTS" [VAR=VALUE ...]: start a 256K+vision server like production on port
# 18299 with the extra environment, run each pbench/rbench test, stop it. Logs and JSON in /root/twinkling-v4/out.
set -u
label=$1 server=$2 tests=$3; shift 3
out=/root/twinkling-v4/out; mkdir -p "$out"
pkill -TERM -f "ingine-serve.*--port 18299" 2>/dev/null; sleep 2
env "$@" TWINKLING_MODEL_DIR=/root/ingine/models/Inkling-2-Mini-nvfp4 TWINKLING_SERVER="$server" TWINKLING_PORT=18299 \
  TWINKLING_PROFILE=256k TWINKLING_VISION=1 TWINKLING_EXPERT_PLAN=/root/twinkling-v4/src/config/rtx5080-experts-256k-vision.json INGINE_SHORT_SLOT_CTX=8192 INGINE_BATCH_SLOTS=4 INGINE_SLOT_CTX=32768 \
  bash <(sed 's/ --no-vision//' /root/twinkling-v4/src/scripts/rtx5080/serve-5080.sh) > "$out/$label.log" 2>&1 &
pid=$!
t0=$(date +%s.%N)
until curl -fsS --max-time 1 http://127.0.0.1:18299/v1/models >/dev/null 2>&1; do
  sleep 0.2; kill -0 $pid 2>/dev/null || { echo "server died"; tail -20 "$out/$label.log"; exit 1; }
done
echo "== $label ready in $(python3 -c "print(round($(date +%s.%N)-$t0,2))") s; $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
for t in $tests; do
  case $t in
    shared4|serial|alternate|parity|vision) python3 /root/twinkling-v4/src/benchmarks/v4/pbench.py 18299 $t "$label" | tee -a "$out/$label.results" ;;
    *) (cd /root/twinkling-review && python3 /root/twinkling-review/rbench.py "$label-$t" $t --port=18299 | tail -3 | tee -a "$out/$label.results") ;;
  esac
done
grep -E "prefix cache|expert tier|batched decode|weights loaded" "$out/$label.log" | head -5
nvidia-smi --query-gpu=memory.used --format=csv,noheader
kill -TERM $pid; wait $pid 2>/dev/null; sleep 2

#!/bin/bash
#SBATCH -J alfworld-cache-check
#SBATCH -p gpu-long
#SBATCH -t 01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100-47:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=e1121685@u.nus.edu

set -euo pipefail
WORKDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORKDIR"
source .venv-alfworld/bin/activate
export PYTHONPATH="$WORKDIR/ctrlg-alfworld/src:$WORKDIR${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
OUTPUT=${OUTPUT:-out/prefix_cache_${SLURM_JOB_ID:-local}}
PORT=${PORT:-$((8000 + ${SLURM_JOB_ID:-0} % 1000))}
mkdir -p "$OUTPUT" logs
SERVER_PID=""
stop_server() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT
start_server() {
  local label=$1
  shift
  python ctrlg-alfworld/scripts/serve_vllm.py --model "$MODEL" \
    --manifest "$OUTPUT/server_${label}.json" --port "$PORT" \
    --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.70}" \
    --guidance-memory-gib "${CTRLG_GUIDANCE_MEMORY_GIB:-8}" \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-16384}" --max-num-seqs 1 "$@" \
    >"$OUTPUT/server_${label}.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then return; fi
    kill -0 "$SERVER_PID"
    sleep 5
  done
  echo "vLLM startup timed out: $OUTPUT/server_${label}.log" >&2
  exit 1
}
benchmark() {
  local label=$1
  shift
  python ctrlg-alfworld/scripts/benchmark_prefix_cache.py --model "$MODEL" \
    --base-url "http://127.0.0.1:$PORT/v1" --manifest "$OUTPUT/server_${label}.json" \
    --fixture "$OUTPUT/fixed-prompts.json" --out "$OUTPUT/${label}.json" "$@"
}
start_server prepare
benchmark prepare --prepare
stop_server
start_server on
benchmark on --require-reuse
stop_server
start_server off --disable-prefix-caching
benchmark off
stop_server
python - "$OUTPUT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
on,off=(json.loads((root/f'{label}.json').read_text()) for label in ('on','off'))
assert on['fixture_sha256']==off['fixture_sha256'], 'benchmark prompt fixtures differ'
assert on['manifest']['enable_prefix_caching'] and not off['manifest']['enable_prefix_caching']
report={}
for phase in ('thought','state','action'):
    first,second=on['totals'][phase],off['totals'][phase]
    assert first['logical_input_tokens']==second['logical_input_tokens']
    report[phase]={key:{'cache_on':first[key],'cache_off':second[key]} for key in
        ('logical_input_tokens','cached_input_tokens','prefill_input_tokens','generated_tokens','request_latency_seconds')}
(root/'comparison.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
PY

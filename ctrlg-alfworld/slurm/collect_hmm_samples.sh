#!/bin/bash
#SBATCH -J alfworld-sample
#SBATCH -p gpu-long
#SBATCH -t 72:00:00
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

THINKING=${THINKING:-on}
case "$THINKING" in
  on|off) ;;
  *) echo "THINKING must be on or off" >&2; exit 2 ;;
esac

WORKDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORKDIR"
mkdir -p logs
source ctrlg-alfworld/slurm/setup_runtime.sh

export TMPDIR=/tmp
export ALFWORLD_DATA="${ALFWORLD_DATA:-$WORKDIR/alfworld_data}"
export HF_HOME="${HF_HOME:-$WORKDIR/.hf_cache}"
export TOKENIZERS_PARALLELISM=false

MODEL=${MODEL:-Qwen/Qwen3.5-9B}
EPISODES=${EPISODES:-3553}
TEMPERATURE=${TEMPERATURE:-0.7}
COLLECTION_MAX_ATTEMPTS=${COLLECTION_MAX_ATTEMPTS:-5}
if [[ "${RESUME:-0}" == "1" && -z "${OUTPUT:-}" ]]; then
  echo "RESUME=1 requires OUTPUT to name the existing collection directory" >&2
  exit 2
fi
OUTPUT=${OUTPUT:-results/alfworld/hmm_samples_${SLURM_JOB_ID}}
PORT=$((8000 + SLURM_JOB_ID % 1000))
OUTPUT_ARGS=()
if [[ "${RESUME:-0}" == "1" && "${OVERWRITE:-0}" == "1" ]]; then
  echo "RESUME=1 and OVERWRITE=1 are mutually exclusive" >&2
  exit 2
fi
if [[ "${RESUME:-0}" == "1" ]]; then
  OUTPUT_ARGS+=(--resume)
fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  OUTPUT_ARGS+=(--overwrite)
fi
if [[ "${MAX_STEPS:-50}" -ne 50 ]]; then
  OUTPUT_ARGS+=(--max_steps $MAX_STEPS)
fi

SERVER_HMM=""
source ctrlg-alfworld/slurm/start_vllm.sh

python ctrlg-alfworld/scripts/run_rollouts.py \
  --backend vllm \
  --server_manifest "$SERVER_MANIFEST" \
  --model "$MODEL" \
  --tokenizer "$MODEL" \
  --base_url "http://127.0.0.1:$PORT/v1" \
  --num_episodes "$EPISODES" \
  --temperature "$TEMPERATURE" \
  --collection_max_attempts "$COLLECTION_MAX_ATTEMPTS" \
  --thinking "$THINKING" \
  --max_thought_tokens 1024 \
  --max_state_tokens 512 \
  --max_action_tokens 32 \
  "${OUTPUT_ARGS[@]}" \
  --out "$OUTPUT"

jq -s '.' "$OUTPUT/history.jsonl" > "$OUTPUT/history.json"

# From the repository root, run mkdir -p logs before submitting.
# Short test runs use separate directories. OVERWRITE=1 replaces an existing collection.
# MODEL=Qwen/Qwen3.5-9B THINKING=on EPISODES=3 OUTPUT=results/testing/9b_context_rollout_v1 sbatch -p gpu -t 03:00:00 ctrlg-alfworld/slurm/collect_hmm_samples.sh
# MODEL=Qwen/Qwen3.5-9B THINKING=off EPISODES=3 OUTPUT=results/testing/9b_context_rollout_v1_thinking_off sbatch -p gpu -t 03:00:00 --gres=gpu:h100-96:1 ctrlg-alfworld/slurm/collect_hmm_samples.sh
#
# Full collection and resume. Use RESUME=1 only with a matching existing run.
# MODEL=Qwen/Qwen3.5-9B OUTPUT=results/alfworld/9b_context_rollout_v1 sbatch ctrlg-alfworld/slurm/collect_hmm_samples.sh
# MODEL=Qwen/Qwen3.5-9B RESUME=1 OUTPUT=results/alfworld/9b_context_rollout_v1 sbatch ctrlg-alfworld/slurm/collect_hmm_samples.sh

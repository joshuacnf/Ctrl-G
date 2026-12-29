#!/bin/bash
#SBATCH -J alfworld-eval
#SBATCH -p gpu-long
#SBATCH -t 12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:h100-96:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=e1121685@u.nus.edu

# Single-condition entry point, also sourced by eval_grid.sh for each array task.
# For the k8, k4, prompt-only and mask-only array use ctrlg-alfworld/slurm/eval_grid.sh.
set -euo pipefail
WORKDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORKDIR"
CONDITION=${1:-state_prompt}
EPISODES=${2:-${EPISODES:-}}
MAX_STEPS=${3:-${MAX_STEPS:-50}}
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
OUTPUT=${OUTPUT:-results/alfworld/single_${CONDITION}_${SLURM_JOB_ID}}
THINKING=${THINKING:-on}
BEAM_SIZE=${BEAM_SIZE:-1}
ARGS=()
SERVER_HMM=""
unset CTRLG_HMM_PATH
case "$CONDITION" in
  state_ctrlg)
    SERVER_HMM=${HMM:?Set HMM to the matched checkpoint directory}
    [[ -r "$SERVER_HMM/config.json" ]] || { echo "Missing $SERVER_HMM/config.json" >&2; exit 2; }
    ARGS+=(--hmm "$SERVER_HMM" --state_hmm_alpha "${STATE_HMM_ALPHA:-0.5}")
    if [[ "${MAX_HMM_PREFIX_TOKENS:-}" != 0 ]]; then
      ARGS+=(--action_hmm_alpha "${ACTION_HMM_ALPHA:-0.5}")
    fi
    if [[ -n "${MAX_HMM_PREFIX_TOKENS:-}" ]]; then
      ARGS+=(--max_hmm_prefix_tokens "$MAX_HMM_PREFIX_TOKENS")
    fi
    if [[ "${ALLOW_SKILLS_MISMATCH:-0}" == 1 ]]; then ARGS+=(--allow-skills-mismatch); fi
    if [[ "${ALLOW_HMM_THINKING_MISMATCH:-0}" == 1 ]]; then ARGS+=(--allow-hmm-thinking-mismatch); fi
    ;;
  state_prompt|state_mask) unset ALLOW_HMM_PROMPT_MISMATCH ;;
  *) echo "Unknown condition $CONDITION" >&2; exit 2 ;;
esac
if [[ "$THINKING" != on && "$THINKING" != off ]]; then echo "THINKING must be on or off" >&2; exit 2; fi
if [[ -n "${EPISODE_SUBSET:-}" ]]; then
  [[ -z "${EXPECTED_GAMEFILES:-}" ]] || { echo "Choose either EPISODE_SUBSET or EXPECTED_GAMEFILES" >&2; exit 2; }
  EPISODES=${EPISODES:-$(awk 'END {print NR}' "$EPISODE_SUBSET")}
  ARGS+=(--episode_subset "$EPISODE_SUBSET")
elif [[ -n "${EXPECTED_GAMEFILES:-}" ]]; then
  ARGS+=(--expected_gamefiles "$EXPECTED_GAMEFILES")
fi
EPISODES=${EPISODES:-134}
[[ "$EPISODES" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Invalid EPISODES" >&2; exit 2; }

mkdir -p logs
source ctrlg-alfworld/slurm/setup_runtime.sh
export TMPDIR=/tmp ALFWORLD_DATA="${ALFWORLD_DATA:-$WORKDIR/alfworld_data}"
export HF_HOME="${HF_HOME:-$WORKDIR/.hf_cache}" TOKENIZERS_PARALLELISM=false
export CTRLG_GUIDANCE_MEMORY_GIB=${CTRLG_GUIDANCE_MEMORY_GIB:-22}
export VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.45}
export CTRLG_LOOKAHEAD_CACHE_SIZE=${CTRLG_LOOKAHEAD_CACHE_SIZE:-4}
source ctrlg-alfworld/slurm/start_vllm.sh
python -u ctrlg-alfworld/scripts/run_eval.py \
  --backend vllm --base_url "http://127.0.0.1:$PORT/v1" --server_manifest "$SERVER_MANIFEST" \
  --model "$MODEL" --condition "$CONDITION" --thinking "$THINKING" \
  --skills "${SKILLS:-ctrlg-alfworld/templates/SKILLS.md}" \
  --split eval_out_of_distribution --seed "${SEED:-42}" --beam_size "$BEAM_SIZE" \
  --num_episodes "$EPISODES" --max_steps "$MAX_STEPS" --hmm_context_steps "${HMM_CONTEXT_STEPS:-8}" \
  --max_hmm_context_tokens "${MAX_HMM_CONTEXT_TOKENS:-1024}" \
  "${HMM_PROMPT_ARGS[@]}" "${ARGS[@]}" --out "$OUTPUT"

# From the repository root, run mkdir -p logs before submitting.
# The positional arguments are the condition, episode count and step limit.
# sbatch ctrlg-alfworld/slurm/alfworld_eval.sh state_prompt 20 50
# sbatch ctrlg-alfworld/slurm/alfworld_eval.sh state_mask 20 50
# MODEL='Qwen/Qwen3.5-9B' HMM='results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824' sbatch ctrlg-alfworld/slurm/alfworld_eval.sh state_ctrlg
# Set HMM_CONTEXT_STEPS to match the checkpoint if it was trained with a window other than 8.

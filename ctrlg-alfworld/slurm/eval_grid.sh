#!/bin/bash
#SBATCH -J alfworld-grid
#SBATCH -p gpu-long
#SBATCH -t 72:00:00
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:h100-47:1
#SBATCH --exclude="xgpi17,xgpi18,xgpi15"
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=e1121685@u.nus.edu

# The default array includes k4 at index 1. Use --array=0,2-3 to skip it.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
RUN=${OUTPUT:-results/alfworld/grid_${SLURM_ARRAY_JOB_ID:?submit with sbatch}}
SEED=${SEED:-42}
HMM_CONTEXT_STEPS=8
HMM=""
case "${SLURM_ARRAY_TASK_ID:?submit with sbatch}" in
  0) ARM=k8; CONDITION=state_ctrlg; HMM=${HMM_K8:?Set HMM_K8 to the k=8 checkpoint} ;;
  1) ARM=k4; CONDITION=state_ctrlg; HMM_CONTEXT_STEPS=4; HMM=${HMM_K4:?Set HMM_K4 to the k=4 checkpoint} ;;
  2) ARM=prompt_only; CONDITION=state_prompt ;;
  3) ARM=mask_only; CONDITION=state_mask ;;
  *) echo "Expected array index 0, 1, 2 or 3" >&2; exit 2 ;;
esac
if [[ -z "${EPISODE_SUBSET:-}" && "$SEED" == 42 ]]; then
  EXPECTED_GAMEFILES=${EXPECTED_GAMEFILES:-ctrlg-alfworld/configs/eval_ood_seed42_games.txt}
fi
# Independent servers can share a node, but must never share logs or output files.
PORT=$((12000 + 4 * (SLURM_ARRAY_JOB_ID % 1000) + SLURM_ARRAY_TASK_ID))
OUTPUT="$RUN/$ARM"
mkdir -p logs "$RUN"
mkdir "$OUTPUT"
echo "Running $CONDITION on ${MODEL:-Qwen/Qwen3.5-9B} in $OUTPUT"
builtin source ctrlg-alfworld/slurm/alfworld_eval.sh "$CONDITION" "${EPISODES:-}" "${MAX_STEPS:-50}"
# EPISODES=0 is a server startup and client validation smoke test.
if [[ "$EPISODES" == 0 ]]; then exit 0; fi
python ctrlg-alfworld/scripts/check_grid_arm.py "$OUTPUT" "$CONDITION" "$EPISODES" \
  "${STATE_HMM_ALPHA:-0.5}" "${ACTION_HMM_ALPHA:-0.5}" "${MAX_HMM_PREFIX_TOKENS:-}"

# From the repository root, run mkdir -p logs before submitting.
# Both HMM contexts share the prompt-only and hard-masking-only controls.
# Outputs are written under $OUTPUT/{k8,k4,prompt_only,mask_only}/.
# Choose a fresh OUTPUT for each run or omit it for results/alfworld/grid_ARRAYID.
# Only prepend ALLOW_SKILLS_MISMATCH=1 when deliberately evaluating with different skills.
#
# Full grid (0 = k8, 1 = k4, 2 = prompt only, 3 = hard masking)
# MODEL='Qwen/Qwen3.5-9B' HMM_K8='results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824' HMM_K4='results/alfworld/hmm_context_model_9b_k4_v1/checkpoint-824' OUTPUT='results/alfworld/grid_9b' sbatch ctrlg-alfworld/slurm/eval_grid.sh
# MODEL='Qwen/Qwen3.5-4B' HMM_K8='results/alfworld/hmm_context_model_4b_k8_v1/checkpoint-824' HMM_K4='results/alfworld/hmm_context_model_4b_k4_v1/checkpoint-824' OUTPUT='results/alfworld/grid_4b' sbatch ctrlg-alfworld/slurm/eval_grid.sh
# MODEL='Qwen/Qwen3.5-2B' HMM_K8='results/alfworld/hmm_context_model_2b_k8_v1/checkpoint-824' HMM_K4='results/alfworld/hmm_context_model_2b_k4_v1/checkpoint-824' OUTPUT='results/alfworld/grid_2b' sbatch ctrlg-alfworld/slurm/eval_grid.sh
#
# Experiments H (4B) and I (9B) use three arms with state and action alpha both 0.5.
# MODEL='Qwen/Qwen3.5-4B' HMM_K8='results/alfworld/hmm_context_model_4b_k8_v1/checkpoint-824' sbatch --array=0,2-3 ctrlg-alfworld/slurm/eval_grid.sh
# MODEL='Qwen/Qwen3.5-9B' HMM_K8='results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824' sbatch --array=0,2-3 ctrlg-alfworld/slurm/eval_grid.sh
#
# Experiments E and F use the first 30 games. Only state alpha changes.
# MODEL='Qwen/Qwen3.5-9B' HMM_K8='results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824' EPISODES=30 STATE_HMM_ALPHA=1.0 ACTION_HMM_ALPHA=0.5 sbatch --array=0 ctrlg-alfworld/slurm/eval_grid.sh
# MODEL='Qwen/Qwen3.5-9B' HMM_K8='results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824' EPISODES=30 STATE_HMM_ALPHA=0.5 ACTION_HMM_ALPHA=0.5 sbatch --array=0 ctrlg-alfworld/slurm/eval_grid.sh
#
# G1 and G2 use the same 33 selected games. Submit both lines to run concurrently.
# MODEL='Qwen/Qwen3.5-9B' HMM_K8='results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824' EPISODE_SUBSET=ctrlg-alfworld/configs/diagnostic_games.tsv STATE_HMM_ALPHA=1.0 ACTION_HMM_ALPHA=0.5 sbatch --array=0 ctrlg-alfworld/slurm/eval_grid.sh
# MODEL='Qwen/Qwen3.5-9B' HMM_K8='results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824' EPISODE_SUBSET=ctrlg-alfworld/configs/diagnostic_games.tsv STATE_HMM_ALPHA=0.5 ACTION_HMM_ALPHA=0.5 sbatch --array=0 ctrlg-alfworld/slurm/eval_grid.sh

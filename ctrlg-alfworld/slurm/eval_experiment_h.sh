#!/bin/bash
#SBATCH -J alfworld-h
#SBATCH -p gpu-long
#SBATCH -t 72:00:00
#SBATCH --array=0-2%3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:h100-47:1
#SBATCH --exclude=xgpi17,xgpi18,xgpi15
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=e1121685@u.nus.edu

# From the repository root, run mkdir -p logs && sbatch ctrlg-alfworld/slurm/eval_experiment_h.sh
set -euo pipefail
WORKDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORKDIR"
MODEL=Qwen/Qwen3.5-4B
BEAM_SIZE=1
GAMES=ctrlg-alfworld/configs/eval_ood_seed42_games.txt
RUN="results/alfworld/experiment_h_4b_${SLURM_ARRAY_JOB_ID:?submit with sbatch}"
SERVER_HMM=""
EVAL_ARGS=(--hmm_context_steps 8 --max_hmm_context_tokens 1024)
case "${SLURM_ARRAY_TASK_ID:?submit with sbatch}" in
  0) ARM=prompt_only; CONDITION=state_prompt ;;
  1) ARM=mask_only; CONDITION=state_mask ;;
  2)
    ARM=k8
    CONDITION=state_ctrlg
    SERVER_HMM=${HMM_K8:-results/alfworld/hmm_context_model_4b_k8_v1/checkpoint-824}
    if [[ ! -r "$SERVER_HMM/config.json" ]]; then
      echo "Missing $SERVER_HMM/config.json. Set HMM_K8 to your Qwen3.5-4B k=8 checkpoint." >&2
      exit 2
    fi
    EVAL_ARGS+=(--hmm "$SERVER_HMM" --state_hmm_alpha 0.5 --action_hmm_alpha 0.5)
    ;;
  *) echo "Expected array index 0, 1 or 2" >&2; exit 2 ;;
esac

# Keep the standard grid directory names for scripts/summarize_results.py.
OUTPUT="$RUN/$ARM"
PORT=$((12000 + 3 * (SLURM_ARRAY_JOB_ID % 1000) + SLURM_ARRAY_TASK_ID))
mkdir -p logs "$RUN"
mkdir "$OUTPUT"
echo "Experiment H$((SLURM_ARRAY_TASK_ID + 1)) $CONDITION on $MODEL, output=$OUTPUT"

source ctrlg-alfworld/slurm/setup_runtime.sh
export TMPDIR=/tmp
export ALFWORLD_DATA="${ALFWORLD_DATA:-$WORKDIR/alfworld_data}"
export HF_HOME="${HF_HOME:-$WORKDIR/.hf_cache}"
export TOKENIZERS_PARALLELISM=false
export CTRLG_GUIDANCE_MEMORY_GIB=22 VLLM_GPU_MEMORY_UTILIZATION=0.45
export VLLM_MAX_MODEL_LEN=16384 VLLM_MAX_NUM_SEQS=8 CTRLG_LOOKAHEAD_CACHE_SIZE=4
unset ALLOW_HMM_PROMPT_MISMATCH CTRLG_HMM_PATH

sha256sum --check <<'HASHES'
83d19521496ba8f63b07bd2033b151104c910ec922acac2ce504fa3c20b38d5d  ctrlg-alfworld/templates/SKILLS.md
139984a94047aff1525b978ab8d8fe24092b85b76a505a1b6f976e8c98616881  ctrlg-alfworld/configs/config_tw.yaml
4295a9054efcc897281124c11a2a2b50c8eba16006d1b5b6d1c9a49c0c25a244  ctrlg-alfworld/configs/eval_ood_seed42_games.txt
HASHES
source ctrlg-alfworld/slurm/start_vllm.sh

python -u ctrlg-alfworld/scripts/run_eval.py \
  --backend vllm --base_url "http://127.0.0.1:$PORT/v1" --server_manifest "$SERVER_MANIFEST" \
  --model "$MODEL" --condition "$CONDITION" --thinking on "${EVAL_ARGS[@]}" \
  --split eval_out_of_distribution --seed 42 --beam_size "$BEAM_SIZE" --max_steps 50 \
  --num_episodes 134 --expected_gamefiles "$GAMES" --out "$OUTPUT"

python - "$OUTPUT/summary_${CONDITION}.json" "$CONDITION" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    summary = json.load(f)
condition = sys.argv[2]
m = summary["metrics"]
guided = condition == "state_ctrlg"
masked = condition != "state_prompt"
if summary["condition"] != condition or m["episodes"] != 134:
    raise SystemExit("Wrong condition or incomplete Experiment H evaluation")
if summary["factors"] != dict(use_state=True, use_state_dfa=masked, use_action_dfa=masked, use_hmm=guided):
    raise SystemExit("Unexpected masking or HMM configuration")
if bool(summary["hmm_sha256"]) != guided or summary["hmm_sha256"] != summary["server_runtime"].get("hmm_sha256"):
    raise SystemExit("Unexpected or mismatched HMM checkpoint")
if guided and summary["hmm_provenance"].get("enable_thinking", True) is not True:
    print("Warning: H3 used a thinking-off HMM with thinking-on evaluation.", file=sys.stderr)
for phase, rate in (("state", "state_hmm_applied_rate"), ("action", "hmm_applied_rate")):
    if summary[phase + "_hmm_alpha"] != (0.5 if guided else None) or m[rate] != int(guided):
        raise SystemExit(f"Unexpected {phase} guidance strength or application rate")
seconds = m["head_latency_seconds"] + m["action_latency_seconds"]
print(f"{condition} solved {m['successes']}/134 in {m['actions']/134:.2f} mean steps, "
      f"{seconds/134:.2f} generation seconds per episode")
PY

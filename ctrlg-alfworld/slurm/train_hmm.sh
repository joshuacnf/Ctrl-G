#!/bin/bash
#SBATCH -J alfworld-hmm
#SBATCH -p gpu-long
#SBATCH -t 72:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --gres=gpu:h100-47:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=e1121685@u.nus.edu

set -euo pipefail

WORKDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORKDIR"
mkdir -p logs
source .venv-alfworld/bin/activate

MODEL=${MODEL:-Qwen/Qwen3.5-9B}
DATA_DIR=${DATA_DIR:?Set DATA_DIR to the build_hmm_data.py output directory}
OUTPUT=${OUTPUT:-results/alfworld/hmm_context_model_9b_v1}
HIDDEN_STATES=${HIDDEN_STATES:-4096}
TRAIN_CHUNKS=${TRAIN_CHUNKS:-8}
EM_SCHEDULE=${EM_SCHEDULE:-'8,1;4,2;2,4;100,8'}
RESUME_CHECKPOINT=${RESUME_CHECKPOINT:-0}
ALLOW_CHECKPOINT_ROLLBACK=${ALLOW_CHECKPOINT_ROLLBACK:-0}
RESUME_ARGS=(--checkpoint "$RESUME_CHECKPOINT")
if [[ "$ALLOW_CHECKPOINT_ROLLBACK" == 1 ]]; then
  RESUME_ARGS+=(--allow_checkpoint_rollback)
elif [[ "$ALLOW_CHECKPOINT_ROLLBACK" != 0 ]]; then
  echo "ALLOW_CHECKPOINT_ROLLBACK must be 0 or 1" >&2
  exit 1
fi
BATCH_SIZE=${BATCH_SIZE:-32}
SEED=${SEED:-42}
SAVE_PER_STEP=${SAVE_PER_STEP:-8}
DATASET=alfworld_actions
export PYTHONPATH="$WORKDIR/ctrlg-alfworld/src:$WORKDIR${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import json,sys; from ctrlg_alfworld.prompts import PROMPT_FORMAT; m=json.load(open(sys.argv[1])); assert m.get("prompt_format")==PROMPT_FORMAT, "old/mixed prompt_format: rebuild training data"' "$DATA_DIR/${DATASET}.metadata.json"

if [[ ! "$RESUME_CHECKPOINT" =~ ^[0-9]+$ ]]; then
  echo "RESUME_CHECKPOINT must be a nonnegative integer" >&2
  exit 1
fi

if (( RESUME_CHECKPOINT == 0 )); then
  # mkdir reserves a fresh output atomically, before metadata or LVD writes.
  # A failed initialization intentionally leaves its output for inspection.
  mkdir -p "$(dirname "$OUTPUT")"
  if ! mkdir "$OUTPUT"; then
    echo "fresh training requires a new OUTPUT directory: $OUTPUT" >&2
    exit 1
  fi
  cp "$DATA_DIR/${DATASET}.metadata.json" "$OUTPUT/training_data_metadata.json"

  read -r VOCAB_SIZE EOS_TOKEN_ID < <(
    python -c \
      "from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained('$MODEL'); print(len(t), t.eos_token_id)"
  )

  echo "Running distillation/lvd_hmm.py"
  python distillation/lvd_hmm.py \
    --sequences_file "$DATA_DIR/${DATASET}.lvd" \
    --embeddings_file "$DATA_DIR/${DATASET}.lvd.embeddings" \
    --hidden_states "$HIDDEN_STATES" \
    --vocab_size "$VOCAB_SIZE" \
    --eos_token_id "$EOS_TOKEN_ID" \
    --kmeans_iterations 100 \
    --pseudocount 0.001 \
    --seed "$SEED" \
    --output_file "$OUTPUT/checkpoint-0"
else
  if [[ ! -d "$OUTPUT/checkpoint-$RESUME_CHECKPOINT" ]]; then
    echo "resume checkpoint does not exist: $OUTPUT/checkpoint-$RESUME_CHECKPOINT" >&2
    exit 1
  fi
  if [[ ! -f "$OUTPUT/training_data_metadata.json" ]] || \
     ! cmp -s "$DATA_DIR/${DATASET}.metadata.json" "$OUTPUT/training_data_metadata.json"; then
    echo "training data metadata is missing or differs from the original run" >&2
    exit 1
  fi
  echo "Resuming from $OUTPUT/checkpoint-$RESUME_CHECKPOINT"
fi

# Validate resume/rollback before starting distributed workers. The trainer
# repeats this check under its writer lock before appending to the log.
python -c 'import sys; from ctrlg.checkpoints import validate_checkpoint_output; validate_checkpoint_output(sys.argv[1], int(sys.argv[2]), allow_checkpoint_rollback=sys.argv[3] == "1")' "$OUTPUT" "$RESUME_CHECKPOINT" "$ALLOW_CHECKPOINT_ROLLBACK"

echo "Running distillation/train_hmm.py"
torchrun --standalone --nproc_per_node=1 distillation/train_hmm.py \
  --model_path "$OUTPUT" \
  "${RESUME_ARGS[@]}" \
  --save_per_step "$SAVE_PER_STEP" \
  --data_path "$DATA_DIR" \
  --dataset "$DATASET" \
  --total_chunks "$TRAIN_CHUNKS" \
  --batch_size "$BATCH_SIZE" \
  --em_schedule "$EM_SCHEDULE" \
  --dropout 0.001 \
  --pseudocount 0.001 \
  --seed "$SEED" \
  --log_file "$OUTPUT/train.log"

SCHEDULED_FINAL_CHECKPOINT=$(
  python -c 'import sys; print(int(sys.argv[1]) + sum(int(a) * int(b) for a, b in (part.split(",") for part in sys.argv[2].split(";") if part)))' "$RESUME_CHECKPOINT" "$EM_SCHEDULE"
)
BEST_CHECKPOINT=$(
  python ctrlg-alfworld/scripts/select_best_hmm_checkpoint.py \
    --log "$OUTPUT/train.log" \
    --model-path "$OUTPUT" \
    --out "$OUTPUT/checkpoint_selection.json"
)
# EVAL_CHECKPOINT is an explicit escape hatch. FINAL_CHECKPOINT remains a
# backwards-compatible alias for existing job submissions.
EVAL_CHECKPOINT=${EVAL_CHECKPOINT:-${FINAL_CHECKPOINT:-$BEST_CHECKPOINT}}
if [[ ! -d "$OUTPUT/checkpoint-$EVAL_CHECKPOINT" ]]; then
  echo "selected checkpoint does not exist: $OUTPUT/checkpoint-$EVAL_CHECKPOINT" >&2
  exit 1
fi
echo "scheduled final checkpoint: $SCHEDULED_FINAL_CHECKPOINT"
echo "best saved checkpoint by output-conditional dev log-likelihood: $BEST_CHECKPOINT"
echo "evaluating checkpoint: $EVAL_CHECKPOINT"
python ctrlg-alfworld/scripts/evaluate_hmm_fit.py \
  --hmm "$OUTPUT/checkpoint-$EVAL_CHECKPOINT" \
  --data-dir "$DATA_DIR" \
  --dataset "$DATASET" \
  --batch-size "$BATCH_SIZE" \
  --out "$OUTPUT/held_out_fit.json"

# From the repository root, run mkdir -p logs before submitting.
# Fresh training requires an OUTPUT directory that does not already exist.
# DATA_DIR=results/alfworld/hmm_context_data_9b_k4_b1024_v1 MODEL=Qwen/Qwen3.5-9B OUTPUT=results/alfworld/hmm_context_model_9b_k4_v1 sbatch ctrlg-alfworld/slurm/train_hmm.sh
# DATA_DIR=results/alfworld/hmm_context_data_9b_k8_b1024_v1 MODEL=Qwen/Qwen3.5-9B OUTPUT=results/alfworld/hmm_context_model_9b_k8_v1 sbatch ctrlg-alfworld/slurm/train_hmm.sh
# DATA_DIR=results/alfworld/hmm_context_data_4b_k4_b1024_v1 MODEL=Qwen/Qwen3.5-4B OUTPUT=results/alfworld/hmm_context_model_4b_k4_v1 sbatch ctrlg-alfworld/slurm/train_hmm.sh
# DATA_DIR=results/alfworld/hmm_context_data_4b_k8_b1024_v1 MODEL=Qwen/Qwen3.5-4B OUTPUT=results/alfworld/hmm_context_model_4b_k8_v1 sbatch ctrlg-alfworld/slurm/train_hmm.sh
#
# Resume examples for reaching step 824. Check the latest saved step and matching DATA_DIR first.
# Resuming behind a newer checkpoint requires ALLOW_CHECKPOINT_ROLLBACK=1 and can prune later steps.
# RESUME_CHECKPOINT=776 EM_SCHEDULE='6,8' DATA_DIR=results/alfworld/hmm_context_data_2b_k4_b1024_v1 MODEL=Qwen/Qwen3.5-2B OUTPUT=results/alfworld/hmm_context_model_2b_k4_v1 sbatch ctrlg-alfworld/slurm/train_hmm.sh
# RESUME_CHECKPOINT=616 EM_SCHEDULE='26,8' DATA_DIR=results/alfworld/hmm_context_data_2b_k8_b1024_v1 MODEL=Qwen/Qwen3.5-2B OUTPUT=results/alfworld/hmm_context_model_2b_k8_v1 sbatch ctrlg-alfworld/slurm/train_hmm.sh

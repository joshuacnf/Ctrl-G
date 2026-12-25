#!/bin/bash
#SBATCH -J alfworld-e-alpha05
#SBATCH -p gpu-long
#SBATCH -t 12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:h100-47:1
#SBATCH --exclude=xgpi17,xgpi18,xgpi15
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=e1121685@u.nus.edu

# From the repository root, run mkdir -p logs && sbatch ctrlg-alfworld/slurm/eval_experiment_e.sh
set -euo pipefail
WORKDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORKDIR"
MODEL=Qwen/Qwen3.5-9B
SERVER_HMM=${HMM_K8:-results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824}
OUTPUT="results/alfworld/experiment_e_9b_k8_${SLURM_JOB_ID:?submit with sbatch}"
GAMES=ctrlg-alfworld/configs/experiment_d_games.txt
mkdir -p logs results/alfworld
mkdir "$OUTPUT"

source ctrlg-alfworld/slurm/setup_runtime.sh
export TMPDIR=/tmp
export ALFWORLD_DATA="${ALFWORLD_DATA:-$WORKDIR/alfworld_data}"
export HF_HOME="${HF_HOME:-$WORKDIR/.hf_cache}"
export TOKENIZERS_PARALLELISM=false
export CTRLG_GUIDANCE_MEMORY_GIB=22 VLLM_GPU_MEMORY_UTILIZATION=0.45
export VLLM_MAX_MODEL_LEN=16384 VLLM_MAX_NUM_SEQS=8 CTRLG_LOOKAHEAD_CACHE_SIZE=4

# Check the files used by D before starting the GPU server.
sha256sum --check <<'HASHES'
83d19521496ba8f63b07bd2033b151104c910ec922acac2ce504fa3c20b38d5d  ctrlg-alfworld/templates/SKILLS.md
139984a94047aff1525b978ab8d8fe24092b85b76a505a1b6f976e8c98616881  ctrlg-alfworld/configs/config_tw.yaml
759dba8b1edf1bdaad9b5e2af17973efa24fd51e77b4ebaeacdd2193ddc01c23  ctrlg-alfworld/configs/experiment_d_games.txt
HASHES
source ctrlg-alfworld/slurm/start_vllm.sh
python - "$SERVER_MANIFEST" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    server = json.load(f)
if server["hmm_sha256"] != "241ebfe29f58ac83288372ba90227ec77daa4df33a06929b50341b50d0c24a32":
    raise SystemExit("Checkpoint differs from Experiment D")
PY

python -u ctrlg-alfworld/scripts/run_eval.py \
  --backend vllm --base_url "http://127.0.0.1:$PORT/v1" --server_manifest "$SERVER_MANIFEST" \
  --model "$MODEL" --condition state_ctrlg --thinking on --hmm "$SERVER_HMM" \
  --hmm_context_steps 8 --max_hmm_context_tokens 1024 --action_hmm_alpha 0.5 \
  --split eval_out_of_distribution --seed 42 --beam_size 1 --max_steps 50 \
  --num_episodes 30 --expected_gamefiles "$GAMES" --out "$OUTPUT/k8"

python - "$OUTPUT/k8/summary_state_ctrlg.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    summary = json.load(f)
m = summary["metrics"]
if (summary["state_hmm_alpha"], summary["action_hmm_alpha"]) != (1.0, 0.5):
    raise SystemExit("Unexpected HMM strengths")
if m["episodes"] != 30 or m["state_hmm_applied_rate"] != 1 or m["hmm_applied_rate"] != 1:
    raise SystemExit("Incomplete Experiment E run or missing HMM guidance")
print(f"Experiment E solved {m['successes']}/30 in {m['actions']/30:.2f} mean steps")
PY
echo "Experiment E results: $OUTPUT"

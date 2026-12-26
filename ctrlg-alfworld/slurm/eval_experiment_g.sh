#!/bin/bash
#SBATCH -J alfworld-g
#SBATCH -p gpu-long
#SBATCH -t 12:00:00
#SBATCH --array=0-1%2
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

# From the repository root, run mkdir -p logs && sbatch ctrlg-alfworld/slurm/eval_experiment_g.sh
set -euo pipefail
WORKDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORKDIR"
MODEL=Qwen/Qwen3.5-9B
SERVER_HMM=${HMM_K8:-results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824}
case "${SLURM_ARRAY_TASK_ID:?submit with sbatch}" in
  0) ARM=G1; STATE_ALPHA=1.0 ;;
  1) ARM=G2; STATE_ALPHA=0.5 ;;
  *) echo "Expected array index 0 or 1" >&2; exit 2 ;;
esac
RUN="results/alfworld/experiment_g_9b_k8_${SLURM_ARRAY_JOB_ID:?submit with sbatch}"
OUTPUT="$RUN/$ARM"
GAMES=ctrlg-alfworld/configs/experiment_g_games.tsv
# The two servers can share a host. Give them distinct ports and manifests.
PORT=$((8000 + 2 * (SLURM_ARRAY_JOB_ID % 1000) + SLURM_ARRAY_TASK_ID))
mkdir -p logs "$RUN"
mkdir "$OUTPUT"
echo "Experiment $ARM with state alpha=$STATE_ALPHA and action alpha=0.5 on 33 games"

source ctrlg-alfworld/slurm/setup_runtime.sh
export TMPDIR=/tmp
export ALFWORLD_DATA="${ALFWORLD_DATA:-$WORKDIR/alfworld_data}"
export HF_HOME="${HF_HOME:-$WORKDIR/.hf_cache}"
export TOKENIZERS_PARALLELISM=false
export CTRLG_GUIDANCE_MEMORY_GIB=22 VLLM_GPU_MEMORY_UTILIZATION=0.45
export VLLM_MAX_MODEL_LEN=16384 VLLM_MAX_NUM_SEQS=8 CTRLG_LOOKAHEAD_CACHE_SIZE=4

# Freeze the original skills and environment and the selected game identities.
sha256sum --check <<'HASHES'
83d19521496ba8f63b07bd2033b151104c910ec922acac2ce504fa3c20b38d5d  ctrlg-alfworld/templates/SKILLS.md
139984a94047aff1525b978ab8d8fe24092b85b76a505a1b6f976e8c98616881  ctrlg-alfworld/configs/config_tw.yaml
255f64e4b8693ae001470c0cf32ee87ef5974978fface10d67c48d2e127c4b31  ctrlg-alfworld/configs/experiment_g_games.tsv
HASHES
source ctrlg-alfworld/slurm/start_vllm.sh
python - "$SERVER_MANIFEST" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    server = json.load(f)
if server["hmm_sha256"] != "241ebfe29f58ac83288372ba90227ec77daa4df33a06929b50341b50d0c24a32":
    raise SystemExit("Expected the k8 checkpoint used in Experiments E and F")
PY

python -u ctrlg-alfworld/scripts/run_eval.py \
  --backend vllm --base_url "http://127.0.0.1:$PORT/v1" --server_manifest "$SERVER_MANIFEST" \
  --model "$MODEL" --condition state_ctrlg --thinking on --hmm "$SERVER_HMM" \
  --hmm_context_steps 8 --max_hmm_context_tokens 1024 \
  --state_hmm_alpha "$STATE_ALPHA" --action_hmm_alpha 0.5 \
  --split eval_out_of_distribution --seed 42 --beam_size 1 --max_steps 50 \
  --num_episodes 33 --episode_subset "$GAMES" --out "$OUTPUT/k8"

python - "$OUTPUT/k8/summary_state_ctrlg.json" "$ARM" "$GAMES" <<'PY'
import json
import sys
from pathlib import Path

summary_path, arm, manifest = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
with summary_path.open() as f:
    summary = json.load(f)
m = summary["metrics"]
if (summary["state_hmm_alpha"], summary["action_hmm_alpha"]) != ({"G1": 1.0, "G2": 0.5}[arm], 0.5):
    raise SystemExit("Unexpected HMM strengths")
expected = [line.split("\t") for line in manifest.read_text().splitlines()]
actual = [[str(n), "/".join(Path(g).parts[-3:])]
          for n, g in zip(summary["episode_numbers"], summary["episode_gamefiles"], strict=True)]
if actual != expected:
    raise SystemExit("Game order differs from Experiment G manifest")
if m["episodes"] != 33 or m["state_hmm_applied_rate"] != 1 or m["hmm_applied_rate"] != 1:
    raise SystemExit("Incomplete Experiment G run or missing HMM guidance")
# Read only completed trajectories. No ground-truth fields enter generation.
episodes = steps = mismatches = repeats = inadmissible_opens = 0
with summary_path.with_name("eval_state_ctrlg.jsonl").open() as trace:
    for line in trace:
        episodes += 1
        previous = "none"
        for step in json.loads(line)["steps"]:
            steps += 1
            mismatches += step["state_fields"].get("previous_action") != previous
            repeats += step["action"] == previous
            if "open_declared_closed_receptacle" in step["activated_policies"]:
                inadmissible_opens += step["action"].startswith("open ") and not step["action_was_admissible"]
            previous = step["action"]
if (episodes, steps) != (m["episodes"], m["actions"]):
    raise SystemExit("Trace and summary counts disagree")
diagnostics = {
    "episodes": episodes, "steps": steps,
    "previous_action_mismatches": mismatches,
    "consecutive_repeats": repeats,
    "inadmissible_forced_opens": inadmissible_opens,
    "inadmissible_actions": steps - m["admissible_actions"],
}
with summary_path.with_name("state_diagnostics.json").open("x") as f:
    json.dump(diagnostics, f, indent=2)
print(json.dumps(diagnostics))
print(f"Experiment {arm} solved {m['successes']}/33 in {steps/33:.2f} mean steps")
PY
echo "Experiment $ARM results: $OUTPUT"

"""Verify Slurm routing without submitting jobs, starting vLLM or loading a checkpoint."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_grid_arm", ROOT / "scripts/check_grid_arm.py")
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)
BASH = shutil.which("bash")


def test_manifests_match_historical_games():
    path = ROOT / "configs/eval_ood_seed42_games.txt"
    games = path.read_text().splitlines(keepends=True)
    assert len(games) == len(set(games)) == 134
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "4295a9054efcc897281124c11a2a2b50c8eba16006d1b5b6d1c9a49c0c25a244"
    assert hashlib.sha256("".join(games[:30]).encode()).hexdigest() == "759dba8b1edf1bdaad9b5e2af17973efa24fd51e77b4ebaeacdd2193ddc01c23"
    for row in (ROOT / "configs/diagnostic_games.tsv").read_text().splitlines():
        number, game = row.split("\t")
        assert games[int(number) - 1].strip() == game


def test_default_grid_and_slurm_mail():
    assert "#SBATCH --array=0-3" in (ROOT / "slurm/eval_grid.sh").read_text().splitlines()
    for script in (ROOT / "slurm").glob("*.sh"):
        header = script.read_text().splitlines()
        if any(line.startswith("#SBATCH") for line in header):
            assert "#SBATCH --mail-type=BEGIN,END,FAIL" in header, script
            assert "#SBATCH --mail-user=e1121685@u.nus.edu" in header, script


@pytest.mark.skipif(not BASH, reason="Requires Bash")
@pytest.mark.parametrize("setting, expected", [("", "on"), ("off", "off")])
def test_bulk_collection_default_and_override(setting, expected):
    result = subprocess.run(
        [BASH, "-c", 'sbatch() { printf "%s\\n" "$@"; }; source "$1"', "submit",
         str(ROOT / "scripts/submit_all.sh")],
        env={"PATH": os.environ["PATH"], "THINKING": setting},
        text=True, capture_output=True, check=True, timeout=10,
    )
    jobs = [line for line in result.stdout.splitlines() if line.startswith("--export=")]
    assert jobs
    for job in jobs:
        assert f",THINKING={expected}," in job
        assert job.endswith("_thinking_off") == (expected == "off")


@pytest.mark.skipif(not BASH, reason="Requires Bash")
@pytest.mark.parametrize("k4", [False, True])
def test_failure_reports_use_available_grid_arms(tmp_path, k4):
    arms = {"k8": "ctrlg", "prompt_only": "prompt", "mask_only": "mask"}
    if k4:
        arms["k4"] = "ctrlg"
    for arm, condition in arms.items():
        (tmp_path / arm).mkdir()
        (tmp_path / arm / f"eval_state_{condition}.jsonl").touch()
    result = subprocess.run(
        [BASH, "-c", 'python() { echo "$2"; }; source "$1" 9b', "format",
         str(ROOT / "scripts/generate_summary.sh")],
        env={"PATH": os.environ["PATH"], "RESULTS_ROOT": str(tmp_path)},
        text=True, capture_output=True, check=True, timeout=10,
    )
    for arm, condition in arms.items():
        assert result.stdout.count(f"/{arm}/eval_state_{condition}.jsonl") == 2


@pytest.fixture
def launch(tmp_path):
    if not BASH:
        pytest.skip("Slurm launcher requires Bash")
    (tmp_path / "ctrlg-alfworld").symlink_to(ROOT, target_is_directory=True)
    for k in (4, 8):
        checkpoint = tmp_path / f"custom checkpoint {k}"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}")
    harness = r'''
source() {
  case "$1" in
    */setup_runtime.sh) return 0 ;;
    */start_vllm.sh)
      HMM_PROMPT_ARGS=()
      SERVER_MANIFEST="$OUTPUT/server.json"
      printf '%s\n' "$SERVER_HMM" > "$OUTPUT/server_hmm"
      [[ "$CTRLG_GUIDANCE_MEMORY_GIB" == 22 && "$VLLM_GPU_MEMORY_UTILIZATION" == 0.45 ]] ;;
    *) exit 1 ;;
  esac
}
python() {
  printf '%s\n' "$@" > "$OUTPUT/args"
  exit 0
}
builtin source ctrlg-alfworld/slurm/eval_grid.sh
'''

    def run(index, **overrides):
        env = dict(PATH=os.environ["PATH"], SLURM_SUBMIT_DIR=str(tmp_path), SLURM_ARRAY_JOB_ID="5000",
                   SLURM_ARRAY_TASK_ID=str(index), HMM_K8=str(tmp_path / "custom checkpoint 8"),
                   HMM_K4=str(tmp_path / "custom checkpoint 4"), SERVER_HMM="stale", PORT="9999")
        env.update(overrides)
        return subprocess.run([BASH, "-c", harness], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=15)
    return run


def test_isolated_grid_tasks(launch, tmp_path):
    urls = set()
    for index, (arm, condition, k) in enumerate([
        ("k8", "state_ctrlg", 8), ("k4", "state_ctrlg", 4),
        ("prompt_only", "state_prompt", 8), ("mask_only", "state_mask", 8),
    ]):
        result = launch(index)
        assert result.returncode == 0, result.stderr
        out = tmp_path / "results/alfworld/grid_5000" / arm
        args = (out / "args").read_text().splitlines()
        assert args[:2] == ["-u", "ctrlg-alfworld/scripts/run_eval.py"]
        opts = dict(zip(args[2::2], args[3::2], strict=True))
        assert opts["--model"] == "Qwen/Qwen3.5-9B"
        assert opts["--condition"] == condition
        assert opts["--num_episodes"] == "134"
        assert opts["--thinking"] == "on"
        assert opts["--beam_size"] == "1"
        assert opts["--hmm_context_steps"] == str(k)
        assert opts["--expected_gamefiles"] == "ctrlg-alfworld/configs/eval_ood_seed42_games.txt"
        assert tmp_path / opts["--out"] == out
        urls.add(opts["--base_url"])
        guided = condition == "state_ctrlg"
        checkpoint = str(tmp_path / f"custom checkpoint {k}") if guided else None
        assert (out / "server_hmm").read_text().strip() == (checkpoint or "")
        assert opts.get("--hmm") == checkpoint
        for phase in ("state", "action"):
            assert opts.get(f"--{phase}_hmm_alpha") == ("0.5" if guided else None)
    assert len(urls) == 4
    assert launch(0).returncode != 0


@pytest.mark.parametrize("subset,state,limit,count", [
    ("", "1", "0", "30"), ("", "1", "", "30"), ("", "0.5", "", "30"),
    ("ctrlg-alfworld/configs/diagnostic_games.tsv", "1", "", "33"),
    ("ctrlg-alfworld/configs/diagnostic_games.tsv", "0.5", "", "33"),
    ("", "0.5", "", "134"),
])
def test_ablation_overrides(launch, tmp_path, subset, state, limit, count):
    result = launch(0, EPISODE_SUBSET=subset, EPISODES="" if subset else count,
                    STATE_HMM_ALPHA=state, ACTION_HMM_ALPHA="0.75", MAX_HMM_PREFIX_TOKENS=limit,
                    MODEL="Qwen/Qwen3.5-4B", OUTPUT="my results")
    assert result.returncode == 0, result.stderr
    args = (tmp_path / "my results/k8/args").read_text().splitlines()
    opts = dict(zip(args[2::2], args[3::2], strict=True))
    assert opts["--model"] == "Qwen/Qwen3.5-4B"
    assert opts["--state_hmm_alpha"] == state
    assert opts.get("--action_hmm_alpha") == (None if limit else "0.75")
    assert opts.get("--max_hmm_prefix_tokens", "") == limit
    assert opts["--num_episodes"] == count
    assert opts.get("--episode_subset", "") == subset
    assert ("--expected_gamefiles" in opts) == (not subset)


def test_completed_arm_checks():
    metrics = dict(episodes=1, actions=2, state_hmm_applied_rate=1, hmm_applied_rate=1,
                   admissible_actions=1)
    summary = dict(condition="state_ctrlg", metrics=metrics, hmm_sha256="hash",
                   server_runtime={"hmm_sha256": "hash"}, max_hmm_prefix_tokens=None,
                   state_hmm_alpha=0.5, action_hmm_alpha=0.5,
                   factors=dict(use_state=True, use_state_dfa=True, use_action_dfa=True, use_hmm=True))
    check.check_summary(summary, "state_ctrlg", 1, 0.5, 0.5, None)
    metrics["hmm_applied_rate"] = 0
    with pytest.raises(ValueError, match="action guidance rate"):
        check.check_summary(summary, "state_ctrlg", 1, 0.5, 0.5, None)
    summary.update(max_hmm_prefix_tokens=0, action_hmm_alpha=None)
    check.check_summary(summary, "state_ctrlg", 1, 0.5, 0.5, 0)
    step = dict(action="open cabinet 1", state_fields={"previous_action": "none"},
                activated_policies=["open_declared_closed_receptacle"], action_was_admissible=True)
    diagnostics = check.state_diagnostics(
        [json.dumps({"steps": [step, dict(step, action_was_admissible=False)]})], metrics)
    assert diagnostics == dict(episodes=1, steps=2, consecutive_repeats=1,
                               previous_action_mismatches=1, inadmissible_forced_opens=1, inadmissible_actions=1)

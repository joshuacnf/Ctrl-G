"""Check H's Slurm routing without starting vLLM or loading a checkpoint."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ExperimentHTests(unittest.TestCase):
    def test_full_manifest_matches_previous_evaluations(self):
        configs = ROOT / "configs"
        games = (configs / "eval_ood_seed42_games.txt").read_text().splitlines()
        self.assertEqual(len(games), 134)
        self.assertEqual(len(set(games)), 134)
        self.assertEqual(games[:30], (configs / "experiment_d_games.txt").read_text().splitlines())
        for row in (configs / "experiment_g_games.tsv").read_text().splitlines():
            number, path = row.split("\t")
            self.assertEqual(games[int(number) - 1], path)

    @unittest.skipUnless(shutil.which("bash"), "Slurm launcher requires Bash")
    def test_three_isolated_tasks(self):
        # Stop at the evaluation command and inspect both server and client inputs.
        harness = r'''
source() {
  case "$1" in
    */setup_runtime.sh) return 0 ;;
    */start_vllm.sh)
      [[ "$BEAM_SIZE" == 1 ]] || exit 1
      SERVER_MANIFEST="$OUTPUT/server.json"
      printf '%s\n' "$SERVER_HMM" > "$OUTPUT/server_hmm" ;;
    *) exit 1 ;;
  esac
}
if ! command -v sha256sum >/dev/null; then
  sha256sum() { shasum -a 256 "$@"; }
fi
python() {
  printf '%s\n' "$@" > "$OUTPUT/args"
  exit 0
}
builtin source ctrlg-alfworld/slurm/eval_experiment_h.sh
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ctrlg-alfworld").symlink_to(ROOT, target_is_directory=True)
            checkpoint = root / "custom 4b checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}")
            urls = set()
            for index, (arm, condition) in enumerate([
                ("prompt_only", "state_prompt"), ("mask_only", "state_mask"), ("k8", "state_ctrlg")
            ]):
                env = dict(os.environ, SLURM_SUBMIT_DIR=tmp, SLURM_ARRAY_JOB_ID="5000",
                           SLURM_ARRAY_TASK_ID=str(index), HMM_K8=str(checkpoint),
                           SERVER_HMM="stale", PORT="9999", BEAM_SIZE="4")
                result = subprocess.run(["bash", "-c", harness], cwd=tmp, env=env,
                                        capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                out = root / "results/alfworld/experiment_h_4b_5000" / arm
                args = (out / "args").read_text().splitlines()
                self.assertEqual(args[:2], ["-u", "ctrlg-alfworld/scripts/run_eval.py"])
                options = dict(zip(args[2::2], args[3::2], strict=True))
                self.assertEqual(options["--model"], "Qwen/Qwen3.5-4B")
                self.assertEqual(options["--condition"], condition)
                self.assertEqual(options["--num_episodes"], "134")
                self.assertEqual(options["--thinking"], "on")
                self.assertEqual(options["--beam_size"], "1")
                self.assertEqual(options["--hmm_context_steps"], "8")
                self.assertEqual(options["--expected_gamefiles"], "ctrlg-alfworld/configs/eval_ood_seed42_games.txt")
                self.assertEqual(root / options["--out"], out)
                urls.add(options["--base_url"])
                guided = arm == "k8"
                self.assertEqual((out / "server_hmm").read_text().strip(), str(checkpoint) if guided else "")
                self.assertEqual(options.get("--hmm"), str(checkpoint) if guided else None)
                for phase in ("state", "action"):
                    self.assertEqual(options.get(f"--{phase}_hmm_alpha"), "0.5" if guided else None)
            self.assertEqual(len(urls), 3)

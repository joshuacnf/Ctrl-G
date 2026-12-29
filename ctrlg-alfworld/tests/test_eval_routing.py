import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from ctrlg_alfworld.experiment import get_condition
from ctrlg_alfworld.skills import SkillSet


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_eval", ROOT / "scripts" / "run_eval.py")
run_eval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_eval)


class EvalRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skills = SkillSet.from_file(ROOT / "templates" / "SKILLS.md")

    def hmm_metadata(self):
        return {
            "skills_sha256": self.skills.content_sha256,
            "schema_version": self.skills.schema_version,
            "policy_version": self.skills.policy_version,
            "no_oracle_filtering": True,
            "constrained_state_collection": False,
            "hmm_sequence_format": "context_state_action_censored_v1",
            "hmm_context_format": "observable_trajectory_json_v1",
            "hmm_context_steps": 8, "max_hmm_context_tokens": 1024,
            "selection_policy": "all_observed_attempts",
            "model": "model-a",
            "tokenizer": "model-a",
            "prompt_format": "canonical_action_observation_v2",
        }

    def test_prompt_condition_uses_no_hmm(self):
        self.assertIsNone(run_eval.resolve_hmm_path(
            get_condition("state_prompt"), hmm="checkpoint"
        ))

    def test_ctrlg_requires_hmm(self):
        self.assertEqual(run_eval.resolve_hmm_path(
            get_condition("state_ctrlg"), hmm="checkpoint"
        ), "checkpoint")
        with self.assertRaisesRegex(ValueError, "requires --hmm"):
            run_eval.resolve_hmm_path(get_condition("state_ctrlg"), hmm=None)

    def test_mask_condition_never_loads_hmm(self):
        for checkpoint in (None, "checkpoint"):
            self.assertIsNone(run_eval.resolve_hmm_path(get_condition("state_mask"), hmm=checkpoint))

    def test_diagnostic_subset(self):
        numbers, games = run_eval.read_episode_subset(ROOT / "configs/diagnostic_games.tsv", 33)
        self.assertEqual(numbers, [
            36, 39, 43, 44, 47, 48, 54, 56, 58, 66, 71, 79, 81, 85, 86, 91, 94,
            98, 101, 103, 105, 108, 109, 110, 113, 115, 118, 121, 123, 124, 125, 127, 129,
        ])
        self.assertEqual(sum(g.startswith("pick_two_obj") for g in games), 16)
        self.assertTrue(set(games).isdisjoint((ROOT / "configs/eval_ood_seed42_games.txt").read_text().splitlines()[:30]))

    def test_reject_invalid_subsets(self):
        a, b = "task/a/game.tw-pddl", "task/b/game.tw-pddl"
        with tempfile.TemporaryDirectory() as directory:
            subset = Path(directory) / "games.tsv"
            for text in [f"1\t{a}", f"0\t{a}\n2\t{b}", f"2\t{a}\n1\t{b}", f"1\t{a}\n1\t{b}",
                         f"1\t{a}\n2\t{a}", f"1\t{a}\n2\tgame.tw-pddl", f"1\t{a}\n?\t{b}"]:
                with self.subTest(text=text), self.assertRaises(ValueError):
                    subset.write_text(text)
                    run_eval.read_episode_subset(subset, 2)

    def test_subset_skips_resets_and_checks_each_selected_game(self):
        games = [f"pick_and_place_simple/trial{i}/game.tw-pddl" for i in (4, 1, 3, 2, 5)]
        paths = ["/games/" + game for game in games]
        factory = SimpleNamespace(game_files=paths, init_env=Mock())
        env = factory.init_env.return_value
        environment = ModuleType("alfworld.agents.environment")
        environment.get_environment = Mock(return_value=Mock(return_value=factory))
        modules = {"alfworld": ModuleType("alfworld"), "alfworld.agents": ModuleType("alfworld.agents"),
                   "alfworld.agents.environment": environment}
        modules["alfworld"].agents = modules["alfworld.agents"]
        modules["alfworld.agents"].environment = environment
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules), \
                patch.object(run_eval, "HFBackend") as backend, patch.object(run_eval, "runtime_versions", return_value={}):
            root = Path(directory)
            subset = root / "games.tsv"
            subset.write_text("".join(f"{i}\t{games[i-1]}\n" for i in (2, 4, 5)))
            backend.return_value.cfg = run_eval.GenConfig()
            backend.return_value.tokenizer.encode.return_value = []
            argv = ["run_eval.py", "--backend", "hf", "--model", "test", "--condition", "state_mask",
                    "--device", "cpu", "--max_steps", "0", "--num_episodes", "3", "--episode_subset", str(subset)]
            def reset(game):
                return ["Welcome\n\nRoom\n\nYour task is to: look around"], {"extra.gamefile": [game]}

            env.reset.side_effect = [reset(p) for p in paths]
            with patch.object(sys, "argv", argv + ["--out", directory]):
                run_eval.main()
            self.assertEqual(env.reset.call_count, 5)
            self.assertEqual(factory.game_files, sorted(paths))
            summary = json.loads((root / "summary_state_mask.json").read_text())
            self.assertEqual(summary["episode_numbers"], [2, 4, 5])
            self.assertEqual(summary["episode_gamefiles"], [paths[1], paths[3], paths[4]])
            self.assertEqual(summary["metrics"]["episodes"], 3)

            env.reset.side_effect = [reset(paths[0]), reset(paths[2])]
            with patch.object(sys, "argv", argv + ["--out", str(root / "wrong")]), \
                    self.assertRaisesRegex(ValueError, "Episode order mismatch"):
                run_eval.main()

            # A short pilot consumes the prefix of the full manifest.
            manifest = root / "games.txt"
            manifest.write_text("\n".join(games))
            env.reset.side_effect = [reset(p) for p in paths]
            pilot = root / "pilot"
            with patch.object(sys, "argv", argv[:-2] + [
                    "--expected_gamefiles", str(manifest), "--out", str(pilot)]):
                run_eval.main()
            summary = json.loads((pilot / "summary_state_mask.json").read_text())
            self.assertEqual(summary["episode_gamefiles"], paths[:3])

    def test_hmm_provenance_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint-1"
            checkpoint.mkdir()
            metadata = self.hmm_metadata()
            path = root / run_eval.HMM_TRAINING_METADATA
            path.write_text(json.dumps(metadata))
            resolved, loaded = run_eval.validate_hmm_provenance(
                str(checkpoint), skillset=self.skills, model="model-a"
            )
            self.assertEqual(resolved, str(path.resolve()))
            self.assertEqual(loaded, metadata)
            for key, incompatible in (
                ("constrained_state_collection", True),
                ("hmm_sequence_format", "old_format"),
                ("hmm_context_format", "old_context"),
                ("hmm_context_steps", 2),
                ("max_hmm_context_tokens", 64),
                ("selection_policy", "executed_sample_only"),
            ):
                with self.subTest(field=key):
                    old = metadata[key]
                    metadata[key] = incompatible
                    path.write_text(json.dumps(metadata))
                    with self.assertRaisesRegex(ValueError, key):
                        run_eval.validate_hmm_provenance(str(checkpoint), skillset=self.skills, model="model-a")
                    metadata[key] = old
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "model"):
                run_eval.validate_hmm_provenance(
                    str(checkpoint), skillset=self.skills, model="model-b"
                )
            metadata["prompt_format"] = "decision_with_persistent_history_no_oracle_v1"
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "prompt_format"):
                run_eval.validate_hmm_provenance(
                    str(checkpoint), skillset=self.skills, model="model-a"
                )

    def test_skills_override_preserves_original_metadata(self):
        for training_hash in (self.skills.content_sha256, "old-skills"):
            with self.subTest(training_hash=training_hash), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / run_eval.HMM_TRAINING_METADATA
                metadata = {**self.hmm_metadata(), "skills_sha256": training_hash}
                path.write_text(json.dumps(metadata))
                original_bytes = path.read_bytes()
                if training_hash != self.skills.content_sha256:
                    with self.assertRaisesRegex(ValueError, "skills_sha256"):
                        run_eval.validate_hmm_provenance(directory, skillset=self.skills, model="model-a")
                _, loaded = run_eval.validate_hmm_provenance(
                    directory, skillset=self.skills, model="model-a", allow_skills_mismatch=True,
                )
                self.assertEqual(loaded, metadata)
                self.assertEqual(path.read_bytes(), original_bytes)

    def test_skills_override_preserves_other_provenance_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / run_eval.HMM_TRAINING_METADATA
            metadata = {**self.hmm_metadata(), "skills_sha256": "old-skills"}
            for key, incompatible in (
                ("model", "other-model"), ("tokenizer", "other-tokenizer"),
                ("schema_version", 2), ("policy_version", 2),
                ("prompt_format", "old-prompt"), ("no_oracle_filtering", False),
                ("constrained_state_collection", True),
                ("hmm_sequence_format", "old-format"), ("hmm_context_format", "old-context"),
                ("hmm_context_steps", 2), ("max_hmm_context_tokens", 512),
                ("selection_policy", "executed_sample_only"),
                ("skills_sha256", None), ("skills_sha256", ""), ("skills_sha256", 42),
            ):
                with self.subTest(field=key, value=incompatible):
                    path.write_text(json.dumps({**metadata, key: incompatible}))
                    with self.assertRaisesRegex(ValueError, key):
                        run_eval.validate_hmm_provenance(
                            directory, skillset=self.skills, model="model-a", allow_skills_mismatch=True,
                        )
            del metadata["skills_sha256"]
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "skills_sha256"):
                run_eval.validate_hmm_provenance(
                    directory, skillset=self.skills, model="model-a", allow_skills_mismatch=True,
                )

    def test_prompt_override_preserves_metadata_and_other_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / run_eval.HMM_TRAINING_METADATA
            metadata = {**self.hmm_metadata(), "prompt_format": "decision_with_persistent_history_no_oracle_v1",
                        "skills_sha256": "old-skills"}
            path.write_text(json.dumps(metadata))
            original_bytes = path.read_bytes()
            _, loaded = run_eval.validate_hmm_provenance(
                directory, skillset=self.skills, model="model-a",
                allow_skills_mismatch=True, allow_hmm_prompt_mismatch=True,
            )
            self.assertEqual(loaded, metadata)
            self.assertEqual(path.read_bytes(), original_bytes)
            for key, incompatible in (
                ("model", "other-model"), ("tokenizer", "other-tokenizer"),
                ("schema_version", 2), ("policy_version", 2),
                ("no_oracle_filtering", False), ("constrained_state_collection", True),
                ("hmm_sequence_format", "old-format"), ("hmm_context_format", "old-context"),
                ("hmm_context_steps", 2), ("max_hmm_context_tokens", 512),
                ("selection_policy", "executed_sample_only"), ("skills_sha256", None),
            ):
                with self.subTest(field=key):
                    path.write_text(json.dumps({**metadata, key: incompatible}))
                    with self.assertRaisesRegex(ValueError, key):
                        run_eval.validate_hmm_provenance(
                            directory, skillset=self.skills, model="model-a",
                            allow_skills_mismatch=True, allow_hmm_prompt_mismatch=True,
                        )
            path.unlink()
            with self.assertRaisesRegex(ValueError, "training_data_metadata"):
                run_eval.validate_hmm_provenance(
                    directory, skillset=self.skills, model="model-a", allow_hmm_prompt_mismatch=True,
                )

    def test_cli_records_overrides_and_original_provenance(self):
        alfworld = ModuleType("alfworld")
        agents = ModuleType("alfworld.agents")
        environment = ModuleType("alfworld.agents.environment")
        alfworld.agents = agents
        agents.environment = environment
        factory = SimpleNamespace(game_files=[], init_env=Mock())
        environment.get_environment = Mock(return_value=Mock(return_value=factory))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = {**self.hmm_metadata(), "skills_sha256": "old-skills",
                        "prompt_format": "decision_with_persistent_history_no_oracle_v1"}
            metadata_path = root / run_eval.HMM_TRAINING_METADATA
            metadata_path.write_text(json.dumps(metadata))
            config = root / "config.yaml"
            config.write_text("general: {}\nenv: {type: TestEnv}\n")
            for condition, enabled in [(c, t) for c in ("state_prompt", "state_ctrlg", "state_mask")
                                       for t in (True, False)]:
                with self.subTest(condition=condition, thinking=enabled), patch.dict(sys.modules, {
                    "alfworld": alfworld, "alfworld.agents": agents,
                    "alfworld.agents.environment": environment,
                }), patch.object(sys, "argv", [
                    str(ROOT / "scripts/run_eval.py"), "--model", "model-a",
                    "--hmm", directory, "--condition", condition,
                    "--config", str(config), "--out", directory,
                    "--backend", "hf", "--num_episodes", "0", "--device", "cpu", "--allow-skills-mismatch",
                    "--allow-hmm-prompt-mismatch",
                    *(["--allow-hmm-thinking-mismatch"] if not enabled else []),
                    *(["--state_hmm_alpha", "1", "--max_hmm_prefix_tokens", "0"]
                      if condition == "state_ctrlg" and not enabled else []),
                    *([] if enabled else ["--thinking", "off"]),
                ]), patch.object(run_eval, "HFBackend"), patch.object(run_eval, "runtime_versions", return_value={}):
                    for old_result in root.glob("summary_*.json"):
                        old_result.unlink()
                    for old_result in root.glob("eval_*.jsonl"):
                        old_result.unlink()
                    run_eval.main()
                    summary = json.loads((root / f"summary_{condition}.json").read_text())
                    self.assertTrue(summary["allow_skills_mismatch"])
                    self.assertTrue(summary["allow_hmm_prompt_mismatch"])
                    self.assertEqual(summary["prompt_format"], "canonical_action_observation_v2")
                    self.assertIs(summary["enable_thinking"], enabled)
                    self.assertEqual(summary["skills_sha256"], self.skills.content_sha256)
                    self.assertEqual(summary["hmm_provenance"], metadata if condition == "state_ctrlg" else None)
                    backend_kwargs = run_eval.HFBackend.call_args.kwargs
                    if condition == "state_ctrlg":
                        self.assertEqual(backend_kwargs["gen_config"].action_hmm_alpha, 0.5)
                        self.assertEqual(summary["hmm_context_steps"], 8)
                        self.assertEqual(summary["hmm_scope"], "state_and_action" if enabled else "state_only")
                        self.assertEqual(summary["action_hmm_alpha"], 0.5 if enabled else None)
                        self.assertEqual(summary["allow_hmm_thinking_mismatch"], not enabled)
                        state_alpha = 0.5 if enabled else 1.0
                        self.assertEqual(backend_kwargs["gen_config"].state_hmm_alpha, state_alpha)
                        self.assertEqual(summary["state_hmm_alpha"], state_alpha)
                    else:
                        self.assertIsNone(summary["action_hmm_alpha"])
                        self.assertIsNone(summary["state_hmm_alpha"])
                    self.assertIs(backend_kwargs["gen_config"].enable_thinking, enabled)
                    self.assertEqual(backend_kwargs["hmm_path"], directory if condition == "state_ctrlg" else None)
                    if condition == "state_mask":
                        self.assertEqual(summary["factors"], {
                            "use_state": True, "use_state_dfa": True,
                            "use_action_dfa": True, "use_hmm": False,
                        })
                        self.assertIsNone(summary["hmm_sha256"])
                        self.assertEqual(summary["hmm_scope"], "none")
            self.assertEqual(json.loads(metadata_path.read_text()), metadata)

    def test_thinking_transfer_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / run_eval.HMM_TRAINING_METADATA
            for training, evaluation in ((True, False), (False, True)):
                metadata = dict(self.hmm_metadata(), enable_thinking=training)
                path.write_text(json.dumps(metadata))
                kw = dict(skillset=self.skills, model="model-a", enable_thinking=evaluation)
                with self.assertRaisesRegex(ValueError, "thinking"):
                    run_eval.validate_hmm_provenance(directory, **kw)
                _, original = run_eval.validate_hmm_provenance(
                    directory, **kw, allow_hmm_thinking_mismatch=True)
                self.assertEqual(original, metadata)

    def test_missing_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for allow_skills_mismatch in (False, True):
                with self.subTest(allow_skills_mismatch=allow_skills_mismatch):
                    with self.assertRaisesRegex(ValueError, "training_data_metadata"):
                        run_eval.validate_hmm_provenance(
                            directory, skillset=self.skills, model="model-a",
                            allow_skills_mismatch=allow_skills_mismatch,
                        )


if __name__ == "__main__":
    unittest.main()

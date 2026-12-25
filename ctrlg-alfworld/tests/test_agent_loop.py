import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ctrlg_alfworld.agent_loop import parse_initial_observation, run_episode
from ctrlg_alfworld.experiment import condition_choices, get_condition
from ctrlg_alfworld.generation import TurnGeneration, parse_turn
from ctrlg_alfworld.skills import PolicyRule, SkillSet


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return "\n".join(message["content"] for message in messages) + ("\n<think>" if enable_thinking and add_generation_prompt else "")


STATE = (
    "{task: put, target_type: cup, target_id: unknown, target_location: unknown, "
    "held: none, at: countertop 1, dest: unknown, previous_action: none, "
    "arrived_receptacle_state: open, held_relation: none, search: "
    "{locations_searched: [], locations_to_search: [countertop 1]}, phase: search}"
)


class FakeBackend:
    def __init__(self):
        self.tokenizer = CharacterTokenizer()
        self.calls = []
        self.prompt_texts = []
        self.contexts = []
        self.hmm_flags = []

    def generate_turn(self, prompt_text, skillset, task_key, *, constrained, use_hmm, greedy_head, hmm_context):
        self.calls.append((task_key, constrained, skillset.content_sha256))
        self.prompt_texts.append(prompt_text)
        self.contexts.append(hmm_context)
        self.hmm_flags.append(use_hmm)
        enabled = getattr(getattr(self, "cfg", None), "enable_thinking", True)
        head = ("choose</think>" if enabled else "") + f"<state>{STATE}</state><action>"
        tail = "look</action>"
        parsed = parse_turn(head, tail, use_state=True, enable_thinking=enabled)
        return TurnGeneration(
            parsed=parsed,
            head_token_ids=tuple(self.tokenizer.encode(head)),
            action_token_ids=tuple(self.tokenizer.encode("look")),
            tail_token_ids=tuple(self.tokenizer.encode(tail)),
            hmm_prefix_token_ids=tuple(self.tokenizer.encode(parsed.hmm_prefix_text)),
            head_latency_seconds=0.01, action_latency_seconds=0.02,
            state_schema_valid=constrained,
            state_fields={},
            action_grammar_valid=constrained,
            policy_evaluable=constrained,
            policy_satisfied=constrained,
        )


class OneStepEnvironment:
    def reset(self):
        observation = (
            "-= Welcome to TextWorld, ALFRED! =-\n\nYou see a countertop 1.\n\n"
            "Your task is to: look around"
        )
        return [observation], {
            "extra.gamefile": ["/games/pick_and_place_simple/trial/game.tw-pddl"],
            "admissible_commands": [["look", "go to countertop 1"]],
        }

    def step(self, actions):
        self.actions = actions
        return ["Task complete."], [1], [True], {"won": [True]}


class AgentLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skills = SkillSet.from_file(
            Path(__file__).resolve().parents[1] / "templates" / "SKILLS.md"
        )

    def test_initial_observation_separates_room_and_task(self):
        room, task = parse_initial_observation(
            "welcome\n\nYou are in a kitchen.\n\nYou see a countertop 1.\n\n"
            "Your task is to: put a mug on shelf 1."
        )
        self.assertEqual(room, "You are in a kitchen.\n\nYou see a countertop 1.")
        self.assertEqual(task, "put a mug on shelf 1.")

    def test_expected_gamefile_checked_before_decoding(self):
        backend = FakeBackend()
        with self.assertRaisesRegex(ValueError, "Episode order mismatch"):
            run_episode(OneStepEnvironment(), backend, self.skills, "state_ctrlg",
                        expected_gamefile="pick_and_place_simple/other/game.tw-pddl")
        self.assertFalse(backend.calls)
        run_episode(OneStepEnvironment(), backend, self.skills, "state_ctrlg",
                    expected_gamefile="pick_and_place_simple/trial/game.tw-pddl")
        self.assertEqual(len(backend.calls), 1)

    def test_thinking_off_reaches_prompt_rendering_in_every_condition(self):
        prompts = []
        for condition in condition_choices():
            backend = FakeBackend()
            backend.cfg = SimpleNamespace(enable_thinking=False)
            episode = run_episode(OneStepEnvironment(), backend, self.skills, condition)
            self.assertFalse(episode.enable_thinking)
            self.assertTrue(episode.steps[0].parse_ok)
            self.assertEqual(episode.steps[0].thought, "")
            prompt = backend.prompt_texts[0]
            self.assertIn(self.skills.raw_markdown, prompt)
            self.assertIn("Do not emit a <think> block", prompt)
            self.assertFalse(prompt.endswith("<think>"))
            prompts.append(prompt)
        self.assertEqual(len(set(prompts)), 1)

    def test_decoder_never_receives_admissible_commands(self):
        prompts = []
        for name in condition_choices():
            backend = FakeBackend()
            record = run_episode(OneStepEnvironment(), backend, self.skills, name)
            condition = get_condition(name)
            self.assertTrue(record.success)
            self.assertEqual(record.task_description, "look around")
            self.assertEqual(backend.calls[0][0:2], ("put", condition.use_state_dfa))
            self.assertEqual(backend.hmm_flags, [condition.use_hmm])
            self.assertNotIn("look", repr(backend.calls[0]))
            self.assertNotIn("Your admissible actions", backend.prompt_texts[0])
            self.assertEqual(record.steps[0].admissible_gt, ["look", "go to countertop 1"])
            self.assertTrue(record.steps[0].action_was_admissible)
            saved = record.to_dict()["steps"][0]
            self.assertEqual(saved["state"], STATE)
            self.assertTrue(saved["state_schema_valid"])
            self.assertNotIn("decision", saved)
            self.assertNotIn("decision_fields", saved)
            prompts.append(backend.prompt_texts[0])
        self.assertTrue(all(prompt.encode() == prompts[0].encode() for prompt in prompts))

    def test_prompt_arm_records_rejected_requirements(self):
        state = STATE.replace("previous_action: none", "previous_action: open countertop 1").replace(
            "arrived_receptacle_state: open", "arrived_receptacle_state: closed",
        )
        with patch(f"{__name__}.STATE", state):
            record = run_episode(OneStepEnvironment(), FakeBackend(), self.skills, "state_prompt")
        saved = record.to_dict()["steps"][0]
        self.assertEqual(saved["rejected_required_policies"],
                         {"open_declared_closed_receptacle": "forbidden_by_restrictions"})
        self.assertTrue(saved["state_schema_valid"])
        self.assertTrue(saved["policy_evaluable"])

    def test_prompt_arm_keeps_valid_state_when_policy_language_is_empty(self):
        policies = tuple(PolicyRule(
            f"ban_{action.name}", 1, 90, (),
            {"forbid_action": {"action": action.name, "bindings": {}}},
        ) for action in self.skills.actions)
        skills = replace(self.skills, policies=policies)
        record = run_episode(OneStepEnvironment(), FakeBackend(), skills, "state_prompt")
        saved = record.to_dict()["steps"][0]
        self.assertTrue(saved["state_schema_valid"])
        self.assertEqual(saved["state_fields"]["held"], "none")
        self.assertFalse(saved["policy_evaluable"])
        self.assertIsNone(saved["policy_satisfied"])
        self.assertIn("empty_restricted_language", saved["policy_fallback_reason"])


if __name__ == "__main__":
    unittest.main()

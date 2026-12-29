import unittest
from pathlib import Path
from unittest.mock import Mock

from ctrlg_alfworld.prompts import Step, build_user_prompt, initial_user_prompt, render_prompt


class PromptTests(unittest.TestCase):
    def test_thinking_mode_controls_template_and_shipped_skill_instructions(self):
        skill = (Path(__file__).resolve().parents[1] / "templates/SKILLS.md").read_text()
        arguments = dict(skill_content=skill, task_description="put cup", initial_observation="room")
        default = initial_user_prompt(**arguments)
        self.assertEqual(default, initial_user_prompt(**arguments, enable_thinking=True))
        self.assertIn("Use the model's native thinking mode", default)
        off = initial_user_prompt(**arguments, enable_thinking=False)
        self.assertIn(skill, off)
        self.assertIn("Do not emit a <think> block", off)
        for enabled in (True, False):
            tokenizer = Mock()
            with self.assertWarns(DeprecationWarning):
                render_prompt(tokenizer, "system", "user", enable_thinking=enabled)
            self.assertIs(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"], enabled)

    def make_prompt(self, history=None):
        return build_user_prompt(
            skill_content="Keep searching systematically.",
            task_description="put a mug on shelf 1",
            initial_observation="You are in a kitchen.",
            current_observation="You see a countertop 1.",
            obs_history=history or [],
            use_state=True,
        )

    def test_initial_prompt_contains_task_and_no_oracle_list(self):
        with self.assertWarns(DeprecationWarning):
            prompt = self.make_prompt()
        self.assertIn("put a mug on shelf 1", prompt)
        self.assertNotIn("Your admissible actions", prompt)

    def test_history_starts_with_initial_observation(self):
        history = [Step(thought="private", action="look", observation="You see a shelf 1.")]
        with self.assertWarns(DeprecationWarning):
            prompt = self.make_prompt(history)
        self.assertLess(prompt.index("Initial observation:"), prompt.index("<action>look"))
        self.assertNotIn("private", prompt)

    def test_initial_message_preserves_legacy_bytes(self):
        arguments = dict(
            skill_content="raw skill bytes", task_description="find cup",
            initial_observation="room", current_observation="room", obs_history=[]
        )
        with self.assertWarns(DeprecationWarning):
            legacy = build_user_prompt(**arguments, use_state=True)
        self.assertEqual(legacy, initial_user_prompt("raw skill bytes", "find cup", "room"))

    def test_admissible_parameters_are_not_accepted(self):
        with self.assertRaises(TypeError):
            build_user_prompt(
                skill_content="x", task_description="x", initial_observation="x",
                current_observation="x", obs_history=[], use_state=True,
                admissible_actions=["look"],
            )


if __name__ == "__main__":
    unittest.main()

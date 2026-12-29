from dataclasses import dataclass
import warnings

ACTION_OPEN, ACTION_CLOSE = "<action>", "</action>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
STATE_OPEN, STATE_CLOSE = "<state>", "</state>"
PROMPT_FORMAT = "canonical_action_observation_v2"

SYSTEM_INSTRUCTION = "You are an expert agent operating in the ALFRED Embodied Environment."

SKILL_TEMPLATE = """## Skill Knowledge
Below is a skill document with learned strategies. Use these guidelines to inform your decisions:

{skill_content}
"""

@dataclass
class Step:
    thought: str
    action: str
    observation: str
    state: str = ""


def initial_user_prompt(skill_content, task_description, initial_observation, *, enable_thinking=True):
    """Create the initial message shared by collection and all evaluation arms."""
    skill = SKILL_TEMPLATE.format(skill_content=skill_content)
    instruction = (
        "Use only the task and observed trajectory. At each decision emit "
        "a <state>...</state> block followed by an <action>...</action> block. "
        + ("Use native thinking before the state. " if enable_thinking else
           "Do not emit a <think> block or reasoning prose. ")
        + "Only executed actions and environment feedback are retained.\n"
        + f"Task: {task_description}\nInitial observation:\n{initial_observation}"
    )
    return skill + "\n" + instruction


def build_user_prompt(
    skill_content: str,
    task_description: str,
    initial_observation: str,
    current_observation: str,
    obs_history: list[Step],
    *,
    use_state: bool,
    enable_thinking: bool = True,
):
    """Compatibility wrapper for callers using flattened history."""
    warnings.warn("build_user_prompt is deprecated. Use EpisodeHistory for multi-turn prompts.",
                  DeprecationWarning, stacklevel=2)
    parts = [initial_user_prompt(skill_content, task_description, initial_observation,
                                 enable_thinking=enable_thinking)]
    for h in obs_history:
        parts.append(f"{ACTION_OPEN}{h.action}{ACTION_CLOSE}\nObservation:\n{h.observation}")

    return "\n".join(parts)


class EpisodeHistory:
    """Append-only rendered chat, with a disposable generation continuation.

    Retain the canonical rendered chat, checking candidate appended messages
    against the complete template and actual tokenizer IDs before committing.
    This also rejects templates that rewrite prior assistant turns. No generated
    thought/state is ever passed back through the chat template.
    """

    def __init__(self, tokenizer, skill_content, task_description,
                 initial_observation, *, enable_thinking=True):
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        self.messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": initial_user_prompt(
                skill_content, task_description, initial_observation,
                enable_thinking=enable_thinking)},
        ]
        self.text = self._render(self.messages, generation=False)
        self.token_ids = self._encode(self.text)

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _render(self, messages, *, generation):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generation,
            enable_thinking=self.enable_thinking)

    def prompt(self):
        prompt = self._render(self.messages, generation=True)
        if not prompt.startswith(self.text) or self._encode(prompt)[:len(self.token_ids)] != self.token_ids:
            raise ValueError("chat template/tokenizer rewrites the canonical generation boundary")
        return prompt

    def commit(self, executed_action, observation):
        messages = self.messages + [
            {"role": "assistant", "content": f"{ACTION_OPEN}{executed_action}{ACTION_CLOSE}"},
            {"role": "user", "content": f"Observation:\n{observation}"},
        ]
        text = self._render(messages, generation=False)
        ids = self._encode(text)
        if not text.startswith(self.text) or ids[:len(self.token_ids)] != self.token_ids:
            raise ValueError("chat template/tokenizer rewrites committed canonical history")
        self.messages, self.text, self.token_ids = messages, text, ids


def render_prompt(
    tokenizer, system_prompt: str, user_prompt: str, *, enable_thinking: bool = True
) -> str:
    warnings.warn("render_prompt is deprecated. Use EpisodeHistory.prompt().",
                  DeprecationWarning, stacklevel=2)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


# ReAct gamefile-prefix -> few-shot key mapping (ysymyth/ReAct alfworld.ipynb)
TASK_PREFIXES = {
    "pick_and_place": "put",
    "pick_clean_then_place": "clean",
    "pick_heat_then_place": "heat",
    "pick_cool_then_place": "cool",
    "look_at_obj": "examine",
    "pick_two_obj": "puttwo",
}

def task_key_from_gamefile(gamefile: str) -> str:
    name = "/".join(gamefile.split("/")[-3:-1])
    for prefix, key in TASK_PREFIXES.items():
        if name.startswith(prefix):
            return key
    raise ValueError(f"Unknown task type for gamefile: {gamefile}")

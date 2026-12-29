from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import torch

from .constraints import (
    HardDFALogitsProcessor,
    action_grammar_valid,
    compile_policy_language,
    state_span_pattern,
    action_span_pattern,
    dfa_accepts,
    lift_character_fsm,
    parse_state,
    policy_satisfied,
    regex_fsm,
    tokenize_fixed_suffix,
)
from .experiment import DEFAULT_HMM_ALPHA, DEFAULT_HMM_CONTEXT_STEPS
from .generation import (
    GeneratedChunk,
    HeadGeneration,
    TurnGeneration,
    exact_action_tail_token_ids,
    hmm_prefix_token_ids,
    parse_turn,
    token_boundary_for_char_offset,
)
from .prompts import (
    ACTION_CLOSE,
    ACTION_OPEN,
    STATE_CLOSE,
    STATE_OPEN,
    THINK_CLOSE,
)
from .skills import SkillSet

torch.backends.cuda.enable_cudnn_sdp(False)

ACTION_DFA_CACHE_SIZE = 4


class ExactPrompt(str):
    """Completion text with the exact, already selected continuation tokens."""
    def __new__(cls, text, token_ids):
        value = super().__new__(cls, text)
        value.token_ids = list(token_ids)
        return value


def load_generation_defaults(model_name_or_path):
    """Use HF's configuration precedence even without generation_config.json.

    Qwen3.5 is implemented inside the pinned vLLM release, whose Transformers
    version need not know that model class. Generic nested config containers let
    HF's own from_model_config algorithm extract the same generation settings.
    Missing files permit this path; authentication/network errors still surface.
    """
    from pathlib import Path
    from transformers import GenerationConfig, PretrainedConfig
    from transformers.utils import cached_file
    path = cached_file(model_name_or_path, "generation_config.json",
                       _raise_exceptions_for_missing_entries=False)
    if path is not None:
        return GenerationConfig.from_dict(json.loads(Path(path).read_text()))
    config_path = cached_file(model_name_or_path, "config.json")
    value = json.loads(Path(config_path).read_text())
    nested = {key: value.pop(key) for key in ("text_config", "decoder", "generator")
              if isinstance(value.get(key), dict)}
    config = PretrainedConfig(**value)
    for key, child in nested.items():
        setattr(config, key, PretrainedConfig(**child))
    return GenerationConfig.from_model_config(config)


def sampling_defaults_for_reference(defaults, *, collection_sampling=False):
    # vLLM's auto server applies only HF's non-default generation fields on
    # top of neutral vLLM defaults. HF generate uses the complete HF defaults.
    values = defaults.to_diff_dict() if collection_sampling else defaults.to_dict()
    return {"top_k": values.get("top_k", -1) or -1,
            "top_p": values.get("top_p", 1.0), "min_p": values.get("min_p") or 0.0,
            "repetition_penalty": values.get("repetition_penalty", 1.0),
            "reference": "vllm_collection" if collection_sampling else "hf_evaluation"}


def _synchronize_if_cuda(device) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


class StopOnStrings:
    def __init__(self, stop_strings, tokenizer, prompt_len: int):
        self.stop_strings = tuple(stop_strings)
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        # Stop only when every live beam/sample contains a stop string. This
        # avoids terminating a batch because beam zero happened to finish first.
        return all(
            any(
                stop in self.tokenizer.decode(row[self.prompt_len :])
                for stop in self.stop_strings
            )
            for row in input_ids
        )


@dataclass
class GenConfig:
    max_thought_tokens: int = 1024
    max_state_tokens: int = 512
    max_action_tokens: int = 32
    min_action_tokens: int = 1
    beam_size: int = 1
    do_sample: bool = False
    temperature: float = 1.0
    rollout_temperature: float = 0.7
    seed: int = 42
    max_hmm_prefix_tokens: int | None = None
    collection_max_attempts: int = 5
    hmm_context_steps: int = DEFAULT_HMM_CONTEXT_STEPS
    max_hmm_context_tokens: int = 1024
    enable_thinking: bool = True
    action_hmm_alpha: float = DEFAULT_HMM_ALPHA
    state_hmm_alpha: float = DEFAULT_HMM_ALPHA

    def __post_init__(self):
        for name in ("state_hmm_alpha", "action_hmm_alpha"):
            alpha = getattr(self, name)
            if type(alpha) not in (int, float) or not 0 < alpha <= 1:
                raise ValueError(f"{name} must be in (0, 1]; use hard masking to disable guidance")


class StructuredOutputMismatchError(RuntimeError):
    """A vLLM structured-output request ended outside its requested language."""

    def __init__(self, chunk: GeneratedChunk):
        self.chunk = chunk
        reason = (
            "max_tokens_before_accept"
            if chunk.truncated
            else "structured_output_mismatch"
        )
        self.reason = reason
        super().__init__(
            "vLLM returned text outside the requested structured-output regex: "
            f"{chunk.text!r}"
        )


class StateGenerationExhausted(RuntimeError):
    """All bounded vLLM state attempts failed structural validation."""

    def __init__(
        self,
        *,
        thought: GeneratedChunk,
        thought_seed: int,
        attempt_records: tuple[dict, ...],
    ):
        self.thought = thought
        self.thought_seed = thought_seed
        self.attempt_records = attempt_records
        super().__init__(
            f"state generation exhausted {len(attempt_records)} attempts"
        )


def _crop_chunk_at_stop(tokenizer, token_ids: list[int], stop_strings) -> tuple[str, list[int], bool]:
    text = tokenizer.decode(token_ids, skip_special_tokens=False)
    matches = [
        (text.find(stop) + len(stop), stop)
        for stop in stop_strings
        if stop in text
    ]
    if not matches:
        return text, token_ids, False

    end_char, _ = min(matches, key=lambda item: item[0])
    try:
        end_token = token_boundary_for_char_offset(tokenizer, token_ids, end_char)
    except ValueError:
        # Preserve sampled tokens when a token straddles the stop string, e.g.
        # `</state><`. Head assembly reuses any emitted action-opener prefix.
        # Other trailing text remains available for structural validation.
        return text, token_ids, True
    cropped_ids = token_ids[:end_token]
    return (
        tokenizer.decode(cropped_ids, skip_special_tokens=False),
        cropped_ids,
        True,
    )


class BaseBackend:
    """Shared unconstrained sampling and turn parsing.

    HF and vLLM expose the same generated-token record and policy orchestration.
    """

    def _generate_until(
        self,
        prompt_text: str,
        stop_strings,
        max_new_tokens: int,
        temperature: float | None = None,
    ) -> GeneratedChunk:
        raise NotImplementedError

    def _prompt_ids(self, prompt):
        return list(prompt.token_ids) if isinstance(prompt, ExactPrompt) else self.tokenizer.encode(prompt, add_special_tokens=False)

    def _prompt_tensor(self, prompt):
        return torch.tensor([self._prompt_ids(prompt)], dtype=torch.long, device=self.device)

    def _generate_thought(self, prompt_text: str, temperature=None) -> GeneratedChunk:
        if not self.cfg.enable_thinking:
            return GeneratedChunk("", (), True, False, 0.0)
        return self._generate_until(
            prompt_text, [THINK_CLOSE], self.cfg.max_thought_tokens, temperature
        )

    def _assemble_head(
        self,
        thought: GeneratedChunk,
        state: GeneratedChunk | None,
        *,
        use_state: bool,
    ) -> HeadGeneration:
        """Add fixed phase delimiters while preserving exact continuation IDs."""

        text = thought.text
        token_ids = list(thought.token_ids)

        def append_fixed(value: str) -> None:
            nonlocal text
            token_ids.extend(tokenize_fixed_suffix(self.tokenizer, token_ids, value))
            text += value

        used_thought_repair = not thought.stop_found
        if used_thought_repair:
            append_fixed(THINK_CLOSE)

        used_state_repair = False
        synthetic_state_close_token_ids = ()
        hmm_target_start = len(token_ids)
        hmm_observed_head_end = len(token_ids)
        if use_state:
            if state is None:
                raise ValueError("state generation is required in state mode")
            append_fixed(STATE_OPEN)
            before_state = self.tokenizer.decode(
                token_ids, skip_special_tokens=False
            )
            combined_ids = token_ids + list(state.token_ids)
            combined_text = self.tokenizer.decode(
                combined_ids, skip_special_tokens=False
            )
            if combined_text != before_state + state.text:
                raise ValueError(
                    "state token IDs are not compositional with the head"
                )
            token_ids = combined_ids
            text += state.text
            hmm_observed_head_end = len(token_ids)
            used_state_repair = not state.stop_found
            if used_state_repair:
                repair_start = len(token_ids)
                append_fixed(STATE_CLOSE)
                synthetic_state_close_token_ids = tuple(token_ids[repair_start:])

        action_open = ACTION_OPEN
        if use_state and not used_state_repair:
            # A merged token such as `><` may already begin the next tag.
            # Complete that opener without duplicating it or retokenizing the
            # observed state tokens used for continuation and HMM training.
            _, _, generated_open = state.text.partition(STATE_CLOSE)
            if ACTION_OPEN.startswith(generated_open):
                action_open = ACTION_OPEN[len(generated_open):]
        append_fixed(action_open)
        if not used_state_repair:
            hmm_observed_head_end = len(token_ids)
        expected = self.tokenizer.decode(token_ids, skip_special_tokens=False)
        if expected != text:
            raise ValueError("assembled head text does not match its exact token IDs")

        state_stop_found = state.stop_found if state is not None else True
        state_truncated = state.truncated if state is not None else False
        return HeadGeneration(
            chunk=GeneratedChunk(
                text=text,
                token_ids=tuple(token_ids),
                stop_found=thought.stop_found and state_stop_found,
                truncated=thought.truncated or state_truncated,
                latency_seconds=(
                    thought.latency_seconds
                    + (state.latency_seconds if state is not None else 0.0)
                ),
            ),
            thought_chunk=thought,
            state_chunk=state,
            used_thought_repair=used_thought_repair,
            used_state_repair=used_state_repair,
            synthetic_state_close_token_ids=synthetic_state_close_token_ids,
            hmm_target_start=hmm_target_start,
            hmm_observed_head_end=hmm_observed_head_end,
        )

    def _extend_prompt(self, prompt, text, token_ids=None):
        ids = list(prompt.token_ids) if isinstance(prompt, ExactPrompt) else self.tokenizer.encode(prompt, add_special_tokens=False)
        suffix = (list(token_ids) if token_ids is not None else
                  tokenize_fixed_suffix(self.tokenizer, ids, text))
        result = ExactPrompt(str(prompt) + text, ids + suffix)
        if self.tokenizer.decode(result.token_ids, skip_special_tokens=False) != result:
            raise ValueError("phase continuation tokens do not match the completion prompt")
        return result

    def _state_prompt(self, prompt, thought):
        result = self._extend_prompt(prompt, thought.text, thought.token_ids)
        if not thought.stop_found:
            result = self._extend_prompt(result, THINK_CLOSE)
        return self._extend_prompt(result, STATE_OPEN)

    def _generate_head(
        self, prompt_text: str, *, use_state: bool, greedy: bool
    ) -> HeadGeneration:
        temperature = None if greedy else self.cfg.rollout_temperature
        thought = self._generate_thought(prompt_text, temperature)
        state = None
        if use_state:
            state = self._generate_until(
                self._state_prompt(prompt_text, thought),
                [STATE_CLOSE],
                self.cfg.max_state_tokens,
                temperature,
            )
        return self._assemble_head(thought, state, use_state=use_state)

    def generate_turn_unconstrained(
        self, prompt_text: str, *, use_state: bool, greedy: bool = False, evaluation: bool = False
    ) -> TurnGeneration:
        """Sample raw model data for evaluation controls or HMM distillation."""

        head = self._generate_head(
            prompt_text, use_state=use_state, greedy=greedy
        )
        action_prompt = self._extend_prompt(prompt_text, head.chunk.text, head.chunk.token_ids)

        temperature = None if greedy else self.cfg.rollout_temperature
        tail = (self._generate_evaluation_action(action_prompt) if evaluation else
                self._generate_until(action_prompt, [ACTION_CLOSE], self.cfg.max_action_tokens, temperature))
        return self._assemble_unconstrained_turn(
            head,
            tail,
            use_state=use_state,
        )

    def generate_turns_unconstrained(
        self,
        prompt_text: str,
        *,
        count: int,
        use_state: bool,
        greedy: bool = False,
        seed_context: tuple[int, ...] = (),
    ) -> list[TurnGeneration]:
        """Generate multiple candidates, sequentially unless overridden."""

        if count < 1:
            raise ValueError("count must be at least one")
        return [
            self.generate_turn_unconstrained(
                prompt_text, use_state=use_state, greedy=greedy
            )
            for _ in range(count)
        ]

    def _assemble_unconstrained_turn(
        self,
        head: HeadGeneration,
        tail: GeneratedChunk,
        *,
        use_state: bool,
        head_seed: int | None = None,
        state_seed: int | None = None,
        tail_seed: int | None = None,
    ) -> TurnGeneration:
        """Parse and retain the exact token spans from a head/tail pair."""

        enable_thinking = getattr(getattr(self, "cfg", None), "enable_thinking", True)
        parsed = parse_turn(
            head.chunk.text, tail.text, use_state=use_state,
            enable_thinking=enable_thinking,
        )

        try:
            prefix_ids = tuple(
                hmm_prefix_token_ids(
                    self.tokenizer,
                    list(head.chunk.token_ids),
                    head.chunk.text,
                    enable_thinking=enable_thinking,
                )
            )
        except ValueError:
            prefix_ids = ()

        tail_span_exact = False
        action_ids = ()
        try:
            exact_action_ids, _ = exact_action_tail_token_ids(
                self.tokenizer, list(tail.token_ids), tail.text
            )
            action_ids = tuple(exact_action_ids)
            tail_span_exact = True
        except ValueError:
            pass
        return TurnGeneration(
            parsed=parsed,
            head_token_ids=head.chunk.token_ids,
            action_token_ids=action_ids,
            tail_token_ids=tail.token_ids,
            hmm_prefix_token_ids=prefix_ids,
            head_latency_seconds=head.chunk.latency_seconds,
            action_latency_seconds=tail.latency_seconds,
            used_head_repair=head.used_repair,
            hmm_applied=False,
            head_stop_found=head.chunk.stop_found,
            head_truncated=head.chunk.truncated,
            tail_stop_found=tail.stop_found,
            tail_truncated=tail.truncated,
            tail_span_exact=tail_span_exact,
            head_seed=head_seed,
            state_seed=state_seed,
            tail_seed=tail_seed,
            thought_token_ids=head.thought_chunk.token_ids,
            state_token_ids=(
                head.state_chunk.token_ids
                if head.state_chunk is not None
                else ()
            ),
            thought_latency_seconds=head.thought_chunk.latency_seconds,
            state_latency_seconds=(
                head.state_chunk.latency_seconds
                if head.state_chunk is not None
                else 0.0
            ),
            thought_stop_found=head.thought_chunk.stop_found,
            thought_truncated=head.thought_chunk.truncated,
            state_stop_found=(
                head.state_chunk.stop_found
                if head.state_chunk is not None
                else True
            ),
            state_truncated=(
                head.state_chunk.truncated
                if head.state_chunk is not None
                else False
            ),
            used_thought_repair=head.used_thought_repair,
            used_state_repair=head.used_state_repair,
            synthetic_state_close_token_ids=head.synthetic_state_close_token_ids,
            hmm_target_token_ids=tuple(
                head.chunk.token_ids[head.hmm_target_start:head.hmm_observed_head_end]
                + (tail.token_ids if not head.used_state_repair else ())
            ),
            hmm_target_start_in_head=head.hmm_target_start,
            sampled_head_tokens=len(head.thought_chunk.token_ids) + (len(head.state_chunk.token_ids) if head.state_chunk else 0),
            phase_telemetry={"thought": head.thought_chunk.telemetry or None,
                             "state": (head.state_chunk.telemetry or None) if head.state_chunk else None,
                             "action": tail.telemetry or None},
        )

    def generate_turns_training(self, prompt_text, skillset, task_key, *, count,
                                seed_context=()):
        """One unmasked draw per attempt; structural retries belong to collection."""
        if count < 1:
            raise ValueError("count must be at least one")
        turns = []
        for index in range(count):
            seeds = {}
            def sample(text, stops, budget, temperature, phase):
                kwargs = {}
                if hasattr(self, "_stable_seed"):
                    seed = self._stable_seed(self.cfg.seed, seed_context, index, phase)
                    seeds[phase] = seed
                    kwargs["seed"] = seed
                return self._generate_until(text, stops, budget, temperature, **kwargs)
            thought = (sample(prompt_text, [THINK_CLOSE], self.cfg.max_thought_tokens,
                              None, "thought") if self.cfg.enable_thinking
                       else self._generate_thought(prompt_text))
            state = sample(self._state_prompt(prompt_text, thought), [STATE_CLOSE],
                           self.cfg.max_state_tokens, self.cfg.rollout_temperature, "state")
            head = self._assemble_head(thought, state, use_state=True)
            # A synthetic closer allows an action draw after a censored state.
            # _assemble_unconstrained_turn keeps the HMM target before that repair.
            tail = sample(self._extend_prompt(prompt_text, head.chunk.text, head.chunk.token_ids), [ACTION_CLOSE],
                          self.cfg.max_action_tokens, self.cfg.rollout_temperature, "action")
            turn = self._assemble_unconstrained_turn(
                head, tail, use_state=True, head_seed=seeds.get("thought"),
                state_seed=seeds.get("state"), tail_seed=seeds.get("action"))
            state_schema_error = None
            try:
                fields = parse_state(turn.parsed.state, skillset.state_schemas[task_key], skillset)
            except ValueError as exc:
                fields = {}
                state_schema_error = str(exc)
            turns.append(replace(turn, state_schema_valid=bool(fields), state_fields=fields,
                                 state_schema_error=state_schema_error,
                                 action_grammar_valid=action_grammar_valid(turn.parsed.action, skillset)))
        return turns


class HFBackend(BaseBackend):
    def __init__(
        self,
        model_name_or_path: str,
        hmm_path: str | None = None,
        device: str = "cuda",
        dtype=None,
        gen_config: GenConfig | None = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = dtype or torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, dtype=dtype
        ).to(device)
        self.model.eval()
        self.device = device
        self.cfg = gen_config or GenConfig()

        self.hmm_model = None
        if hmm_path is not None:
            import ctrlg

            self.hmm_model = ctrlg.HMM.from_pretrained(hmm_path).to(device)
            self.vocab_size = self.hmm_model.vocab_size
        else:
            self.vocab_size = len(self.tokenizer)

    def _generate_until(
        self,
        prompt_text: str,
        stop_strings,
        max_new_tokens: int,
        temperature: float | None = None,
    ) -> GeneratedChunk:
        from transformers import StoppingCriteriaList

        prompt_ids = self._prompt_tensor(prompt_text)
        stopper = StopOnStrings(
            stop_strings, self.tokenizer, prompt_ids.shape[1]
        )
        do_sample = temperature is not None and temperature > 0
        _synchronize_if_cuda(self.device)
        started = time.perf_counter()
        with torch.no_grad():
            output = self.model.generate(
                input_ids=prompt_ids,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                num_beams=1,
                num_return_sequences=1,
                stopping_criteria=StoppingCriteriaList([stopper]),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        _synchronize_if_cuda(self.device)
        latency = time.perf_counter() - started
        token_ids = output[0][prompt_ids.shape[1] :].tolist()
        text, token_ids, stop_found = _crop_chunk_at_stop(
            self.tokenizer, token_ids, stop_strings
        )
        return GeneratedChunk(
            text=text,
            token_ids=tuple(token_ids),
            stop_found=stop_found,
            truncated=not stop_found,
            latency_seconds=latency,
        )

    def _generate_evaluation_action(self, prompt_text):
        from transformers import StoppingCriteriaList
        _synchronize_if_cuda(self.device)
        started = time.perf_counter()
        ids = self._prompt_tensor(prompt_text)
        stopper = StopOnStrings([ACTION_CLOSE], self.tokenizer, ids.shape[1])
        with torch.no_grad():
            outputs = self.model.generate(input_ids=ids, min_new_tokens=self.cfg.min_action_tokens, max_new_tokens=self.cfg.max_action_tokens,
                do_sample=self.cfg.do_sample, temperature=self.cfg.temperature if self.cfg.do_sample else None,
                num_beams=1 if self.cfg.do_sample else self.cfg.beam_size, num_return_sequences=1,
                stopping_criteria=StoppingCriteriaList([stopper]), pad_token_id=self.tokenizer.eos_token_id)
        text, generated, found = _crop_chunk_at_stop(self.tokenizer, outputs[0][ids.shape[1]:].tolist(), [ACTION_CLOSE])
        _synchronize_if_cuda(self.device)
        return GeneratedChunk(text, tuple(generated), found, not found, time.perf_counter()-started)

    def _generate_state_hmm_span(self, prompt_text, graph, context, skillset, *, greedy):
        import ctrlg
        from ctrlg.utils import dfa_completion_log_probs, matmul_a_logb
        from transformers import LogitsProcessorList, StoppingCriteriaList
        _synchronize_if_cuda(self.device)
        started = time.perf_counter()
        if not hasattr(self, "_state_terminal_cache"):
            self._state_terminal_cache = {}
        key = (skillset.content_sha256, self.cfg.min_action_tokens, self.cfg.max_action_tokens)
        terminal = self._state_terminal_cache.get(key)
        if terminal is None:
            action_graph = lift_character_fsm(regex_fsm(action_span_pattern(skillset)), self.tokenizer, self.vocab_size)
            action_dfa = ctrlg.DFAModel(action_graph, self.vocab_size, dense_token_mask=False).to(self.device)
            terminal = dfa_completion_log_probs(self.hmm_model, action_dfa,
                self.cfg.min_action_tokens, self.cfg.max_action_tokens, [self.hmm_model.eos_token_id])
            for token in reversed(self.tokenizer.encode(ACTION_OPEN, add_special_tokens=False)):
                terminal = self.hmm_model.beta[:, token] + matmul_a_logb(
                    self.hmm_model.alpha_exp, terminal[:, None]).squeeze(-1)
            self._state_terminal_cache[key] = terminal
        ids = self._prompt_ids(prompt_text)
        dfa = ctrlg.DFAModel(graph, self.vocab_size, dense_token_mask=False).to(self.device)
        prefix = list(context.token_ids) + self.tokenizer.encode(STATE_OPEN, add_special_tokens=False)
        processor = ctrlg.ConstraintLogitsProcessor(self.hmm_model, dfa, 1,
            self.cfg.max_state_tokens, ids, prefix_ids=prefix, suffix_ids=[],
            terminal_log_probs=terminal, temperature=1.0, alpha=self.cfg.state_hmm_alpha)
        hard = HardDFALogitsProcessor(graph, prompt_length=len(ids),
            max_new_tokens=self.cfg.max_state_tokens, eos_token_id=self.tokenizer.eos_token_id)
        stopper = StopOnStrings([STATE_CLOSE], self.tokenizer, len(ids))
        with torch.no_grad():
            outputs = self.model.generate(input_ids=torch.tensor([ids], device=self.device),
                max_new_tokens=self.cfg.max_state_tokens, do_sample=not greedy,
                temperature=self.cfg.rollout_temperature if not greedy else None,
                num_beams=1, num_return_sequences=1,
                logits_processor=LogitsProcessorList([processor, hard]),
                stopping_criteria=StoppingCriteriaList([stopper]), pad_token_id=self.tokenizer.eos_token_id)
        text, tokens, found = _crop_chunk_at_stop(self.tokenizer, outputs[0][len(ids):].tolist(), [STATE_CLOSE])
        if not found or not dfa_accepts(graph, tokens):
            raise RuntimeError("Ctrl-G did not complete a state within the state budget")
        _synchronize_if_cuda(self.device)
        return GeneratedChunk(text, tuple(tokens), found, not found, time.perf_counter()-started)

    def _generate_dfa_span(
        self,
        prompt_text: str,
        dfa_graph: dict,
        *,
        stop_string: str,
        max_new_tokens: int,
        sample: bool = False,
        temperature: float | None = None,
        beam_size: int | None = None,
        min_new_tokens: int = 0,
    ) -> GeneratedChunk:
        from transformers import LogitsProcessorList, StoppingCriteriaList

        _synchronize_if_cuda(self.device)
        started = time.perf_counter()
        prompt_ids = self._prompt_tensor(prompt_text)
        processor = HardDFALogitsProcessor(
            dfa_graph,
            prompt_length=prompt_ids.shape[1],
            max_new_tokens=max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        stopper = StopOnStrings([stop_string], self.tokenizer, prompt_ids.shape[1])
        with torch.no_grad():
            output = self.model.generate(
                input_ids=prompt_ids,
                do_sample=sample,
                temperature=(self.cfg.temperature if temperature is None else temperature) if sample else None,
                num_beams=1 if sample else (self.cfg.beam_size if beam_size is None else beam_size),
                num_return_sequences=1,
                min_new_tokens=min_new_tokens,
                max_new_tokens=max_new_tokens,
                logits_processor=LogitsProcessorList([processor]),
                stopping_criteria=StoppingCriteriaList([stopper]),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        token_ids = output[0][prompt_ids.shape[1] :].tolist()
        text, token_ids, stop_found = _crop_chunk_at_stop(
            self.tokenizer, token_ids, [stop_string]
        )
        if not stop_found or not dfa_accepts(dfa_graph, token_ids):
            raise RuntimeError("Hard masking did not complete an accepted span within the token budget")
        _synchronize_if_cuda(self.device)
        latency = time.perf_counter() - started
        return GeneratedChunk(
            text=text,
            token_ids=tuple(token_ids),
            stop_found=stop_found,
            truncated=not stop_found,
            latency_seconds=latency,
        )

    def _generate_hmm_span(
        self,
        prompt_text: str,
        dfa_graph: dict,
        prefix_ids: list[int],
    ) -> GeneratedChunk:
        from transformers import LogitsProcessorList

        if self.hmm_model is None:
            raise ValueError("state_ctrlg requires an action HMM checkpoint")

        _synchronize_if_cuda(self.device)
        started = time.perf_counter()
        import ctrlg

        prompt_ids = self._prompt_ids(prompt_text)
        dfa_model = ctrlg.DFAModel(
            dfa_graph, self.vocab_size, dense_token_mask=False
        ).to(self.device)
        suffix_ids = [self.hmm_model.eos_token_id]

        processor = ctrlg.ConstraintLogitsProcessor(
            self.hmm_model,
            dfa_model,
            self.cfg.min_action_tokens,
            self.cfg.max_action_tokens,
            prompt_ids,
            prefix_ids=prefix_ids,
            suffix_ids=suffix_ids,
            alpha=self.cfg.action_hmm_alpha,
            # Keep condition-specific reweighting at unit temperature. During
            # sampling, generate() applies cfg.temperature once afterwards,
            # matching the finite-action no-HMM path. Beam search is unscaled.
            temperature=1.0,
        )
        processor.hmm_batch_size = self.cfg.beam_size
        input_ids = torch.tensor([prompt_ids], device=self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                do_sample=self.cfg.do_sample,
                temperature=self.cfg.temperature if self.cfg.do_sample else None,
                num_beams=1 if self.cfg.do_sample else self.cfg.beam_size,
                num_return_sequences=(
                    1
                ),
                min_new_tokens=self.cfg.min_action_tokens,
                max_new_tokens=self.cfg.max_action_tokens + 1,
                logits_processor=LogitsProcessorList([processor]),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        candidates = ctrlg.extract_generated_ids(
            outputs.tolist(),
            prompt_ids,
            suffix_ids,
            self.hmm_model.eos_token_id,
        )
        # The Ctrl-G processor keeps large DFA/HMM lookahead caches that are no
        # longer needed once the selected beam has been extracted.
        del processor, dfa_model, outputs
        # Beam search can also return incomplete or impossible beams. They must
        # never be selected, regardless of their decoding score.
        candidates = [
            candidate for candidate in candidates
            if dfa_accepts(dfa_graph, candidate)
        ]
        if not candidates:
            raise RuntimeError(
                "Ctrl-G produced no completed action accepted by the policy action DFA"
            )
        selected_ids = tuple(candidates[0])
        if not dfa_accepts(dfa_graph, selected_ids):
            decoded = self.tokenizer.decode(
                selected_ids, skip_special_tokens=False
            )
            raise RuntimeError(
                "Ctrl-G returned a token path outside the policy action DFA: "
                f"{decoded!r}"
            )
        _synchronize_if_cuda(self.device)
        latency = time.perf_counter() - started
        text = self.tokenizer.decode(selected_ids, skip_special_tokens=False)
        return GeneratedChunk(
            text=text,
            token_ids=selected_ids,
            stop_found=text.endswith(ACTION_CLOSE),
            truncated=not text.endswith(ACTION_CLOSE),
            latency_seconds=latency,
            generated_eos_tokens=1,
        )

    def _strict_head(
        self, prompt_text: str, skillset: SkillSet, task_key: str, *, greedy: bool, hmm_context=None
    ) -> HeadGeneration:
        temperature = None if greedy else self.cfg.rollout_temperature
        thought = self._generate_thought(prompt_text, temperature)
        state_prompt = self._state_prompt(prompt_text, thought)
        compile_started = time.perf_counter()
        cache_key = (
            getattr(self.tokenizer, "name_or_path", type(self.tokenizer).__name__),
            skillset.content_sha256, task_key, self.vocab_size,
        )
        if not hasattr(self, "_state_dfa_cache"):
            self._state_dfa_cache = {}
        graph = self._state_dfa_cache.get(cache_key)
        if graph is None:
            pattern = state_span_pattern(skillset.state_schemas[task_key], skillset)
            graph = lift_character_fsm(regex_fsm(pattern), self.tokenizer, self.vocab_size)
            self._state_dfa_cache[cache_key] = graph
        compile_latency = time.perf_counter() - compile_started
        if hmm_context is not None:
            state = self._generate_state_hmm_span(state_prompt, graph, hmm_context, skillset, greedy=greedy)
        else:
            state = self._generate_dfa_span(state_prompt, graph, stop_string=STATE_CLOSE,
                max_new_tokens=self.cfg.max_state_tokens, sample=not greedy,
                temperature=self.cfg.rollout_temperature, beam_size=1)
        state = replace(state, latency_seconds=state.latency_seconds + compile_latency)
        return self._assemble_head(thought, state, use_state=True)

    def generate_turn(
        self,
        prompt_text: str,
        skillset: SkillSet,
        task_key: str,
        *,
        constrained: bool,
        use_hmm: bool = True,
        greedy_head: bool = True,
        hmm_context=None,
    ) -> TurnGeneration:
        """Generate one fair control or schema/policy-constrained turn."""

        if not constrained:
            return self.generate_turn_unconstrained(
                prompt_text, use_state=True, greedy=greedy_head, evaluation=True
            )
        if use_hmm and hmm_context is None:
            raise ValueError("state_ctrlg requires explicit observable HMM context")
        if use_hmm and self.hmm_model is None:
            raise ValueError("state_ctrlg requires a joint state/action HMM checkpoint")
        # Explicitly disable guidance even if this backend has a checkpoint or
        # the caller supplied an observable context for logging.
        if not use_hmm:
            hmm_context = None
        head = self._strict_head(prompt_text, skillset, task_key, greedy=greedy_head,
                                 **({"hmm_context": hmm_context} if hmm_context is not None else {}))
        action_prompt = self._extend_prompt(prompt_text, head.chunk.text, head.chunk.token_ids)
        action_started = time.perf_counter()

        state_fields = parse_state(
            parse_turn(head.chunk.text, "x</action>", use_state=True,
                       enable_thinking=self.cfg.enable_thinking).state,
            skillset.state_schemas[task_key],
            skillset,
        )
        policy = compile_policy_language(state_fields, skillset)
        if not hasattr(self, "_action_dfa_cache"):
            self._action_dfa_cache = OrderedDict()
        policy_key = (
            getattr(self.tokenizer, "name_or_path", type(self.tokenizer).__name__),
            skillset.content_sha256, policy.cache_key, self.vocab_size,
        )
        action_graph = self._action_dfa_cache.get(policy_key)
        if action_graph is None:
            action_graph = lift_character_fsm(policy.fsm, self.tokenizer, self.vocab_size)
            self._action_dfa_cache[policy_key] = action_graph
            if len(self._action_dfa_cache) > ACTION_DFA_CACHE_SIZE:
                self._action_dfa_cache.popitem(last=False)
        else:
            self._action_dfa_cache.move_to_end(policy_key)

        try:
            prefix_ids = hmm_prefix_token_ids(
                self.tokenizer, list(head.chunk.token_ids), head.chunk.text,
                enable_thinking=self.cfg.enable_thinking,
            )
        except ValueError:
            prefix_ids = []

        if hmm_context is not None:
            prefix_ids = list(hmm_context.token_ids) + prefix_ids if prefix_ids else []

        # The HMM prefix begins after native thinking. A repaired thought close
        # is therefore outside the HMM sequence, but a repaired state close
        # makes the state/action prefix synthetic and cannot be used.
        hmm_skip_reason = None
        if not use_hmm:
            prefix_ids = []
            hmm_skip_reason = "hmm_disabled"
        elif not prefix_ids:
            hmm_skip_reason = "missing_exact_hmm_prefix"
        elif (
            self.cfg.max_hmm_prefix_tokens is not None
            and len(prefix_ids) > self.cfg.max_hmm_prefix_tokens
        ):
            hmm_skip_reason = "hmm_prefix_too_long"
        effective_hmm = hmm_skip_reason is None
        if effective_hmm:
            action_chunk = self._generate_hmm_span(action_prompt, action_graph, prefix_ids)
        else:
            action_chunk = self._generate_dfa_span(
                action_prompt,
                action_graph,
                stop_string=ACTION_CLOSE,
                max_new_tokens=self.cfg.max_action_tokens,
                sample=self.cfg.do_sample,
                min_new_tokens=self.cfg.min_action_tokens,
            )
        _synchronize_if_cuda(self.device)
        action_latency = time.perf_counter() - action_started
        raw_tail = action_chunk.text
        tail_ids = action_chunk.token_ids
        tail_stop_found = action_chunk.stop_found
        tail_truncated = action_chunk.truncated
        tail_span_exact = action_chunk.text.endswith(ACTION_CLOSE)
        try:
            action_ids, _ = exact_action_tail_token_ids(
                self.tokenizer, list(tail_ids), raw_tail
            )
        except ValueError:
            action_ids = []

        parsed = parse_turn(head.chunk.text, raw_tail, use_state=True,
                            enable_thinking=self.cfg.enable_thinking)
        if not policy.fsm.accepts(raw_tail):
            raise RuntimeError(
                "token DFA output does not decode to the compiled policy language: "
                f"{raw_tail!r}"
            )
        return TurnGeneration(
            parsed=parsed,
            head_token_ids=head.chunk.token_ids,
            sampled_head_tokens=len(head.thought_chunk.token_ids) + len(head.state_chunk.token_ids),
            generated_eos_tokens=action_chunk.generated_eos_tokens,
            action_token_ids=tuple(action_ids),
            tail_token_ids=tuple(tail_ids),
            hmm_prefix_token_ids=tuple(prefix_ids),
            head_latency_seconds=head.chunk.latency_seconds,
            action_latency_seconds=action_latency,
            used_head_repair=head.used_repair,
            state_hmm_applied=hmm_context is not None,
            state_hmm_skip_reason=None if use_hmm else "hmm_disabled",
            hmm_context_token_ids=tuple(hmm_context.token_ids) if hmm_context is not None else (),
            hmm_context_truncated=hmm_context.truncated if hmm_context is not None else False,
            hmm_applied=effective_hmm,
            hmm_skip_reason=hmm_skip_reason,
            head_stop_found=head.chunk.stop_found,
            head_truncated=head.chunk.truncated,
            tail_stop_found=tail_stop_found,
            tail_truncated=tail_truncated,
            tail_span_exact=tail_span_exact,
            thought_token_ids=head.thought_chunk.token_ids,
            state_token_ids=(
                head.state_chunk.token_ids
                if head.state_chunk is not None
                else ()
            ),
            thought_latency_seconds=head.thought_chunk.latency_seconds,
            state_latency_seconds=(
                head.state_chunk.latency_seconds
                if head.state_chunk is not None
                else 0.0
            ),
            thought_stop_found=head.thought_chunk.stop_found,
            thought_truncated=head.thought_chunk.truncated,
            state_stop_found=(
                head.state_chunk.stop_found
                if head.state_chunk is not None
                else True
            ),
            state_truncated=(
                head.state_chunk.truncated
                if head.state_chunk is not None
                else False
            ),
            used_thought_repair=head.used_thought_repair,
            used_state_repair=head.used_state_repair,
            state_schema_valid=True,
            state_fields=state_fields,
            action_grammar_valid=action_grammar_valid(parsed.action, skillset),
            activated_policies=policy.activated,
            shadowed_policies=policy.shadowed,
            rejected_required_policies=policy.rejected_required_policies,
            policy_evaluable=policy.evaluable,
            policy_satisfied=policy_satisfied(parsed.action, policy),
            policy_fallback_reason=policy.fallback_reason,
            phase_telemetry={"thought": head.thought_chunk.telemetry or None,
                             "state": head.state_chunk.telemetry or None,
                             "action": action_chunk.telemetry or None},
        )

    def generate_turns_training(self, prompt_text, skillset, task_key, *, count,
                                seed_context=()):
        return super().generate_turns_training(
            prompt_text, skillset, task_key, count=count, seed_context=seed_context)


class VLLMBackend(HFBackend):
    """Completion requests; shared policy orchestration, worker-side guidance."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        tokenizer_path: str | None = None,
        timeout: float = 600.0,
        max_retries: int = 5,
        gen_config: GenConfig | None = None,
        hmm_path: str | None = None,
        server_manifest: str | None = None,
        collection_sampling: bool = False,
    ):
        from openai import OpenAI
        import transformers
        from packaging.version import Version
        if not Version("4.56") <= Version(transformers.__version__) < Version("5"):
            raise ValueError("vLLM 0.17.1 client requires transformers>=4.56,<5; install ctrlg-alfworld[vllm] in a separate environment from the HF reference")
        from transformers import AutoTokenizer

        defaults = load_generation_defaults(tokenizer_path or model)
        self.sampling_defaults = sampling_defaults_for_reference(defaults, collection_sampling=collection_sampling)
        if collection_sampling and defaults.max_new_tokens is not None:
            raise ValueError("vLLM collection does not support a model generation_config max_new_tokens cap; use explicit phase budgets")
        if defaults.repetition_penalty != 1.0 or defaults.min_p not in (None, 0.0):
            raise ValueError("vLLM reference-equivalent guidance requires repetition_penalty=1 and min_p=0")
        unsupported = ("no_repeat_ngram_size", "bad_words_ids", "force_words_ids", "forced_bos_token_id", "forced_eos_token_id", "suppress_tokens", "begin_suppress_tokens", "sequence_bias", "exponential_decay_length_penalty", "watermarking_config", "stop_strings", "max_time", "token_healing", "constraints", "forced_decoder_ids")
        if any(getattr(defaults, key, None) for key in unsupported):
            raise ValueError("model generation_config contains unsupported generation processors")
        if defaults.typical_p != 1.0 or defaults.epsilon_cutoff != 0.0 or defaults.eta_cutoff != 0.0:
            raise ValueError("model generation_config requests unsupported sampling filters")
        self.eos_token_ids = defaults.eos_token_id if isinstance(defaults.eos_token_id, list) else [defaults.eos_token_id]
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model)
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.model = model
        self.cfg = gen_config or GenConfig()
        if self.cfg.beam_size != 1:
            raise ValueError("vLLM guidance supports beam_size=1; use explicit --backend hf for beam search")
        self.device = "cpu"
        self.vocab_size = len(self.tokenizer)
        self.hmm_model = object() if hmm_path else None  # Weights live only in workers.
        if self.cfg.do_sample and self.cfg.temperature <= 0:
            raise ValueError("sampled vLLM actions require a positive temperature")
        self.runtime_info = self._validate_server(server_manifest, hmm_path)

    def generate_turn(self, prompt_text, skillset, task_key, *, constrained,
                      use_hmm=True, greedy_head=True, hmm_context=None):
        if not greedy_head and self.cfg.rollout_temperature <= 0:
            raise ValueError("sampled vLLM evaluation heads require a positive rollout_temperature")
        return super().generate_turn(prompt_text, skillset, task_key,
            constrained=constrained, use_hmm=use_hmm, greedy_head=greedy_head,
            hmm_context=hmm_context)

    def _validate_server(self, manifest_path, hmm_path):
        from pathlib import Path
        from .vllm_guidance import VLLM_VERSION
        from .prompts import PROMPT_FORMAT
        from .provenance import artifact_sha256
        if not manifest_path:
            raise ValueError("vLLM requires --server_manifest from scripts/serve_vllm.py")
        manifest = json.loads(Path(manifest_path).read_text())
        version = self.client.get("../version", cast_to=dict[str, str])["version"]
        if version != VLLM_VERSION or manifest.get("vllm_version") != version:
            raise ValueError(f"Ctrl-G requires verified vLLM {VLLM_VERSION}, server reports {version}")
        if manifest.get("prompt_format") != PROMPT_FORMAT or not manifest.get("enable_prefix_caching"):
            raise ValueError("server manifest requires current prompt format and automatic prefix caching")
        if manifest.get("mamba_cache_mode") != "align":
            raise ValueError("Qwen3.5 requires the verified mamba_cache_mode=align configuration")
        if manifest.get("model") != self.model or manifest.get("tensor_parallel_size") != 1:
            raise ValueError("server manifest model/parallelism differs from the supported single-GPU configuration")
        if hmm_path:
            if manifest.get("hmm_sha256") != artifact_sha256(hmm_path):
                raise ValueError("server HMM checkpoint differs from evaluation provenance")
            self.vocab_size = manifest["hmm_vocab_size"]
            if manifest["hmm_eos_token_id"] != self.tokenizer.eos_token_id:
                raise ValueError("server HMM EOS differs from tokenizer")
        if manifest.get("processor") != "ctrlg_alfworld.vllm_guidance:CtrlGLogitsProcessor":
            raise ValueError("server manifest does not load the required Ctrl-G worker processor")
        # A disabled/ignored custom extension must fail before an experiment.
        from openai import BadRequestError
        from .vllm_guidance import WIRE_KEY
        try:
            self.client.completions.create(model=self.model, prompt=[self.tokenizer.eos_token_id],
                max_tokens=1, extra_body={"vllm_xargs": {WIRE_KEY: '{"version":-1}'}})
        except BadRequestError as exc:
            if "unsupported Ctrl-G guidance request" not in str(exc):
                raise ValueError("server worker capability check failed") from exc
        else:
            raise ValueError("server ignored Ctrl-G guidance; launch scripts/serve_vllm.py")
        probe = "Check reusable hybrid cache checkpoints. " * 512
        self._generate_until(probe, [], 1)
        verified = self._generate_until(probe, [], 1)
        self.cache_verification = verified.telemetry
        cached = verified.telemetry["cached_input_tokens"]
        if cached is None or cached <= 0:
            raise ValueError("No reusable prefix-cache checkpoint verified; inspect hybrid cache configuration and token telemetry")
        try:
            metrics = self.client.get("../metrics", cast_to=str)
            manifest["effective_cache_configuration"] = next(
                (line for line in metrics.splitlines() if line.startswith("vllm:cache_config_info{")), None)
        except Exception:
            manifest["effective_cache_configuration"] = None
        return manifest

    def _generate_evaluation_action(self, prompt_text):
        return self._generate_until(prompt_text, [ACTION_CLOSE], self.cfg.max_action_tokens,
            self.cfg.temperature if self.cfg.do_sample else None,
            min_tokens=self.cfg.min_action_tokens)

    def _guidance(self, graph, phase, minimum, maximum, **extra):
        from .vllm_guidance import graph_to_wire
        version = 2
        if extra.get("hmm_prefix") is not None:
            extra["hmm_sha256"] = getattr(self, "runtime_info", {}).get("hmm_sha256")
            alpha = self.cfg.state_hmm_alpha if phase == "state" else self.cfg.action_hmm_alpha
            if alpha != 1.0:
                # Older workers reject unsupported phases instead of silently using 1.0.
                version = 3
                extra[f"{phase}_hmm_alpha"] = alpha
        return dict(version=version, graph=graph_to_wire(graph), phase=phase,
                    minimum=minimum, maximum=maximum,
                    eos_token_id=self.tokenizer.eos_token_id, **extra)

    def _generate_dfa_span(self, prompt_text, dfa_graph, *, stop_string,
                           max_new_tokens, sample=False, temperature=None,
                           beam_size=None, min_new_tokens=0):
        if beam_size not in (None, 1):
            raise ValueError("vLLM guidance requires beam_size=1")
        spec = self._guidance(dfa_graph, "state" if stop_string == STATE_CLOSE else "action",
                              min_new_tokens, max_new_tokens)
        result = self._generate_until(prompt_text, [stop_string], max_new_tokens,
            (self.cfg.temperature if temperature is None else temperature) if sample else None,
            guidance=spec, min_tokens=min_new_tokens)
        if not result.stop_found or not dfa_accepts(dfa_graph, result.token_ids):
            raise RuntimeError("vLLM hard mask did not produce an accepted span within budget")
        return result

    def _generate_state_hmm_span(self, prompt_text, graph, context, skillset, *, greedy):
        from .vllm_guidance import graph_to_wire
        if not hasattr(self, "_generic_action_graph"):
            self._generic_action_graph = {}
        key = skillset.content_sha256
        if key not in self._generic_action_graph:
            self._generic_action_graph[key] = lift_character_fsm(
                regex_fsm(action_span_pattern(skillset)), self.tokenizer, self.vocab_size)
        prefix = list(context.token_ids) + self.tokenizer.encode(STATE_OPEN, add_special_tokens=False)
        spec = self._guidance(graph, "state", 1, self.cfg.max_state_tokens,
            hmm_prefix=prefix, generic_action_graph=graph_to_wire(self._generic_action_graph[key]),
            action_minimum=self.cfg.min_action_tokens, action_maximum=self.cfg.max_action_tokens,
            action_open_ids=self.tokenizer.encode(ACTION_OPEN, add_special_tokens=False))
        result = self._generate_until(prompt_text, [STATE_CLOSE], self.cfg.max_state_tokens,
            None if greedy else self.cfg.rollout_temperature, guidance=spec)
        if not result.stop_found or not dfa_accepts(graph, result.token_ids):
            raise RuntimeError("vLLM Ctrl-G did not complete an accepted state within budget")
        return result

    def _generate_hmm_span(self, prompt_text, dfa_graph, prefix_ids):
        spec = self._guidance(dfa_graph, "action", self.cfg.min_action_tokens,
            self.cfg.max_action_tokens, hmm_prefix=prefix_ids, terminal_eos=True)
        # Unlike mask/prompt, Ctrl-G samples its terminal EOS after the closer.
        result = self._generate_until(prompt_text, [], self.cfg.max_action_tokens + 1,
            self.cfg.temperature if self.cfg.do_sample else None, guidance=spec,
            min_tokens=self.cfg.min_action_tokens)
        ids = list(result.token_ids)
        if not ids or ids[-1] != self.tokenizer.eos_token_id:
            raise RuntimeError("vLLM Ctrl-G action did not sample terminal EOS")
        ids.pop()
        if not dfa_accepts(dfa_graph, ids):
            raise RuntimeError("vLLM Ctrl-G action is outside the policy DFA")
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        return replace(result, text=text, token_ids=tuple(ids), stop_found=True,
                       truncated=False, generated_eos_tokens=1)

    @staticmethod
    def _stable_seed(
        base_seed: int,
        seed_context: tuple[int, ...],
        candidate_index: int,
        phase: str,
    ) -> int:
        """Derive a request seed without depending on request scheduling."""

        coordinates = ":".join(str(value) for value in seed_context)
        payload = (
            f"ctrlg-alfworld-v1:{base_seed}:{coordinates}:"
            f"{candidate_index}:{phase}"
        ).encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & (
            (1 << 63) - 1
        )

    def _generate_until(
        self,
        prompt_text: str,
        stop_strings,
        max_new_tokens: int,
        temperature: float | None = None,
        *,
        seed: int | None = None,
        guided_regex: str | None = None,
        guidance: dict | None = None,
        min_tokens: int = 0,
    ) -> GeneratedChunk:
        started = time.perf_counter()
        request_seed = self.cfg.seed if seed is None else seed
        extra_body = {
            "include_stop_str_in_output": True,
            "return_token_ids": True,
            "seed": request_seed,
            "skip_special_tokens": False,
            "add_special_tokens": False,
            "top_k": getattr(self, "sampling_defaults", {}).get("top_k", 50),
            "top_p": getattr(self, "sampling_defaults", {}).get("top_p", 1.0),
            "min_p": getattr(self, "sampling_defaults", {}).get("min_p", 0.0),
            "repetition_penalty": getattr(self, "sampling_defaults", {}).get("repetition_penalty", 1.0),
            "min_tokens": 0,
            "stop_token_ids": getattr(self, "eos_token_ids", [self.tokenizer.eos_token_id]),
        }
        if min_tokens and guidance is None:
            guidance = dict(version=2, phase="action", minimum=min_tokens,
                            maximum=max_new_tokens, eos_minimum_only=True,
                            eos_token_id=self.tokenizer.eos_token_id)
        if guidance is not None:
            guidance["eos_token_ids"] = getattr(self, "eos_token_ids", [self.tokenizer.eos_token_id])
            from .vllm_guidance import WIRE_KEY
            extra_body["vllm_xargs"] = {WIRE_KEY: json.dumps(guidance, separators=(",", ":"))}
        if guided_regex is not None:
            extra_body["structured_outputs"] = {"regex": guided_regex}
        response = self.client.completions.create(
            model=self.model,
            prompt=(prompt_text.token_ids if isinstance(prompt_text, ExactPrompt) else
                    self.tokenizer.encode(prompt_text, add_special_tokens=False)),
            max_tokens=max_new_tokens,
            temperature=(
                temperature if temperature is not None and temperature > 0 else 0.0
            ),
            stop=list(stop_strings),
            extra_body=extra_body,
        )
        latency = time.perf_counter() - started
        choice = response.choices[0]
        server_text = choice.text
        token_ids = getattr(choice, "token_ids", None)
        if token_ids is None and getattr(choice, "model_extra", None):
            token_ids = choice.model_extra.get("token_ids")
        if token_ids is None:
            raise RuntimeError(
                "vLLM did not return generated token IDs; use a vLLM version "
                "supporting return_token_ids or collect with --backend hf"
            )
        decoded_text = self.tokenizer.decode(
            token_ids, skip_special_tokens=False
        )
        # vLLM may truncate its displayed text at the stop string while retaining
        # the complete generated token that contained that string.
        if (
            decoded_text != server_text
            and not decoded_text.startswith(server_text)
        ):
            raise ValueError(
                "Unexpected vLLM tokenizer mismatch: "
                f"server_text={server_text!r}, "
                f"decoded_text={decoded_text!r}, "
                f"token_ids={token_ids!r}"
            )
        text, token_ids, stop_found = _crop_chunk_at_stop(
            self.tokenizer, list(token_ids), stop_strings
        )
        usage = getattr(response, "usage", None)
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", None)
        logical = getattr(usage, "prompt_tokens", None)
        generated = getattr(usage, "completion_tokens", None)
        chunk = GeneratedChunk(
            text=text,
            token_ids=tuple(token_ids),
            stop_found=stop_found,
            truncated=not stop_found,
            latency_seconds=latency,
            telemetry={"logical_input_tokens": logical, "cached_input_tokens": cached,
                       "prefill_input_tokens": logical - cached if logical is not None and cached is not None else None,
                       "generated_tokens": generated, "request_latency_seconds": latency},
        )
        if guided_regex is not None and re.fullmatch(guided_regex, text) is None:
            raise StructuredOutputMismatchError(chunk)
        return chunk

    def _generate_batch_until(
        self,
        prompt_texts: list[str],
        stop_strings,
        max_new_tokens: int,
        temperature: float | None,
        seeds: list[int],
        guided_regex: str | None = None,
    ) -> list[GeneratedChunk]:
        """Submit one concurrent phase and return results in input order.

        The OpenAI completions protocol has one seed per request, not one seed
        per prompt. Separate concurrent requests therefore preserve independent
        candidate seeds while vLLM continuously batches them on one server.
        """

        if not prompt_texts:
            return []
        if len(prompt_texts) != len(seeds):
            raise ValueError("prompt_texts and seeds must have the same length")

        def generate_one(item) -> GeneratedChunk:
            prompt_text, request_seed = item
            return self._generate_until(
                prompt_text,
                stop_strings,
                max_new_tokens,
                temperature,
                seed=request_seed,
                guided_regex=guided_regex,
            )

        with ThreadPoolExecutor(max_workers=len(prompt_texts)) as executor:
            return list(executor.map(generate_one, zip(prompt_texts, seeds)))

    def generate_turns_unconstrained(
        self,
        prompt_text: str,
        *,
        count: int,
        use_state: bool,
        greedy: bool = False,
        seed_context: tuple[int, ...] = (),
    ) -> list[TurnGeneration]:
        """Batch thought, state, and action phases while preserving order."""

        if count < 1:
            raise ValueError("count must be at least one")
        temperature = None if greedy else self.cfg.rollout_temperature
        thought_seeds = [
            self._stable_seed(
                self.cfg.seed, seed_context, candidate_index, "thought"
            )
            for candidate_index in range(count)
        ]
        state_seeds = [
            self._stable_seed(
                self.cfg.seed, seed_context, candidate_index, "state"
            )
            for candidate_index in range(count)
        ]
        action_seeds = [
            self._stable_seed(
                self.cfg.seed, seed_context, candidate_index, "action"
            )
            for candidate_index in range(count)
        ]

        if self.cfg.enable_thinking:
            thoughts = self._generate_batch_until(
                [prompt_text] * count, [THINK_CLOSE], self.cfg.max_thought_tokens,
                temperature, thought_seeds,
            )
        else:
            thoughts = [self._generate_thought(prompt_text) for _ in range(count)]
            thought_seeds = [None] * count
        if use_state:
            state_prompts = [
                self._state_prompt(prompt_text, thought)
                for thought in thoughts
            ]
            states: list[GeneratedChunk | None] = list(
                self._generate_batch_until(
                    state_prompts,
                    [STATE_CLOSE],
                    self.cfg.max_state_tokens,
                    temperature,
                    state_seeds,
                )
            )
        else:
            states = [None] * count
            state_seeds = [None] * count

        heads = [
            self._assemble_head(
                thought, state, use_state=use_state
            )
            for thought, state in zip(thoughts, states)
        ]
        action_prompts = [
            self._extend_prompt(prompt_text, head.chunk.text, head.chunk.token_ids) for head in heads
        ]
        tails = self._generate_batch_until(
            action_prompts,
            [ACTION_CLOSE],
            self.cfg.max_action_tokens,
            temperature,
            action_seeds,
        )
        return [
            self._assemble_unconstrained_turn(
                head,
                tail,
                use_state=use_state,
                head_seed=thought_seed,
                state_seed=state_seed,
                tail_seed=action_seed,
            )
            for head, tail, thought_seed, state_seed, action_seed in zip(
                heads,
                tails,
                thought_seeds,
                state_seeds,
                action_seeds,
            )
        ]

    def generate_turns_training(self, prompt_text, skillset, task_key, *, count,
                                seed_context=()):
        return super().generate_turns_training(
            prompt_text, skillset, task_key, count=count, seed_context=seed_context)

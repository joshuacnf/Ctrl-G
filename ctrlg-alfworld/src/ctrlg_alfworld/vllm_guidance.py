"""vLLM 0.17.1 V1 worker guidance. No transformers generation runs here.

The wire value is JSON (not pickle). DFA dead edges are implicit. Requests own
their forward caches and the live output-list reference supplied by vLLM;
immutable DFA/HMM backward tables are bounded worker-local LRU entries.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import zlib
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch

from .constraints import HardDFALogitsProcessor, _min_tokens_to_accept

try:
    from vllm.v1.sample.logits_processor.interface import LogitsProcessor
except ImportError:  # CPU reference tests do not require a vLLM installation.
    class LogitsProcessor:
        pass

VLLM_VERSION = "0.17.1"
WIRE_KEY = "ctrlg_guidance_v2"


def graph_to_wire(graph):
    cached = graph.get("wire_v2")
    if cached is not None:
        return cached
    value = {key: graph[key] for key in
             ("vocab_size", "initial_state", "dead_state")}
    value["accept_states"] = sorted(graph["accept_states"])
    value["edges"] = [[int(s), int(t), np.flatnonzero(mask).tolist()]
                      for s, t, mask in graph["edges"] if t != graph["dead_state"]]
    wire = base64.b64encode(zlib.compress(json.dumps(value, separators=(",", ":")).encode())).decode()
    graph["wire_v2"] = wire
    return wire


def graph_from_wire(wire):
    value = json.loads(zlib.decompress(base64.b64decode(wire)))
    size, dead = value["vocab_size"], value["dead_state"]
    edges, used = [], {}
    for source, target, tokens in value["edges"]:
        mask = np.zeros(size, dtype=bool)
        mask[tokens] = True
        used.setdefault(source, np.zeros(size, dtype=bool))[:] |= mask
        edges.append((source, target, mask))
    for source in range(dead + 1):
        edges.append((source, dead, ~used.get(source, np.zeros(size, dtype=bool))))
    value["edges"] = edges
    value["accept_states"] = set(value["accept_states"])
    value["min_tokens_to_accept"] = _min_tokens_to_accept(value)
    return value


@dataclass
class RequestState:
    output: list[int]
    hard: object | None
    hmm: object | None
    minimum: int
    terminal_eos: bool
    graph: dict | None
    eos_ids: list[int]


class CtrlGLogitsProcessor(LogitsProcessor):
    """HMM reweighting -> hard reachability -> vLLM temperature/sampling."""

    @classmethod
    def validate_params(cls, sampling_params):
        wire = (sampling_params.extra_args or {}).get(WIRE_KEY)
        if wire is None:
            return
        spec = json.loads(wire)
        if spec.get("version") not in (2, 3) or spec.get("phase") not in ("state", "action"):
            raise ValueError("unsupported Ctrl-G guidance request")
        terminal = spec.get("terminal_eos", False)
        alpha_keys = {"state_hmm_alpha", "action_hmm_alpha"}.intersection(spec)
        if spec["version"] == 3 or alpha_keys:
            key = f"{spec['phase']}_hmm_alpha"
            alpha = spec.get(key)
            if (spec["version"] != 3 or alpha_keys != {key}
                    or spec.get("hmm_prefix") is None or spec.get("eos_minimum_only")
                    or terminal != (spec["phase"] == "action")
                    or type(alpha) not in (int, float) or not 0 < alpha <= 1):
                raise ValueError(f"v3 requires guided {spec['phase']} decoding with {key} in (0, 1]")
        if sampling_params.max_tokens != spec["maximum"] + int(terminal):
            raise ValueError("guidance and sampling token budgets disagree")
        if spec["minimum"] < 0 or spec["minimum"] > spec["maximum"]:
            raise ValueError("invalid guidance budget")
        if terminal and spec.get("hmm_prefix") is None:
            raise ValueError("terminal EOS requires HMM guidance")

    def __init__(self, vllm_config, device, is_pin_memory):
        if vllm_config is not None:
            if getattr(vllm_config, "speculative_config", None) is not None:
                raise ValueError("Ctrl-G worker guidance does not support speculative decoding")
            if getattr(vllm_config.scheduler_config, "async_scheduling", False):
                raise ValueError("Ctrl-G worker guidance requires --no-async-scheduling for exact output-token state")
        self.device = device
        self.requests = {}
        self.graphs, self.templates, self.terminals = OrderedDict(), OrderedDict(), OrderedDict()
        self.cache_size = int(os.environ.get("CTRLG_LOOKAHEAD_CACHE_SIZE", "4"))
        if self.cache_size < 1:
            raise ValueError("CTRLG_LOOKAHEAD_CACHE_SIZE must be positive")
        self.memory_budget = int(os.environ.get("CTRLG_GUIDANCE_MEMORY_BYTES", str(8 * 1024**3)))
        self.hmm = None
        path = os.environ.get("CTRLG_HMM_PATH")
        if path:
            import ctrlg
            from .provenance import artifact_sha256
            self.hmm_sha256 = artifact_sha256(path)
            self.hmm = ctrlg.HMM.from_pretrained(path).to(device).eval()

    def is_argmax_invariant(self):
        return False  # Must run before temperature and even for greedy requests.

    def _cached(self, cache, key, factory):
        if key not in cache:
            cache[key] = factory()
            while len(cache) > self.cache_size:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]

    def _graph(self, wire):
        key = hashlib.sha256(wire.encode()).hexdigest()
        return key, self._cached(self.graphs, key, lambda: graph_from_wire(wire))

    def _retained_bytes(self):
        tensors = list(self.hmm.parameters()) + list(self.terminals.values())
        processors = list(self.templates.values()) + [r.hmm for r in self.requests.values() if r.hmm is not None]
        for processor in processors:
            tensors += list(processor.C_cache.values()) + [processor.B_cache]
            tensors += list(processor.A_cache.values()) + list(processor.dfa_model.buffers())
        storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes() for tensor in tensors}
        return sum(storages.values())

    def _ensure_memory(self, estimate):
        while self.templates and self._retained_bytes() + estimate > self.memory_budget:
            self.templates.popitem(last=False)
        while self.terminals and self._retained_bytes() + estimate > self.memory_budget:
            self.terminals.popitem(last=False)
        if self._retained_bytes() + estimate > self.memory_budget:
            raise ValueError("Ctrl-G HMM/lookahead workspace exceeds reserved guidance memory; reduce concurrency/budgets or increase --guidance-memory-gib and reduce KV utilization")

    def _template(self, key, graph, minimum, maximum, suffix, terminal=None):
        import ctrlg
        def build():
            # Bound backward tables and construction workspace before allocating.
            states = max(max(a,b) for a,b,_ in graph["edges"]) + 1
            estimate = 4 * self.hmm.hidden_states * (states * (maximum + 6) + len(graph["edges"]))
            # matmul_log normalizes/exponentiates beta into a full-sized scratch
            # tensor during token scoring, after lookahead tables are retained.
            estimate += self.hmm.beta.numel() * self.hmm.beta.element_size()
            self._ensure_memory(estimate)
            dfa = ctrlg.DFAModel(graph, graph["vocab_size"], dense_token_mask=False).to(self.device)
            return ctrlg.ConstraintLogitsProcessor(
                self.hmm, dfa, minimum, maximum, [], prefix_ids=[],
                suffix_ids=suffix, terminal_log_probs=terminal, temperature=1.0,
                hmm_batch_size=1)
        return self._cached(self.templates, key, build)

    def _new_request(self, params, output):
        self.validate_params(params)
        wire = (params.extra_args or {}).get(WIRE_KEY)
        if wire is None:
            return None
        spec = json.loads(wire)
        if spec.get("eos_minimum_only"):
            return RequestState(output, None, None, spec["minimum"], False, None,
                                spec.get("eos_token_ids", [spec["eos_token_id"]]))
        graph_key, graph = self._graph(spec["graph"])
        minimum, maximum = spec["minimum"], spec["maximum"]
        terminal_eos = spec.get("terminal_eos", False)
        hard = (None if terminal_eos else HardDFALogitsProcessor(
            graph, 0, maximum, spec["eos_token_id"]))
        hmm = None
        if spec.get("hmm_prefix") is not None:
            if self.hmm is None:
                raise ValueError("worker has no CTRLG_HMM_PATH; cannot apply Ctrl-G")
            if self.hmm.vocab_size != graph["vocab_size"] or self.hmm.eos_token_id != spec["eos_token_id"]:
                raise ValueError("worker HMM/tokenizer vocabulary mismatch")
            expected_hash = spec.get("hmm_sha256")
            if expected_hash is not None and expected_hash != getattr(self, "hmm_sha256", None):
                raise ValueError("worker HMM checkpoint hash does not match request provenance")
            terminal = None
            terminal_key = None
            if spec["phase"] == "state":
                from ctrlg.utils import dfa_completion_log_probs, matmul_a_logb
                generic_key, generic = self._graph(spec["generic_action_graph"])
                terminal_key = (generic_key, spec["action_minimum"], spec["action_maximum"],
                                tuple(spec["action_open_ids"]))
                def build_terminal():
                    import ctrlg
                    states = max(max(a,b) for a,b,_ in generic["edges"]) + 1
                    self._ensure_memory(4 * self.hmm.hidden_states * (states * 4 + len(generic["edges"]) * 2 + 2048))
                    dfa = ctrlg.DFAModel(generic, self.hmm.vocab_size, dense_token_mask=False).to(self.device)
                    value = dfa_completion_log_probs(self.hmm, dfa,
                        spec["action_minimum"], spec["action_maximum"], [self.hmm.eos_token_id])
                    for token in reversed(spec["action_open_ids"]):
                        value = self.hmm.beta[:, token] + matmul_a_logb(
                            self.hmm.alpha_exp, value[:, None]).squeeze(-1)
                    return value
                terminal = self._cached(self.terminals, terminal_key, build_terminal)
            suffix = [self.hmm.eos_token_id] if terminal_eos else []
            key = (graph_key, minimum, maximum, tuple(suffix), terminal_key)
            hmm = self._template(key, graph, minimum, maximum, suffix, terminal).for_request(spec["hmm_prefix"])
            # Only the request copy owns the weight. The cached lookahead tables
            # and the state processor's generic action future are independent of it.
            hmm.alpha = spec.get(f"{spec['phase']}_hmm_alpha", 1.0)
        return RequestState(output, hard, hmm, minimum, terminal_eos, graph,
                            spec.get("eos_token_ids", [spec["eos_token_id"]]))

    def update_state(self, batch_update):
        if batch_update is None:
            return
        for index in batch_update.removed:
            self.requests.pop(index, None)
        for index, params, _prompt, output in batch_update.added:
            self.requests.pop(index, None)  # Also clears unguided slot replacements.
            request = self._new_request(params, output)
            if request is not None:
                self.requests[index] = request
        for source, destination, direction in batch_update.moved:
            first = self.requests.pop(source, None)
            second = self.requests.pop(destination, None)
            if first is not None:
                self.requests[destination] = first
            if direction.name == "SWAP" and second is not None:
                self.requests[source] = second

    @torch.inference_mode()
    def apply(self, logits):
        for index, request in self.requests.items():
            ids = torch.tensor([request.output], dtype=torch.long, device=logits.device)
            scores = logits[index:index+1]
            # HF MinLengthLogitsProcessor precedes custom processors.
            if len(request.output) < request.minimum:
                scores[:, request.eos_ids] = -torch.inf
            if request.hmm is not None:
                scores = request.hmm(ids, scores)
            if request.hard is not None:
                scores = request.hard(ids, scores)
            logits[index:index+1] = scores
        return logits

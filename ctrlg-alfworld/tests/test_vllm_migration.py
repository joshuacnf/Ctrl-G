import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import ctrlg
from ctrlg_alfworld.backends import BaseBackend, GenConfig, VLLMBackend
from ctrlg_alfworld.constraints import (HardDFALogitsProcessor, build_trie_dfa, dfa_accepts)
from ctrlg_alfworld.prompts import EpisodeHistory, PROMPT_FORMAT
from ctrlg_alfworld.vllm_guidance import (CtrlGLogitsProcessor, WIRE_KEY, graph_to_wire, graph_from_wire)
from ctrlg_alfworld.telemetry import summarize_phase_telemetry
from test_backend_integration import CharacterTokenizer, STATE, chunk
from ctrlg_alfworld.skills import SkillSet


class ChatTokenizer(CharacterTokenizer):
    def apply_chat_template(self, messages, *, add_generation_prompt, enable_thinking, **kwargs):
        return ''.join(f'[{m["role"]}]{m["content"]}[/end]\n' for m in messages) + (
            '[assistant]<think>\n' if enable_thinking else '[assistant]<think>\n</think>\n') * add_generation_prompt


def test_canonical_commits_only_execution_and_resets():
    tokenizer = ChatTokenizer()
    h = EpisodeHistory(tokenizer, 'SKILLS', 'TASK', 'INITIAL')
    initial = h.text
    prompt = h.prompt()
    # Rejected attempts have no API to mutate canonical history.
    for rejected in ('bad thought', 'bad state', 'bad action'):
        assert h.prompt() == prompt
    for action, observation in [('look', 'FEEDBACK1'), ('inventory', 'FEEDBACK2')]:
        old, ids = h.text, h.token_ids[:]
        h.commit(action, observation)
        assert h.text.startswith(old)
        assert h.token_ids[:len(ids)] == ids
        assert h.text.count(observation) == 1
    assert h.text.count('INITIAL') == 1
    assert h.text.count('<action>look</action>') == 1
    assert all(x not in h.prompt() for x in ('bad thought', 'bad state', 'bad action'))
    reset = EpisodeHistory(tokenizer, 'SKILLS', 'TASK', 'INITIAL')
    assert reset.text == initial
    assert 'FEEDBACK1' not in reset.prompt()


@pytest.mark.parametrize('thinking', [True, False])
@pytest.mark.parametrize('tokenizer_path', [
    str(Path(__file__).resolve().parents[2]/'models/Qwen3-0.6B-smoke'),
    os.environ.get('CTRLG_QWEN_TOKENIZER', str(Path(__file__).resolve().parents[2]/'models/Qwen3.5-tokenizer-smoke'))])
def test_real_qwen_shared_token_prefixes(thinking, tokenizer_path):
    from transformers import AutoTokenizer
    if not Path(tokenizer_path).exists() and tokenizer_path != os.environ.get('CTRLG_QWEN_TOKENIZER'):
        pytest.skip('provide CTRLG_QWEN_TOKENIZER for real Qwen token-boundary validation')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    h = EpisodeHistory(tokenizer, 'Skills: search carefully.', 'put a cup', 'a kitchen', enable_thinking=thinking)
    helper = BaseBackend()
    helper.tokenizer, helper.cfg = tokenizer, GenConfig(enable_thinking=thinking)
    for index in range(3):
        canonical = h.token_ids[:]
        p = h.prompt()
        assert tokenizer.encode(p, add_special_tokens=False)[:len(canonical)] == canonical
        thought = chunk('PRIVATE_THOUGHT</think>' if thinking else '', tokenizer)
        state_prompt = helper._state_prompt(p, thought)
        assert state_prompt.token_ids[:len(canonical)] == canonical
        state = chunk('PRIVATE_STATE</state>', tokenizer)
        head = helper._assemble_head(thought, state, use_state=True)
        action_prompt = helper._extend_prompt(p, head.chunk.text, head.chunk.token_ids)
        assert action_prompt.token_ids[:len(state_prompt.token_ids)] == state_prompt.token_ids
        h.commit('look', f'actual feedback {index}')
        assert 'PRIVATE_THOUGHT' not in h.prompt() and 'PRIVATE_STATE' not in h.prompt()


def params(graph, *, maximum=3, prefix=None, phase='action', terminal=False, **extra):
    spec = dict(version=2, phase=phase, graph=graph_to_wire(graph), minimum=1,
                maximum=maximum, eos_token_id=0, **extra)
    if prefix is not None:
        spec['hmm_prefix'] = prefix
    if terminal:
        spec['terminal_eos'] = True
    return SimpleNamespace(extra_args={WIRE_KEY:json.dumps(spec)}, max_tokens=maximum+int(terminal))


def update(processor, added=(), removed=(), moved=()):
    processor.update_state(SimpleNamespace(added=added, removed=removed, moved=moved))


@pytest.mark.parametrize('hmm', [False, True])
def test_worker_reference_reweighting_and_request_cache_isolation(hmm):
    torch.manual_seed(11)
    graph = build_trie_dfa([[1,2], [2,3]], 6)
    processor = CtrlGLogitsProcessor(None, 'cpu', False)
    processor.hmm = ctrlg.HMM(2, 6, 0)
    first, second = [], []
    p = params(graph, maximum=2, prefix=[4] if hmm else None, terminal=hmm)
    update(processor, added=[(0,p,[5],first),(1,p,[3],second)])
    ref = ctrlg.ConstraintLogitsProcessor(processor.hmm,
        ctrlg.DFAModel(graph, 6, dense_token_mask=False), 1, 2, [],
        prefix_ids=[4], suffix_ids=[0], temperature=1.0) if hmm else HardDFALogitsProcessor(graph,0,2,0)
    scores = torch.tensor([[.1,.8,.3,.2,-.2,.4], [.4,.2,.7,.1,.3,-.2]])
    for prefix in ([], [1], [1,2]):
        if prefix and not hmm and len(prefix) == 2:
            break
        first[:] = prefix
        result = processor.apply(scores.clone())
        reference_scores = scores[:1].clone()
        if len(prefix) < 1:
            reference_scores[:,0] = -torch.inf
        expected = ref(torch.tensor([prefix], dtype=torch.long), reference_scores)
        torch.testing.assert_close(result[0], expected[0])
        torch.testing.assert_close(torch.softmax(result[0]/.7,-1), torch.softmax(expected[0]/.7,-1))
    assert second == []
    if hmm:
        assert processor.requests[0].hmm.A_cache is not processor.requests[1].hmm.A_cache
        assert processor.requests[0].hmm.C_cache is processor.requests[1].hmm.C_cache
    # Swap and preemption/re-add including already generated tokens.
    old0, old1 = processor.requests[0], processor.requests[1]
    update(processor, moved=[(0,1,SimpleNamespace(name='SWAP'))])
    assert processor.requests[0] is old1 and processor.requests[1] is old0
    update(processor, removed=[0], added=[(0,SimpleNamespace(extra_args=None),[],[])])
    assert 0 not in processor.requests
    update(processor, moved=[(1,0,SimpleNamespace(name='UNIDIRECTIONAL'))])
    assert 1 not in processor.requests and processor.requests[0] is old0
    update(processor, removed=[0], added=[(0,p,[5],[2])])
    assert processor.requests[0] is not old0
    result = processor.apply(scores[:1].clone())
    expected = ref(torch.tensor([[2]]), scores[:1].clone())
    torch.testing.assert_close(result[0], expected[0])


def test_half_action_alpha_scales_each_correction_without_mutating_shared_lookahead():
    torch.manual_seed(21)
    graph = build_trie_dfa([[1, 2, 3], [1, 4, 5], [2, 1, 3]], 6)
    worker = CtrlGLogitsProcessor(None, 'cpu', False)
    worker.hmm = ctrlg.HMM(3, 6, 0)
    full = params(graph, prefix=[4], terminal=True)
    half_spec = dict(json.loads(full.extra_args[WIRE_KEY]), version=3, action_hmm_alpha=0.5)
    half = SimpleNamespace(extra_args={WIRE_KEY: json.dumps(half_spec)}, max_tokens=4)
    a, b = [], []
    update(worker, added=[(0, half, [], a), (1, full, [], b)])
    assert worker.requests[0].hmm.C_cache is worker.requests[1].hmm.C_cache
    assert [worker.requests[i].hmm.alpha for i in (0, 1)] == [0.5, 1.0]
    assert next(iter(worker.templates.values())).alpha == 1.0
    raw = torch.tensor([0.3, 0.1, 0.4, 0.5, -0.2, 0.0])
    for prefix, valid in [([], [1, 2]), ([1], [2, 4]), ([1, 2], [3]), ([1, 2, 3], [0])]:
        a[:], b[:] = prefix, prefix
        scores = worker.apply(raw.repeat(2, 1))
        for row in scores:
            assert (row > -1e20).nonzero().flatten().tolist() == valid
        if len(valid) == 2:
            i, j = valid
            correction = scores[:, i] - scores[:, j] - (raw[i] - raw[j])
            assert abs(correction[1]) > 1e-5
            torch.testing.assert_close(correction[0], 0.5 * correction[1])


@pytest.mark.parametrize('phase', ['state', 'action'])
@pytest.mark.parametrize('bad', [0, -0.1, 1.1, float('nan'), True, None])
def test_reject_invalid_alpha(phase, bad):
    key = f'{phase}_hmm_alpha'
    with pytest.raises(ValueError, match=key):
        GenConfig(**{key: bad})
    spec = dict(version=3, phase=phase, terminal_eos=phase == 'action',
                maximum=3, minimum=1, hmm_prefix=[2])
    spec[key] = bad
    p = SimpleNamespace(extra_args={WIRE_KEY: json.dumps(spec)}, max_tokens=3 + int(spec['terminal_eos']))
    with pytest.raises(ValueError, match=key):
        CtrlGLogitsProcessor.validate_params(p)


@pytest.mark.parametrize('phase,other', [('state', 'action'), ('action', 'state')])
@pytest.mark.parametrize('error', ['wrong_phase', 'both', 'terminal', 'v2', 'no_hmm', 'eos_only'])
def test_worker_rejects_misrouted_alpha(phase, other, error):
    spec = dict(version=3, phase=phase, terminal_eos=phase == 'action',
                maximum=3, minimum=1, hmm_prefix=[2])
    spec[f'{phase}_hmm_alpha'] = 0.5
    spec.update({
        'wrong_phase': dict(phase=other, terminal_eos=other == 'action'),
        'both': {f'{other}_hmm_alpha': 0.5},
        'terminal': dict(terminal_eos=phase != 'action'),
        'v2': dict(version=2),
        'no_hmm': dict(hmm_prefix=None),
        'eos_only': dict(eos_minimum_only=True),
    }[error])
    p = SimpleNamespace(extra_args={WIRE_KEY: json.dumps(spec)}, max_tokens=3 + int(spec['terminal_eos']))
    with pytest.raises(ValueError):
        CtrlGLogitsProcessor.validate_params(p)


def test_state_hmm_uses_generic_action_future_and_hard_budget():
    from ctrlg.utils import dfa_completion_log_probs, matmul_a_logb
    torch.manual_seed(4)
    state = build_trie_dfa([[1,2], [1,3], [2,1]], 6)
    action = build_trie_dfa([[3], [4,3]], 6)
    worker = CtrlGLogitsProcessor(None, 'cpu', False)
    worker.hmm = ctrlg.HMM(3,6,0)
    p = params(state, maximum=2, prefix=[4], phase='state',
        generic_action_graph=graph_to_wire(action), action_minimum=1,
        action_maximum=2, action_open_ids=[5])
    half_spec = dict(json.loads(p.extra_args[WIRE_KEY]), version=3, state_hmm_alpha=0.5)
    half = SimpleNamespace(extra_args={WIRE_KEY: json.dumps(half_spec)}, max_tokens=p.max_tokens)
    a, b = [], []
    update(worker, added=[(0, half, [], a), (1, p, [], b)])
    assert worker.requests[0].hmm.C_cache is worker.requests[1].hmm.C_cache
    assert [worker.requests[i].hmm.alpha for i in (0, 1)] == [0.5, 1.0]
    assert next(iter(worker.templates.values())).alpha == 1.0
    terminal = dfa_completion_log_probs(worker.hmm, ctrlg.DFAModel(action,6,dense_token_mask=False),1,2,[0])
    terminal = worker.hmm.beta[:,5] + matmul_a_logb(worker.hmm.alpha_exp, terminal[:,None]).squeeze(-1)
    ref = ctrlg.ConstraintLogitsProcessor(worker.hmm,ctrlg.DFAModel(state,6,dense_token_mask=False),
        1,2,[],prefix_ids=[4],suffix_ids=[],terminal_log_probs=terminal,temperature=1.0)
    hard = HardDFALogitsProcessor(state,0,2,0)
    raw = torch.tensor([0.3, 0.1, 0.4, 0.5, -0.2, 0.0])
    for prefix, valid in [([], [1, 2]), ([1], [2, 3])]:
        a[:], b[:] = prefix, prefix
        scores = worker.apply(raw.repeat(2, 1))
        ids = torch.tensor([prefix], dtype=torch.long)
        expected = hard(ids, ref(ids, raw[None].clone()))
        torch.testing.assert_close(scores[1:2], expected)
        for row in scores:
            assert (row > -1e20).nonzero().flatten().tolist() == valid
        i, j = valid
        correction = scores[:, i] - scores[:, j] - (raw[i] - raw[j])
        assert abs(correction[1]) > 1e-5
        torch.testing.assert_close(correction[0], 0.5 * correction[1])
    assert len(worker.terminals) == 1


def test_graph_wire_preserves_languages_and_budget_reachability():
    graph = build_trie_dfa([[1], [2,3,4]],6)
    restored = graph_from_wire(graph_to_wire(graph))
    for path in ([1],[2,3,4],[2], [3], [0]):
        assert dfa_accepts(graph,path) == dfa_accepts(restored,path)
    p = HardDFALogitsProcessor(restored,0,1,0)
    assert torch.isfinite(p(torch.empty(1,0,dtype=torch.long),torch.zeros(1,6))).nonzero().tolist() == [[0,1]]


@pytest.mark.parametrize('condition,state_alpha,alpha', [
    ('state_prompt', 1.0, 1.0), ('state_mask', 1.0, 1.0), ('state_ctrlg', 1.0, 1.0),
    ('state_ctrlg', 1.0, 0.5), ('state_ctrlg', 0.5, 0.5), ('state_ctrlg', 0.5, 1.0)])
@pytest.mark.parametrize('thinking', [True,False])
def test_all_vllm_routes_activate_the_correct_worker_guidance(condition,thinking,state_alpha,alpha):
    skills = SkillSet.from_file(Path(__file__).resolve().parents[1]/'templates/SKILLS.md')
    backend = object.__new__(VLLMBackend)
    backend.tokenizer = CharacterTokenizer()
    backend.vocab_size, backend.device = 128,'cpu'
    backend.cfg = GenConfig(enable_thinking=thinking, state_hmm_alpha=state_alpha, action_hmm_alpha=alpha)
    backend.hmm_model = object() if condition == 'state_ctrlg' else None
    calls = []
    def generate(prompt, stops, budget, temperature=None, **kwargs):
        spec = kwargs.get('guidance')
        calls.append((prompt, stops, spec))
        text = ('reason</think>' if stops == ['</think>'] else STATE+'</state>'
                if stops == ['</state>'] else 'inventory</action>' + ('\x00' if not stops else ''))
        ids = tuple(backend.tokenizer.encode(text))
        # CharacterTokenizer omits EOS in decode, as a real special token is
        # retained by this test's overridden decoder for terminal extraction.
        return chunk(text, backend.tokenizer) if stops else GeneratedChunk(text,ids,False,True,.01)
    from ctrlg_alfworld.generation import GeneratedChunk
    backend._generate_until = generate
    original_decode = backend.tokenizer.decode
    backend.tokenizer.decode = lambda ids, **kwargs: ''.join(chr(i) for i in ids)
    context = SimpleNamespace(token_ids=(65,),truncated=False)
    result = backend.generate_turn('P',skills,'put', constrained=condition!='state_prompt',
        use_hmm=condition=='state_ctrlg',hmm_context=context)
    phases = [c for c in calls if c[1] != ['</think>']]
    assert len(calls) == (3 if thinking else 2)
    assert result.parsed.parse_ok
    assert result.generated_eos_tokens == int(condition=='state_ctrlg')
    assert result.hmm_applied == (condition=='state_ctrlg')
    if condition=='state_prompt':
        assert all(c[2] is None for c in calls)
    else:
        assert phases[0][2]['phase']=='state' and phases[1][2]['phase']=='action'
        assert phases[0][2]['version'] == (3 if state_alpha != 1.0 else 2)
        assert phases[0][2].get('state_hmm_alpha', 1.0) == state_alpha
        assert 'action_hmm_alpha' not in phases[0][2] and 'state_hmm_alpha' not in phases[1][2]
        assert phases[1][2]['version'] == (3 if alpha != 1.0 else 2)
        assert phases[1][2].get('action_hmm_alpha', 1.0) == alpha
        assert ('hmm_prefix' in phases[0][2]) == (condition=='state_ctrlg')
        assert ('hmm_prefix' in phases[1][2]) == (condition=='state_ctrlg')
        if condition=='state_ctrlg':
            assert phases[0][2]['generic_action_graph']
            assert phases[1][2]['terminal_eos']


def test_missing_cache_telemetry_is_unavailable():
    result = summarize_phase_telemetry([{'state':dict(logical_input_tokens=20,
        cached_input_tokens=None,prefill_input_tokens=None,generated_tokens=2,request_latency_seconds=.1)}])
    assert result['state']['cached_input_tokens'] is None
    assert result['state']['prefill_input_tokens'] is None
    assert result['state']['logical_input_tokens'] == 20



def test_old_mixed_and_ineligible_artifacts_cannot_enter_new_dataset_or_resume(tmp_path):
    from ctrlg_alfworld.distillation import load_eligible_records
    from test_unmasked_collection_integration import collector
    path = tmp_path/'samples.jsonl'
    for value in ('state_with_persistent_history_no_oracle_v1', None):
        path.write_text(json.dumps(dict(prompt_format=value,distill_eligible=False))+'\n')
        with pytest.raises(ValueError,match='prompt_format'):
            load_eligible_records(path)
        with pytest.raises(ValueError,match='prompt_format'):
            collector.validate_artifact_prompt_formats(path)
    path.write_text(json.dumps(dict(prompt_format=PROMPT_FORMAT))+'\n'+
                    json.dumps(dict(prompt_format='old'))+'\n')
    with pytest.raises(ValueError,match='old/mixed'):
        collector.validate_artifact_prompt_formats(path)


def test_worker_rejects_inconsistent_budget_and_memory_reserve():
    graph=build_trie_dfa([[1,2]],6)
    p=params(graph,maximum=2,prefix=[4],terminal=True)
    p.max_tokens=2
    with pytest.raises(ValueError,match='budgets disagree'):
        CtrlGLogitsProcessor.validate_params(p)
    p.max_tokens=3
    worker=CtrlGLogitsProcessor(None,'cpu',False)
    worker.hmm=ctrlg.HMM(2,6,0)
    worker.memory_budget=1
    with pytest.raises(ValueError,match='reserved guidance memory'):
        update(worker,added=[(0,p,[],[])])


def test_worker_reserves_emission_normalization_workspace(monkeypatch):
    monkeypatch.delenv('CTRLG_HMM_PATH', raising=False)
    graph = build_trie_dfa([[1, 2]], 6)
    worker = CtrlGLogitsProcessor(None, 'cpu', False)
    worker.hmm = ctrlg.HMM(2, 6, 0)
    states = max(max(a, b) for a, b, _ in graph['edges']) + 1
    table_estimate = 4 * worker.hmm.hidden_states * (states * (2 + 6) + len(graph['edges']))
    # Tables alone fit exactly, but the full emission normalization scratch does
    # not. Reject before allocating a DFA or constructing the lookahead table.
    worker.memory_budget = worker._retained_bytes() + table_estimate
    with patch.object(ctrlg, 'DFAModel', side_effect=AssertionError('allocated before workspace check')) as build:
        with pytest.raises(ValueError, match='reserved guidance memory'):
            worker._template('test-state', graph, 1, 2, [])
        build.assert_not_called()


def test_vllm_request_retains_exact_phase_ids_and_null_cache_details():
    tokenizer=CharacterTokenizer()
    backend=object.__new__(VLLMBackend)
    backend.tokenizer,backend.cfg,backend.model=tokenizer,GenConfig(),'m'
    from ctrlg_alfworld.backends import ExactPrompt
    captured={}
    class Completions:
        def create(self,**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(text='look</action>',
                token_ids=tokenizer.encode('look</action>'),model_extra=None)],
                usage=SimpleNamespace(prompt_tokens=10,completion_tokens=13,prompt_tokens_details=None))
    backend.client=SimpleNamespace(completions=Completions())
    prompt=ExactPrompt('P',[80])
    result=backend._generate_until(prompt,['</action>'],32,.7)
    assert captured['prompt']==[80]
    assert captured['extra_body']['add_special_tokens'] is False
    assert result.telemetry['logical_input_tokens']==10
    assert result.telemetry['cached_input_tokens'] is None
    assert result.telemetry['prefill_input_tokens'] is None


@pytest.mark.parametrize('cached', [None,0,128])
def test_client_requires_live_guidance_and_measured_cache_hits(tmp_path,cached):
    from openai import BadRequestError
    from unittest.mock import Mock
    backend=object.__new__(VLLMBackend)
    backend.model,backend.tokenizer='m',CharacterTokenizer()
    manifest=dict(prompt_format=PROMPT_FORMAT,vllm_version='0.17.1',
        model='m',tensor_parallel_size=1,enable_prefix_caching=True,mamba_cache_mode='align',
        processor='ctrlg_alfworld.vllm_guidance:CtrlGLogitsProcessor')
    path=tmp_path/'server.json'
    path.write_text(json.dumps(manifest))
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    response=httpx.Response(400,request=httpx.Request("POST","http://localhost/v1/completions"))
    error=BadRequestError('unsupported Ctrl-G guidance request',response=response,body=None)
    backend.client=SimpleNamespace(get=lambda route,cast_to: {'version':'0.17.1'} if 'version' in route else '',
        completions=SimpleNamespace(create=Mock(side_effect=error)))
    from dataclasses import replace
    backend._generate_until=lambda *args,**kwargs: replace(chunk('x',backend.tokenizer),
        telemetry={'cached_input_tokens':cached})
    if cached:
        assert backend._validate_server(str(path),None)['enable_prefix_caching'] is True
        assert backend.cache_verification['cached_input_tokens']==cached
        backend.client.completions.create=Mock(return_value=None)
        with pytest.raises(ValueError,match='ignored Ctrl-G guidance'):
            backend._validate_server(str(path),None)
    else:
        with pytest.raises(ValueError,match='No reusable prefix-cache checkpoint'):
            backend._validate_server(str(path),None)


def test_worker_rejects_async_and_speculative_configuration_before_loading():
    with pytest.raises(ValueError,match='no-async-scheduling'):
        CtrlGLogitsProcessor(SimpleNamespace(speculative_config=None,
            scheduler_config=SimpleNamespace(async_scheduling=True)),'cpu',False)
    with pytest.raises(ValueError,match='speculative'):
        CtrlGLogitsProcessor(SimpleNamespace(speculative_config=object()),'cpu',False)



def test_slurm_resume_accepts_new_port_but_rejects_changed_cache_configuration():
    from test_unmasked_collection_integration import collector
    previous={field:None for field in collector.RESUME_COMPATIBILITY_FIELDS}
    previous['server_runtime']=dict(command=['serve','--port','8000'],
        effective_cache_configuration='capacity A',vllm_version='0.17.1',
        enable_prefix_caching=True,mamba_cache_mode='align')
    requested={**previous,'server_runtime':{**previous['server_runtime'],
        'command':['serve','--port','9000'],'effective_cache_configuration':'capacity B'}}
    collector.validate_resume_metadata(previous,requested)
    requested['server_runtime']['mamba_cache_mode']='none'
    with pytest.raises(ValueError,match='server_runtime'):
        collector.validate_resume_metadata(previous,requested)


def test_fixed_replay_benchmark_groups_requests_before_phase_totals():
    import importlib.util
    path=Path(__file__).resolve().parents[1]/'scripts/benchmark_prefix_cache.py'
    spec=importlib.util.spec_from_file_location('cache_benchmark',path)
    benchmark=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    records=[dict(step=step,phase=phase,telemetry=dict(logical_input_tokens=10,
        cached_input_tokens=4,prefill_input_tokens=6,generated_tokens=1,request_latency_seconds=.1))
        for step in range(2) for phase in ('thought','state','action')]
    totals=benchmark.summarize_requests(records)
    for phase in ('thought','state','action'):
        assert totals[phase]['logical_input_tokens']==20
        assert totals[phase]['cached_input_tokens']==8
        assert totals[phase]['prefill_input_tokens']==12
        assert totals[phase]['generated_tokens']==2


def test_vllm_rejects_zero_temperature_sampled_head_before_any_request():
    backend=object.__new__(VLLMBackend)
    backend.cfg=GenConfig(rollout_temperature=0)
    with pytest.raises(ValueError,match='positive rollout_temperature'):
        backend.generate_turn('P',None,'put',constrained=True,greedy_head=False)


def test_generation_defaults_follow_nested_model_config_when_generation_file_is_absent(tmp_path):
    import transformers
    if int(transformers.__version__.split('.')[0]) >= 5:
        pytest.skip("vLLM 0.17.1 configuration contract is verified in the Transformers 4.x environment")
    from ctrlg_alfworld.backends import load_generation_defaults
    (tmp_path/'config.json').write_text(json.dumps(dict(model_type='qwen3_5',
        text_config=dict(model_type='qwen3_5_text',eos_token_id=17,top_k=20))))
    defaults=load_generation_defaults(str(tmp_path))
    assert defaults.eos_token_id==17 and defaults.top_k==20
    (tmp_path/'generation_config.json').write_text(json.dumps(dict(eos_token_id=[17,18],top_k=30)))
    defaults=load_generation_defaults(str(tmp_path))
    assert defaults.eos_token_id==[17,18] and defaults.top_k==30


def test_collection_preserves_vllm_auto_defaults_while_evaluation_matches_hf():
    import transformers
    if int(transformers.__version__.split('.')[0]) >= 5:
        pytest.skip("vLLM 0.17.1 sampling-default contract uses Transformers 4.x")
    from transformers import GenerationConfig
    from ctrlg_alfworld.backends import sampling_defaults_for_reference
    config=GenerationConfig(eos_token_id=17)
    assert sampling_defaults_for_reference(config,collection_sampling=True)['top_k']==-1
    assert sampling_defaults_for_reference(config)['top_k']==50
    config.top_k,config.top_p=20,.95
    for collection in (False,True):
        settings=sampling_defaults_for_reference(config,collection_sampling=collection)
        assert settings['top_k']==20 and settings['top_p']==.95


def test_real_sdk_completion_transport_and_cache_usage_contract(tmp_path):
    import openai
    if int(openai.__version__.split('.')[0]) >= 3:
        import httpx2 as httpx
    else:
        import httpx
    probes=[]
    def handle(request):
        if request.url.path=='/version':
            return httpx.Response(200,json={'version':'0.17.1'})
        if request.url.path=='/metrics':
            return httpx.Response(200,text='vllm:cache_config_info{block_size="16"} 1')
        assert request.url.path=='/v1/completions'
        body=json.loads(request.content)
        if body.get('vllm_xargs'):
            return httpx.Response(400,json={'error':{'message':'unsupported Ctrl-G guidance request','type':'BadRequestError'}})
        probes.append(body)
        assert isinstance(body['prompt'],list)
        assert body['add_special_tokens'] is False and body['return_token_ids'] is True
        return httpx.Response(200,json=dict(id='probe',object='text_completion',created=0,model='m',
            choices=[dict(index=0,text='x',token_ids=[120],finish_reason='length')],
            usage=dict(prompt_tokens=1000,completion_tokens=1,total_tokens=1001,
                       prompt_tokens_details=dict(cached_tokens=64 if len(probes)>1 else 0))))
    backend=object.__new__(VLLMBackend)
    backend.model,backend.tokenizer,backend.cfg='m',CharacterTokenizer(),GenConfig()
    backend.client=openai.OpenAI(base_url='http://local.test/v1',api_key='EMPTY',max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    manifest=dict(prompt_format=PROMPT_FORMAT,vllm_version='0.17.1',model='m',
        tensor_parallel_size=1,enable_prefix_caching=True,mamba_cache_mode='align',
        processor='ctrlg_alfworld.vllm_guidance:CtrlGLogitsProcessor')
    path=tmp_path/'server.json'
    path.write_text(json.dumps(manifest))
    runtime=backend._validate_server(str(path),None)
    assert len(probes)==2
    assert backend.cache_verification['cached_input_tokens']==64
    assert backend.cache_verification['prefill_input_tokens']==936
    assert runtime['effective_cache_configuration'] is not None
    backend.client.close()

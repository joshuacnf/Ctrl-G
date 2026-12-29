# ctrlg-alfworld vLLM migration

See the [current Slurm grid](../README.md#standard-slurm-grid) and
[experiment history](experiment_history.md) for the k8 evaluation defaults.
Both ALFWorld guidance weights now default to 0.5. The underlying Ctrl-G
processor still defaults to 1.0. The validation report and inventory below
describe the original migration revision.

The replacement prompt format is `canonical_action_observation_v2`. Recollect
rollouts and retrain the HMM; old or mixed prompt-format samples, resume inputs,
checkpoints, and evaluation traces are rejected. Historical artifacts are never
rewritten by the migration. No legacy prompt switch exists.

`EpisodeHistory` retains a canonical system/skill/task/observation render and
commits only an executed `<action>` message and its actual observation message.
The next decision appends the tokenizer's assistant-generation suffix. Thought,
state, and action requests use exact continuation token IDs on a temporary branch.
Appending a turn checks both text and real tokenizer prefix equality. A template
that rewrites earlier messages fails clearly. Generated thoughts/states stay in
logs. Observations occur once; no changing counters live in the canonical prefix.
An action is prefetched again on the canonical branch when committed, because its
temporary thought/state-dependent KV representation is unsuitable there.

All three evaluation arms default to vLLM. `state_prompt` is unconstrained;
`state_mask` uses the original token DFA and budget reachability; `state_ctrlg`
uses the original `ConstraintLogitsProcessor`, context-conditioned forward pass,
state-to-generic-action lookahead, and policy-action joint guidance. Policy parsing,
compilation, priorities, HMM context JSON, window/truncation rules, censoring and
training target boundaries retain their existing algorithms. No environment
admissible-command list enters a prompt or processor.

The V1 worker adapter owns one request state per live slot. Removal, replacement,
swap, unidirectional movement, preemption/re-addition and concurrent requests are
handled explicitly. Worker-local bounded LRU caches share immutable DFA and HMM
backward tables. Forward caches are private to each request. HMM weights load once
per worker. The processor runs minimum-length EOS masking, then HMM reweighting,
then the hard reachability mask for state; vLLM applies temperature and top-k/top-p
once afterwards. Ctrl-G actions sample their terminal EOS; other actions stop at
`</action>`. The original condition-specific terminal behavior is preserved.

The original HF implementation is available only via explicit `--backend hf`,
using this same prompt format. vLLM rejects beam widths other than 1, non-unit
repetition penalties, nonzero min-p, and unsupported model generation processors
instead of changing their ordering or silently falling back. Model generation
configuration supplies top-k/top-p and EOS IDs; when `generation_config.json`
is absent, HF's own nested model-config precedence supplies them without requiring
the pinned Transformers version to implement the Qwen3.5 model class; per-phase temperature/budgets and
collection retry/execution selection are preserved. Collection retains the old
vLLM auto-server rule (non-default HF generation fields over neutral vLLM
defaults); evaluation retains HF's full generation defaults. This distinction
is explicit in sampling provenance, including the default top-k difference when
a model provides no non-default top-k. A model-imposed collection
`max_new_tokens` cap is rejected rather than silently overriding phase budgets. New serialization can change
model outputs and trajectories; it is not byte-equivalent to the former prompts.

## Setup and execution

Use a separate Linux CUDA environment. The integration pins **vLLM 0.17.1** and
its V1 worker API. This release includes Qwen3.5 and hybrid `align` prefix caching;
the [official cache flags](https://docs.vllm.ai/en/v0.17.1/configuration/engine_args/),
[worker interface](https://docs.vllm.ai/en/v0.17.1/api/vllm/v1/sample/logits_processor/interface/),
and [sampler ordering](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/sample/sampler.py)
were inspected. Hybrid align caching remains experimental in this release: a flag
alone is not evidence of a cache hit. Do not replace the pin with an unchecked
minimum version. The server extra follows this release's official dependency
limits: Transformers 4.56–4.x, OpenAI SDK 2.x below 2.25, and the vLLM wheel's
Torch 2.10 CUDA stack. Use a separate environment for the HF Qwen3.5 model
reference, which needs a Transformers release with native Qwen3.5 support.

```bash
pip install -e . -e 'ctrlg-alfworld[vllm]'
export PYTHONPATH="$PWD/ctrlg-alfworld/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
MODEL=Qwen/Qwen3.5-9B
HMM=/path/to/new-format/k8/checkpoint-824
python ctrlg-alfworld/scripts/serve_vllm.py --model "$MODEL" --hmm "$HMM" \
  --manifest out/vllm-server.json --gpu-memory-utilization 0.45 \
  --guidance-memory-gib 22
# In another shell, with the same environment:
for CONDITION in state_prompt state_mask state_ctrlg; do
  HMM_ARGS=()
  if [[ "$CONDITION" == state_ctrlg ]]; then HMM_ARGS=(--hmm "$HMM"); fi
  python ctrlg-alfworld/scripts/run_eval.py --backend vllm --model "$MODEL" \
    --condition "$CONDITION" "${HMM_ARGS[@]}" --server_manifest out/vllm-server.json \
    --out out/evaluation
 done
python ctrlg-alfworld/scripts/run_rollouts.py --model "$MODEL" --backend vllm \
  --server_manifest out/vllm-server.json --out out/new-rollouts
```

For a bounded cluster route check, run one two-step episode per arm with a
new-format checkpoint:

```bash
for CONDITION in state_prompt state_mask state_ctrlg; do
  MODEL=Qwen/Qwen3.5-9B HMM=/path/to/new-format/k8/checkpoint-824 \
    sbatch ctrlg-alfworld/slurm/alfworld_eval.sh "$CONDITION" 1 2
done
```

The server launcher validates installed cache/processor/request APIs, uses
`--enable-prefix-caching --mamba-cache-mode align`, disables model-side sampling
defaults in the server, and enables cached-token usage details. It writes versions,
full command/configuration, available effective cache-configuration metric,
checkpoint hash, HMM size, KV utilization and guidance
reserve. Clients check the live version, reject an ignored worker extension with
a capability probe, and require a measured cache hit on a repeated warmup request.
The warmup is outside experiment metrics. A missing cache counter causes startup
verification to fail clearly. Worker requests also bind HMM guidance to the
checkpoint hash. A standalone server without this manifest cannot be advertised
as a supported experiment configuration.

The launcher calls the pinned [CLI `main()`](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/entrypoints/cli/main.py)
in the same interpreter after validation and manifest writing. It no longer
replaces Python with `execv`, so the API server reuses the launcher's heavy
imports. The manifest's `command` remains the equivalent standalone CLI command,
with the same arguments. vLLM still creates its necessary engine/worker processes;
their imports and model loading remain part of startup.

Before heavy imports, the launcher selects `VLLM_USE_V2_MODEL_RUNNER=0` and
`VLLM_WORKER_MULTIPROC_METHOD=spawn`. It explicitly overrides an inherited `fork`
setting because GPU-memory validation initializes CUDA in the API-server process.
This follows the pinned [CLI's spawn default](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/entrypoints/utils.py#L147-L165)
and avoids forking initialized CUDA. vLLM is imported before provenance/Torch so
its [import-time environment setup](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/env_override.py)
runs first; the runner selection precedes vLLM's environment reads and eventual
[environment caching](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/envs.py#L1615-L1649).
Heavy imports and validation live inside the guarded launcher `main()`, so spawned
children can reimport the launcher without repeating validation or starting a server.

`--gpu-memory-utilization` leaves memory outside vLLM's model/KV budget for HMM
weights and guidance. The launcher checks the reserve; worker construction checks
estimated lookahead/workspace plus retained tables and active requests against
that reserve, evicting idle tables or failing with an actionable error. Increase
`--guidance-memory-gib` and reduce utilization together when needed; lowering
concurrency also reduces active request memory. The default is one GPU / TP=1. Async scheduling and speculative decoding are
explicitly unsupported by this adapter; the launcher disables async scheduling
so live output-token references are current before each worker score.
`CTRLG_LOOKAHEAD_CACHE_SIZE` controls the bounded table cache (default 4).

HMM token scoring also needs an emission-sized normalization scratch tensor.
The worker includes it when checking the lookahead/workspace reserve, before
building the table. `ctrlg.utils.matmul_log` uses ordinary `@torch.compile`,
with PyTorch's padding optimization enabled by default. Inductor's padding
benchmark can temporarily duplicate the 4096-by-248077 FP32 emission matrix
(about 3.79 GiB) on top of the live model, KV cache and HMM/lookahead allocation.
For the 47 GB retry, keep `CTRLG_GUIDANCE_MEMORY_GIB=20` and set
`VLLM_GPU_MEMORY_UTILIZATION=0.50` to leave more physical headroom for the
compiler allocation. Set `TORCHINDUCTOR_SHAPE_PADDING=1` explicitly if the
submission environment might contain an earlier padding-disable override.
On the measured 46.38 GiB GPU, reducing utilization from 0.55 to 0.50 should
free roughly 2.32 GiB, assuming other allocations are similar. GPU fit and
performance still need measurement; this does not change scoring equations,
prompt/tokenization or token budgets. The compiler option is documented in Torch 2.10's
[`torch.compile` API](https://docs.pytorch.org/docs/2.10/generated/torch.compile.html).
Verify a first guided state/action on the target GPU with `EPISODES=1` and a
fresh output directory: a startup-only `EPISODES=0` run does not exercise this
scoring path. Repository-only changes do not require rebuilding the wheel
archive, because Ctrl-G is imported from the repository via `PYTHONPATH`.

The Slurm collection, single-evaluation and grid launchers source `start_vllm.sh`.
They start the same pinned worker server in every arm. Configure
`VLLM_GPU_MEMORY_UTILIZATION`, `CTRLG_GUIDANCE_MEMORY_GIB`, `VLLM_MAX_MODEL_LEN`,
and `VLLM_MAX_NUM_SEQS` for the hardware. An existing evaluation condition file
is refused; use a fresh output directory. Collection retains its explicit
`--resume`/`--overwrite` behavior, now with prompt/runtime compatibility checks.

## Startup timing and cached-model loading

The server now passes the pinned release's
[`--language-model-only`](https://docs.vllm.ai/en/v0.17.1/configuration/engine_args/#--language-model-only)
flag. ALFWorld sends text only, so image/video encoder profiling is unnecessary.
The manifest records this setting; prompts, HMM evidence, generation limits,
prefix caching, compilation, and guidance checks retain their settings.

`eval_grid.sh` prints the condition, model and output path before environment activation.
The shared launcher starts unbuffered Python, prints readiness progress and a
process CPU/RSS/wait-channel snapshot every 30 seconds, and reports elapsed time
when the API becomes ready. It also reports premature server exit codes and the
last 60 server-log lines, instead of failing with an unexplained `kill -0` error.
Readiness HTTP calls are bounded; the startup deadline remains 20 minutes.

`serve_vllm.py` writes flushed `[ctrlg-startup ...]` markers with UTC timestamps,
PID, elapsed time and stage durations around vLLM imports, Ctrl-G/provenance
imports, API validation, CUDA initialization, HMM checkpoint hashing, runtime
version collection, manifest writing and CLI import/dispatch. The final
`enter vLLM engine startup` marker hands timing over to vLLM's model-loading,
compilation, CUDA-graph and warmup logs. Importing the launcher in spawned workers
does not run these stages again.

For a diagnostic submission, prepend `CTRLG_PROFILE_IMPORTS=1` to the usual
`sbatch` command. This adds Python's `-X importtime` output to the same
`logs/vllm_<job>_<task>.log`; leave it off for steady-state measurements because
profiling itself adds overhead. Extract stage markers with:

```bash
rg 'ctrlg-startup|Model loading took|torch.compile takes|Graph capturing finished|Application startup complete' \
  logs/vllm_<job>_<task>.log
```

Once the model/tokenizer files are cached under the selected `HF_HOME`, prepend
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` to use that cached snapshot without Hub
metadata requests. Hugging Face documents that
[`HF_HUB_OFFLINE`](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhuboffline)
skips even the HTTP checks normally made for cached files. Missing cached files
fail in offline mode; use an online preparation run first when needed. Keep the
same cache/revision when comparing runs.

Interpret the timings before moving files or changing engine settings:

- A long gap before Python's first marker, or slow import stages/importtime
  entries, points to interpreter/package startup. A shared-filesystem virtual
  environment can spend time reading many small files; a site-supported local
  environment or container is the relevant optimization if measured.
- A slow `hash HMM checkpoint` stage is checkpoint I/O. A node-local copy can
  help; keep fingerprint validation enabled. Copy time also counts toward the
  job and should be included when evaluating the benefit.
- Delays after CLI dispatch need vLLM's own timestamps. Offline mode can remove
  Hub metadata checks. Preserve an existing compatible compilation cache for
  repeated runs; an empty per-job cache forces compilation again.

Target-cluster startup time and the improvement from text-only/offline loading
must still be measured; local launcher tests do not establish a GPU speedup.

### When startup is waiting on NFS

A process repeatedly in state `D` with wait channel `nfs_wait_bit_killable`
is waiting on the shared filesystem. The profiled xgpi11 run spent roughly the
first 15 minutes in that state before the 1200-second launcher deadline expired.
Its final lines were still Python import timings. Offline Hub mode does not
remove filesystem waits, and writing import profiling output to NFS adds I/O.

The collection, single-evaluation and grid launchers accept
`CTRLG_RUNTIME_ARCHIVE` to create a Python environment on node-local disk.
Prepare a wheel archive **on the Linux cluster**, once per environment version,
outside the GPU evaluation allocation:

```bash
bash ctrlg-alfworld/slurm/prepare_runtime.sh
```

This creates `out/alfworld-runtime-wheels.tar` and the wheel directory beside it.
It snapshots all installed non-editable requirements, builds/downloads wheels
from their original requirements, and creates exact name/version install pins.
The repository's editable packages continue to come from `PYTHONPATH`. Other
editable packages must be made available separately. The script refuses to
overwrite an existing output; supply a fresh directory as its first argument
after changing dependencies. Keep the archive with the experiment's runtime
version. Preparation may take time, but is shared by subsequent jobs.

Then prepend these settings to the usual evaluation command, with a fresh output:

```bash
CTRLG_RUNTIME_ARCHIVE=out/alfworld-runtime-wheels.tar CTRLG_PROFILE_IMPORTS=0 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
ALLOW_HMM_PROMPT_MISMATCH=1 ALLOW_SKILLS_MISMATCH=1 \
CTRLG_GUIDANCE_MEMORY_GIB=20 VLLM_GPU_MEMORY_UTILIZATION=0.55 \
MODEL=Qwen/Qwen3.5-9B \
HMM_K8=results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824 \
OUTPUT=results/alfworld/vllm_migration/testing/startup_local_9b EPISODES=0 \
sbatch --array=0 -t 30:00 ctrlg-alfworld/slurm/eval_grid.sh
```

`setup_runtime.sh` extracts the archive to a unique directory under
`${CTRLG_LOCAL_ROOT:-${SLURM_TMPDIR:-/tmp}}`. Set `CTRLG_LOCAL_ROOT` to the site's
node-local scratch directory if needed. It rejects a detected NFS/CIFS root,
recreates the venv at its final location, installs the archived pinned wheels
with no indexes, dependency fetching or source builds, and activates it for
both the server and evaluation client. Temporary pip files also stay local.
The compatible base Python used by the cluster environment must be present on
the compute node; `CTRLG_BOOTSTRAP_PYTHON` can explicitly select it. This avoids
relocating a copied venv with stale activation or console-script paths.

Stage markers separately report extraction, environment creation/installation,
and server startup. The 20-minute server-readiness deadline starts after staging;
the Slurm allocation includes staging as well. `EPISODES=0` performs setup/client
checks without evaluation episodes. Measure that route before a full run.

In this mode the live server log is node-local (its path is printed in Slurm
stderr). On normal job exit or startup failure, cleanup stops the server, copies
the full log to the usual `logs/vllm_<job>_<task>.log`, and removes only the
job-owned staging directory. A log-copy failure retains the directory for
recovery. `CTRLG_KEEP_LOCAL_RUNTIME=1` also retains it for debugging. A hard Slurm
kill can prevent cleanup, so use the printed node-local path when needed.
The shared environment, wheel archive and experiment outputs are never removed.
The model cache, HMM checkpoints and compilation cache retain their selected
locations; their own stage timings may identify further I/O work.

## Telemetry and reproducible cache benchmark

Each generated phase records logical input tokens, server-reported cached tokens,
uncached/prefill tokens, generated tokens and request wall latency. Missing server
values are `null`, never zero. Existing `prompt_tokens` remains the logical
first-phase context length; it is not relabeled as GPU prefill. Generated-token
and latency metrics keep their previous meanings. Phase summaries expose their
availability counts and do not turn incomplete measurements into complete totals.

For the main Slurm environment, run the bounded end-to-end check with:

```bash
MODEL=Qwen/Qwen3.5-9B sbatch ctrlg-alfworld/slurm/benchmark_prefix_cache.sh
```

This prepares the fixture, starts fresh cache-on and cache-off servers, checks
reuse, and writes `comparison.json` plus raw requests, GPU memory and server logs.
The one-hour allocation is bounded and does not submit full evaluation jobs.

For manual operation, prepare one fixed teacher fixture (3 steps, at most 9 requests), then restart the
server separately for each measurement. Only preparation constructs prompts from
sampled continuations. Both measurements replay identical saved token IDs and
fixed executed actions/observations, regardless of their generated outputs.
Measured requests decode one token each by default (`--decode-tokens 1`) to
isolate prefill timing from different completion lengths. These request latency
measurements are distinct from full-turn evaluation latency.
The fixture uses synthetic repeated scene feedback (default 2048 tokens per step)
to cross hybrid checkpoint boundaries within three steps; it measures cache
behavior and is not a task-success evaluation. Reduce `--feedback-tokens` only
when the context limit requires it.

```bash
# Start cache-enabled server as above, then prepare (preparation is not timed):
python ctrlg-alfworld/scripts/benchmark_prefix_cache.py --prepare --model "$MODEL" \
  --manifest out/vllm-server.json --fixture out/cache-fixture.json --out out/unused.json
# Restart serve_vllm.py without --hmm, retaining the same model/configuration.
python ctrlg-alfworld/scripts/benchmark_prefix_cache.py --model "$MODEL" \
  --manifest out/vllm-server.json --fixture out/cache-fixture.json --out out/cache-on.json \
  --require-reuse
# Restart again, adding --disable-prefix-caching to serve_vllm.py.
python ctrlg-alfworld/scripts/benchmark_prefix_cache.py --model "$MODEL" \
  --manifest out/vllm-server.json --fixture out/cache-fixture.json --out out/cache-off.json
```

Compare matching `fixture_sha256` values, per-request cached/prefill tokens,
per-phase latency totals, and `gpu_memory` (nvidia-smi used/total MiB). The enabled
run's `--require-reuse` checks hits beyond both the canonical boundary in later
generation phases and the initial history in subsequent steps. Failure is a
failed integration check: inspect the server log's actual block/checkpoint sizes,
cache capacity, and request records. Align caching rounds down to reusable hybrid
checkpoints, so short appended turns need not produce a new reusable checkpoint
on every step. No percentage savings is an acceptance threshold.

## Validation status

The launcher startup fix has **20 focused tests** passing under Python 3.12.3,
using mocked vLLM/Torch/CUDA APIs without loading a model:

```bash
.venv-alfworld/bin/python -m pytest -q ctrlg-alfworld/tests/test_serve_vllm.py
```

They cover same-interpreter CLI dispatch, unchanged arguments/manifests, early
environment setup, safe spawn reimports, CLI exit propagation, and API/CUDA/memory/HMM
validation failures. A combined local run with `test_vllm_migration.py` and
`test_provenance.py` passed **51 tests** in 124.53 seconds, using the existing WSL
Torch and pinned tokenizer/API environment rather than the pinned vLLM CUDA server.
Target Slurm startup time, GPU memory and cache-benchmark
results after this fix remain unmeasured. The cache benchmark still allows 600
seconds for each of its three sequential server startups.

CPU/reference, real-tokenizer, provenance and regression results are recorded in
the migration report below. Full target GPU execution requires a Qwen3.5 model,
new-format HMM checkpoint, and the pinned server environment. Cache hits, latency,
and model/KV/guidance peak memory for that workload must be measured using the
commands above; this implementation does not infer them from token-prefix tests.


## Validation report — 2026-12-09

Work started from clean HEAD `506c8b7fbd2d860d575414f1611e29a303efe73a` on
`codex/alfworld-vllm-migration`, created before edits. No applicable repository
`AGENTS.md` was found. The skill document and existing experiment artifacts were
not rewritten.

The final complete regression run passed **276 tests and 253 subtests** in
216.68 seconds. It used Python 3.12.3, Transformers 4.57.6, OpenAI SDK 2.24.0,
and local Torch 2.13.0+cu130 on an 8 GB RTX 4060. The isolated dependency check
used the server-compatible tokenizer/SDK versions while reusing local Torch;
it did not install or execute the vLLM CUDA wheel or Torch 2.10 server stack.
Python syntax, all Slurm shell syntax, and Git whitespace checks also passed.

Coverage includes canonical multi-step history/reset and retry isolation; Qwen3
and original Qwen3.5 tokenizer IDs in both thinking modes; exact phase
continuations and delimiter spans; all three vLLM routes; hard-mask reachability;
state/action HMM scores against the original reference; shared immutable
lookahead with independent request caches; slot swaps, moves and re-addition;
new/mixed-format dataset, checkpoint, result and resume validation; Slurm port
changes on resume; and existing conditional-HMM training/scoring regressions.
The real SDK was exercised against an in-memory HTTP transport for completion
payloads, safe capability rejection, version routing and cache-usage parsing.
Those simulated cache counters are not GPU measurements. The existing small
GPU lookahead-memory regression also passed after excluding one-time kernel/
BLAS initialization from its cache-allocation measurement.

No full target evaluation or Slurm job was submitted. The local machine had no
vLLM installation, target Qwen3.5 weights, or matching new-format HMM checkpoint.
Only tokenizer assets were fetched for these checks. The main model evaluation
and cache benchmark are intended for the Slurm cluster.

| Target runtime measurement | Result here |
|---|---|
| Real vLLM cached/prefill tokens across phases and environment steps | Unavailable |
| Qwen3.5 cache-on/off request latency | Unavailable |
| Target model/KV/HMM peak GPU memory | Unavailable |
| ALFWorld success/trajectory measurements after migration | Unavailable |

The remaining integration checks are native worker loading and batching under
the pinned vLLM/Torch CUDA stack, actual hybrid checkpoint reuse, numerical
behavior with the trained HMM, and workload memory/latency. Use the bounded
three-arm route smoke and `slurm/benchmark_prefix_cache.sh` above. A cache-on run
that lacks the required measured reuse fails rather than being reported as a
successful optimization. Size the guidance reserve for the actual HMM and DFA
workspace on the allocated GPU; the default reserve is not a measured capacity
recommendation for a 4096-state HMM.

To reproduce CPU/reference validation in the appropriate environment:

```bash
pip install pytest
export PYTHONPATH="$PWD/ctrlg-alfworld/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
# A local path or public tokenizer ID. Only tokenizer assets are needed.
CTRLG_QWEN_TOKENIZER=Qwen/Qwen3.5-9B OMP_NUM_THREADS=1 \
  python -m pytest ctrlg-alfworld/tests -q
```

Local Qwen3 smoke assets are optional; their tests skip when absent. The
Qwen3.5 override ensures that its real token-prefix checks run on the cluster.

## Complete change inventory

This inventory covers implementation commit `a5dcc006e196d5bb34dfa482ae2f25f6c3ab01ef`
(`a5dcc00`): **35 files, 1,798 added lines, and 212 removed lines**. The branch
was created from `506c8b7fbd2d860d575414f1611e29a303efe73a` before implementation.
This follow-up expands the documentation on the same migration branch.

### Prompts, history, and token accounting

| File | Change |
|---|---|
| `ctrlg-alfworld/src/ctrlg_alfworld/prompts.py` | Introduced `canonical_action_observation_v2` and `EpisodeHistory`. Canonical chat holds fixed instructions, raw skills, task, initial observation, and committed action/feedback pairs. Appending history and adding a generation suffix check both rendered text and tokenizer-ID prefix equality. Removed changing step counters and duplicate current-observation rendering. Thinking-off instructions are appended without rewriting the skill document. |
| `ctrlg-alfworld/src/ctrlg_alfworld/agent_loop.py` | Creates fresh canonical history on reset, requests decisions from its temporary continuation, commits the action actually sent to the environment with its resulting observation, and writes prompt-format and phase-telemetry fields into evaluation records. Generated thoughts and states remain in logs rather than later prompts. |
| `ctrlg-alfworld/src/ctrlg_alfworld/generation.py` | Added request telemetry to `GeneratedChunk` and per-phase telemetry to `TurnGeneration`. Existing sampled-token, inserted-delimiter, repair, truncation, and terminal-EOS accounting remains separate. |
| `ctrlg-alfworld/templates/rollout_no_history.md` | Deleted the superseded first-turn prompt template. |
| `ctrlg-alfworld/templates/rollout_with_history.md` | Deleted the superseded history prompt template. There is no legacy prompt-format mode. |

The committed action is serialized anew on the canonical branch. Its KV state
from the temporary thought/state branch is not transplanted. The implementation
uses ordinary completion requests and automatic prefix caching rather than
manual LLM KV-cache cloning or cropping.

### Backends and guidance

| File | Change |
|---|---|
| `ctrlg-alfworld/src/ctrlg_alfworld/backends.py` | Added `ExactPrompt` and shared continuation helpers so later phases receive the exact selected token IDs. Both HF reference requests and vLLM requests use those continuations. vLLM now implements native thought generation, unconstrained evaluation, hard-DFA state/action generation, context-conditioned state HMM guidance with generic-action lookahead, and policy-action HMM guidance with sampled terminal EOS. Shared orchestration parses the state and compiles its action policy between requests. The client sends compressed DFA descriptions, budgets, HMM prefixes, EOS settings, and checkpoint identity to the worker. Added live server-version/capability/cache-hit checks, manifest validation, typed SDK response parsing, effective-cache configuration recording, and phase usage/latency extraction. Added model-config fallback when `generation_config.json` is missing. Made the prior vLLM-collection versus HF-evaluation sampling-default distinction explicit and recorded it. Unsupported beam widths, incompatible client versions, sampling filters/processors, nonpositive sampled-evaluation temperatures, and model-imposed collection token caps fail clearly. HF remains an explicit reference backend and never substitutes for a vLLM route. |
| `ctrlg-alfworld/src/ctrlg_alfworld/vllm_guidance.py` | Added the vLLM 0.17.1 V1 worker processor, compressed JSON DFA wire format, reconstruction and cache keys, per-slot request state, and removal/replacement/swap/move/preemption handling. Loads HMM weights once per relevant worker and verifies checkpoint/vocabulary/EOS compatibility. Reuses bounded DFA, terminal-lookahead, and immutable HMM backward-table caches while keeping forward/DFA-prefix caches request-local. Calls the existing hard-mask and HMM implementations with the original budgets, state-to-generic-action continuation, and action EOS behavior. Runs before vLLM temperature/sampling, with HMM temperature fixed at one. Adds guidance-memory estimates/capacity guards and rejects async scheduling or speculative decoding. |
| `ctrlg/utils.py` | Added `ConstraintLogitsProcessor.for_request()`: shares immutable backward/lookahead tables while constructing independent context-conditioned forward and DFA-prefix caches for each request. The existing HMM reweighting and completion-probability algorithms were reused. |

The state schemas, action grammar, policy compiler/priorities, and prohibition
on putting `admissible_commands` into prompts or constraints were retained.
`constraints.py` was inspected and reused without an implementation change.

### Collection, datasets, provenance, and summaries

| File | Change |
|---|---|
| `ctrlg-alfworld/scripts/run_rollouts.py` | Uses one canonical history per episode and commits only the selected, executed action and actual feedback. Rejected attempts continue to be logged and do not alter canonical history. Added `--server_manifest`, collection sampling-reference selection, runtime/sampling/cache-verification metadata, per-attempt phase telemetry, and format markers on samples, episode records, and history records. Resume validates every complete record's format and stable runtime/sampling settings. New Slurm ports, command paths, and effective cache capacity do not by themselves invalidate a resume; each resumed job's complete manifest and cache verification are retained in resume history. Existing retries, execution selection, audit logging, locks, and explicit resume/overwrite behavior were preserved. |
| `ctrlg-alfworld/scripts/run_eval.py` | Added vLLM as the default backend for all three conditions, explicit HF selection, server URL/manifest arguments, and forwarding of the appropriate HMM checkpoint. Records backend, sampling defaults, server configuration, startup cache evidence, and aggregated phase telemetry. Refuses existing condition artifacts rather than overwriting/relabeling them. Disables client-process CUDA-memory reporting for remote vLLM execution. Existing HMM provenance checks now require the new prompt identifier through the shared constant. |
| `ctrlg-alfworld/src/ctrlg_alfworld/distillation.py` | Rejects old or mixed prompt formats while reading raw samples, before eligibility/selection filtering. Also rejects old or mixed format markers in observable episode histories used to construct contextual datasets. |
| `ctrlg-alfworld/src/ctrlg_alfworld/hmm_context.py` | Documentation-only clarification that explicit HMM evidence is independent of LLM history serialization. HMM JSON serialization, context window/budget behavior, deduplication, truncation, and target boundaries were not changed. |
| `ctrlg-alfworld/src/ctrlg_alfworld/provenance.py` | Records installed vLLM and OpenAI SDK versions in runtime metadata; absent packages are represented as unavailable. Updated the return annotation accordingly. |
| `ctrlg-alfworld/src/ctrlg_alfworld/telemetry.py` | Added per-phase aggregation for logical input tokens, cached tokens, uncached/prefill tokens, generated tokens, and request latency. Includes availability counts and unavailable/skipped turns. Incomplete or absent measurements produce `null` totals rather than fabricated zeros or complete-looking partial totals. |
| `ctrlg-alfworld/scripts/summarize_results.py` | Requires new-format episode traces, compares backend and sampling-default provenance, checks vLLM runtime/cache compatibility across conditions, retains phase telemetry from traces, and includes phase aggregates in reports. Existing prompt-token and generation/latency metric meanings are retained. |

Old collection/checkpoint/evaluation files were not converted or relabeled.
Fresh rollout collection, dataset construction, and HMM training are required
for the new format. The HMM sequence/context format identifiers remain unchanged
because their explicit observable-context and target serialization was retained.

### Dependencies, serving, and Slurm launchers

| File | Change |
|---|---|
| `ctrlg-alfworld/pyproject.toml` | Replaced the old minimum vLLM dependency with `vllm==0.17.1`, `transformers>=4.56,<5`, and `openai>=2.0,<2.25` in the vLLM extra, following the pinned release's official dependency constraints. |
| `ctrlg-alfworld/scripts/serve_vllm.py` | Added a controlled Linux/CUDA server launcher. Checks installed cache, sampling-parameter, request-extension, and worker-processor APIs; checks new-format HMM metadata; reserves guidance memory; and writes a runtime/configuration manifest. Starts the V1 worker processor with automatic prefix caching, hybrid `align` mode, explicit server sampling defaults, usage details, TP=1, and synchronous scheduling. Supports an explicitly cache-disabled benchmark control. |
| `ctrlg-alfworld/slurm/start_vllm.sh` | Added the shared server startup/health-check/cleanup helper, manifest path and port setup, HMM forwarding, and configurable memory/context/concurrency settings. Rejects non-unit evaluation beam size. |
| `ctrlg-alfworld/slurm/collect_hmm_samples.sh` | Uses the shared pinned-server helper and passes its manifest to vLLM collection. Removed the previous independent `vllm serve` invocation and served-name alias path. |
| `ctrlg-alfworld/slurm/alfworld_eval.sh` | Starts the shared vLLM server for a single condition, forwards the HMM only for Ctrl-G, and passes explicit vLLM URL/manifest arguments to evaluation. |
| `ctrlg-alfworld/slurm/eval_grid.sh` | Applies the same server setup to all grid arms, including prompt-only and mask-only controls, with the correct HMM per guided arm. |
| `ctrlg-alfworld/slurm/train_hmm.sh` | Validates the dataset's new prompt-format provenance before initializing/resuming training and copying metadata into the HMM run. |

### Cache benchmark and documentation

| File | Change |
|---|---|
| `ctrlg-alfworld/scripts/benchmark_prefix_cache.py` | Added preparation and replay of a fixed three-step, three-phase prompt fixture. Cache-on/off measurements send identical saved token IDs and fixed executed trajectories. Synthetic feedback crosses hybrid checkpoint boundaries; measured requests decode one token by default to isolate prefill timing. Records fixture identity, per-request token/cache/latency data, visible-GPU memory snapshots, and phase totals. Can require observed reuse beyond the current canonical prefix and beyond initial history. |
| `ctrlg-alfworld/slurm/benchmark_prefix_cache.sh` | Added a bounded one-hour cluster job that prepares the fixture, restarts fresh cache-on and cache-off servers, requires reuse in the enabled run, checks identical fixture/logical-input identities, and writes a comparison report plus raw records and server logs. |
| `ctrlg-alfworld/README.md` | Updated prompt-format, history, thinking-off, artifact compatibility, and evaluation instructions; linked the detailed migration guide and supplied manifest-aware commands. |
| `ctrlg-alfworld/docs/vllm_migration.md` | Documents the architecture, dependencies, Slurm smoke commands, memory and cache configuration, telemetry, benchmark procedure and runtime limits. |

### Tests

| File | Change |
|---|---|
| `ctrlg-alfworld/tests/test_vllm_migration.py` | Added canonical growth/reset and retry-isolation coverage; real Qwen3/Qwen3.5 prefix checks in both thinking modes; all three vLLM routes and guidance activation; exact phase IDs and null telemetry; DFA wire round trips and reachability; action/state HMM score comparisons including generic-action lookahead; independent request caches with shared immutable tables; slot movement/reuse/preemption; old/mixed/ineligible artifact rejection; Slurm resume portability; memory/budget/scheduler validation; startup capability/cache checks; real SDK HTTP transport and usage parsing; generation-config fallback and sampling-default precedence; and benchmark aggregation checks. |
| `ctrlg-alfworld/tests/test_agent_loop.py` | Made the fake tokenizer honor `add_generation_prompt` and updated thinking-off assertions to require the unchanged raw skills plus an explicit no-thought instruction. |
| `ctrlg-alfworld/tests/test_context_hmm.py` | Updated sample/history fixtures with the new prompt-format markers while retaining the existing context/censoring/dataset tests. |
| `ctrlg-alfworld/tests/test_distillation.py` | Updated the distillation fixture's prompt identifier. |
| `ctrlg-alfworld/tests/test_eval_routing.py` | Updated checkpoint provenance fixtures, explicitly selected HF for the existing mocked-HF CLI tests, and removed prior temporary result files between cases to comply with overwrite refusal. |
| `ctrlg-alfworld/tests/test_hmm_sparse_scoring.py` | Warmed CUDA/BLAS initialization before the existing lookahead-cache peak-memory measurement. Kept the original tight cache-allocation threshold. |
| `ctrlg-alfworld/tests/test_prompts.py` | Replaced old template-text expectations with new serialization expectations and checked raw-skill preservation in thinking-off mode. |
| `ctrlg-alfworld/tests/test_summarize_results.py` | Updated prompt-format, backend/sampling metadata, and episode-marker fixtures for the new summary compatibility checks. |
| `ctrlg-alfworld/tests/test_unmasked_collection_integration.py` | Updated fake chat-template behavior and asserted that retries share one prompt and later prompts contain only the executed action/feedback, excluding rejected action, generated state, and thought content. |

The final implementation validation result remains **276 passed tests and
253 passed subtests**. Documentation-only follow-up checks verify this inventory
against the commit and check Markdown whitespace; no model benchmark result is
being added by this change log.

### Local-only work and remaining cluster checks

The following local testing changes are outside the implementation commit:

- Installed `pytest`, `interegular==0.3.3`, OpenAI SDK 3.66.0, and their required
  dependency packages in the existing WSL `.venv` for the initial test runs.
- Created the ignored `.venv-vllm-api-check` environment and installed
  Transformers 4.57.6, OpenAI SDK 2.24.0, Hugging Face Hub 0.36.2, and their
  dependencies for the server-compatible checks. The validation runner explicitly
  included the existing `.venv` site-packages to reuse Torch 2.13.0+cu130; this
  mini-test environment is not an installed vLLM/Torch 2.10 server environment.
- Downloaded Qwen3.5 tokenizer/configuration assets into the ignored
  `models/Qwen3.5-tokenizer-smoke` and `models/Qwen3.5-tokenizer-vllm-api`
  directories. The Qwen3-0.6B smoke assets used by the tests already existed.
  Normal pip/Hugging Face download caches were also populated.
- Created temporary `.migration_*.py` validation/editing helpers and removed
  them after implementation. The ignored test environment/tokenizer assets remain
  available locally; they are not included in Git.

No vLLM CUDA wheel was installed locally, no target model weights or newly
trained HMM were produced, and no Slurm job or full ALFWorld evaluation was run.
Actual hybrid-cache hits across phases/steps, cache-on/off latency, target GPU
memory, and post-migration task success remain cluster integration checks, as
listed in the validation report and runnable commands above.

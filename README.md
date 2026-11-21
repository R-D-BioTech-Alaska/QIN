# QIN — Quantum Inference Network

QIN is R&D BioTech Alaska's original **local memory-inference engine**. It
executes the selected model with explicitly managed **SSD, RAM and VRAM**,
keeps useful packed weights resident between tokens and requests, and exposes
local chat and an OpenAI-compatible API. The runtime, memory manager and
decoder are editable QIN source. The [project goal](docs/PROJECT_GOAL.md)
defines this working path and the evidence required to validate it.

## Verified memory-inference checkpoint

Bounded prompt prefill now reuses each packed weight window across multiple
prompt tokens. On the Windows RTX 4080 workstation, the matched warm
29-token chat prompt improved from **54.162 to 22.883 seconds for prefill
(2.37×)** and **59.966 to 28.809 seconds total**. Both runs answered `323`
with identical token IDs, complete final-logit hashes and all 64 layers'
saved-state hashes. They used the same 24 GiB host, 6 GiB GPU and 12 GiB
pinned-subset limits, with no prompt-prefix shortcut.

The checkpoint passed 15 native-model qualification gates and 18 live-service
acceptance gates. Separate Windows runs passed **19 CUDA kernel/batch tests**
and **115 CPU compatibility tests**, with no failures or skips in those
selections. These are distinct checks with overlapping coverage, not a new
summed full-suite count. The cold live chat separately measured **45.303
seconds to first token and 51.115 seconds total** while filling QIN's caches.

The SubBit/Tripair adapter also completed **12 shadow evaluations** inside
batched native inference with exact outputs and **zero learned replacements**.
Its saved candidate still fails held-out fidelity. The optional rectangular
operator is tested but untrained. English eight-token reference generation
remains verified; Arabic independent-reference parity still diverges at the
sixth token.

See [the prompt-memory execution report](docs/PROMPT_MEMORY_VERIFICATION_20261121.md)
for workload definitions, memory measurements and the four new receipts.
The earlier matched eight-token warm improvement of **17.70 to 9.28 seconds
(1.91×)** remains documented in
[the preceding execution report](docs/MEMORY_ENGINE_VERIFICATION_20261121.md),
along with its numerical controls and learned-operator results.

## Open QIN

On the owner's workstation, run:

```powershell
& "N:\QIN\scripts\START_QIN.cmd"
```

Then use **http://127.0.0.1:8261**. The launcher uses the existing Python 3.11
environment, starts native CUDA inference and opens the browser. Keep its
console open while chatting. The interface includes conversation history,
response length, Stop, and observed memory and timing information.

If the server is already running, open the same address. A second server
cannot use the same port.

The equivalent command, with configurable weight-cache budgets, is:

```powershell
cd N:\QIN
py -3.11 -m qin.server --port 8261 --device cuda --host-budget-gib 24 --gpu-budget-gib 6 --pinned-host-gib 12 --open-browser
```

The launcher allows up to **24 GiB of packed host weights** and **6 GiB of
packed GPU weights**. It enables a **12 GiB maximum pinned subset inside the
host budget** for weights that stream to the GPU. The pinned subset does not
increase the 24 GiB total host limit. Direct server invocations leave pinning
off unless `--pinned-host-gib` is supplied; `QINRuntime` exposes the same
optional limit as `pinned_host_budget_gib` and also defaults to zero.

The CLI and server select prompt chunks of **8 on CUDA** and **1 on CPU**
in their runtime construction; they expose no command-line override. Direct
`QINRuntime` construction accepts the `prefill_chunk_size` keyword in the
range **1–16**, with a default of **1** on either device. A value of 1 selects
the original serial prefill; 8 is the full-model CUDA setting verified here.
Generated tokens still decode one at a time.

These are admission limits; actual residency is reported in status. Recurrent
state, attention KV state, activations, the 256 MiB decode workspace and
framework allocations are additional. Device-wide GPU headroom is verified
through NVML before cache admission and at runtime execution boundaries.

## Selected model and source weights

| Item | Current selection |
| --- | --- |
| Model ID | `huihui_ai/Qwen3.8-abliterated:27b` |
| GGUF architecture | `qwen35` |
| Main decoder | 64 layers: 48 Gated DeltaNet and 16 full-attention layers |
| Checkpoint format | GGUF with the original mixed Q4_K/Q6_K weight representation |
| Staged checkpoint directory | `B:\QELM-Training\Brain\QIN_MODEL_STAGING\Qwen38Abliterated` |
| Current application | Local text chat and text completions |

QIN reads the already staged, SHA-256-verified checkpoint. The original model
installation and staged GGUF files remain immutable. No model download,
repacking or checkpoint rewrite is part of normal startup. The selected
checkpoint identity is recorded in
[`qin/qwen35_checkpoint.py`](qin/qwen35_checkpoint.py).

The installed model's tokenizer and chat template feed QIN's native decoder.
Ollama is used by separate comparison tools as an independent reference; the
QIN chat/API generation path executes locally through QIN and has no Ollama
inference fallback. Vision input and auxiliary MTP prediction are outside the
current text application.

## How memory inference works

One [`WeightMemory`](qin/weight_memory.py) instance serves the complete
decoder session, including projections, normalization weights, convolution
weights, embedding rows and the output head.

| Memory tier | Responsibility |
| --- | --- |
| SSD source | Map the original GGUF read-only and fetch required packed spans. |
| RAM cache | Retain admitted packed tensors within the host budget and free-memory reserve. |
| VRAM cache | Retain an admitted packed hot set within the GPU budget and free-memory reserve. |
| Bounded workspace | Stage and execute nonresident weights without expanding the complete model into floating-point matrices. |

Fixed cache admission preserves resident tensors while misses use bounded
workspace. An undersized cache does not continually evict its whole hot set
while traversing this dense hybrid model. QIN's CUDA packed-matrix kernels
and its native PyTorch path both use the same original checkpoint values;
backend selection is reported by `weight_memory.kernel_backend` in live
status. A native backend choice never redirects generation to another server.

During bounded prompt prefill, independent projections share the same packed
weight window across the chunk. The recurrent updates and attention KV
updates still follow token order, using the original per-vector arithmetic.
This reduces repeated weight transfers while preserving causal sequence
state. The shared provider also audits every eligible prompt row when a
SubBit/Tripair candidate runs in shadow mode.

The **weight cache persists for the lifetime of the server process**, across
tokens and across requests. A matching processed prompt prefix can also
reuse recurrent and attention state. An unrelated prompt resets sequence
state while retaining the shared weight cache. Restarting the process starts
a new in-memory cache; it does not modify the checkpoint.

The browser retains conversation text locally. The server retains one active
sequence and accepts one generation at a time. Chat history is included in
each chat request so the model has the conversation context.

### Observe the running engine

```powershell
Invoke-RestMethod http://127.0.0.1:8261/api/status | ConvertTo-Json -Depth 8
```

Live status identifies `engine: qin_native`, the selected model, readiness,
current activity, `prefill_chunk_size`, resident weight bytes, configured
budgets, cache counters and the last generation's measurements. Completion
results include prompt and output token counts, time to first token, prefill
time, decode timing, prefix reuse and memory-counter deltas.

`source_fetch_bytes` measures copies from the file mapping. It is not a
physical-SSD traffic measurement: the operating system may satisfy those
copies from its own file cache. Resident packed-weight counters also differ
from total process RAM or total CUDA allocation.

## Local API

Use **`http://127.0.0.1:8261/v1`** as the API base URL and either the exact
selected model ID or the local alias **`qin`**. No API key is required by the
local server. It binds only to `127.0.0.1`.

| Route | Purpose |
| --- | --- |
| `GET /` | Browser chat interface |
| `GET /health` | Application health and activity |
| `GET /api/status` | Native runtime, memory and generation measurements |
| `GET /v1/models` | Selected model identity |
| `POST /v1/chat/completions` | Chat messages with the checkpoint's chat template |
| `POST /v1/completions` | Raw text prompt completion |
| `POST /api/cancel` | Request cancellation of the active generation |

Example chat request:

```powershell
$body = @{
    model = "qin"
    messages = @(
        @{ role = "user"; content = "What is 17 multiplied by 19? Answer with the integer only." }
    )
    max_tokens = 32
    temperature = 0
    stream = $false
} | ConvertTo-Json -Depth 6

$reply = Invoke-RestMethod `
    -Uri http://127.0.0.1:8261/v1/chat/completions `
    -Method Post -ContentType "application/json; charset=utf-8" -Body $body
$reply.choices[0].message.content
$reply.qin_metrics
```

Set `stream` to `true` for UTF-8 server-sent events. Chat streams contain
OpenAI-style role/content deltas, a final completion event with usage and
`qin_metrics`, and `data: [DONE]`. For raw completions, supply `prompt` in
place of `messages` and use `/v1/completions`.

The implemented API supports text messages with `system`, `user` and
`assistant` roles, one completion per request, and temperature from 0 to 2.
Temperature 0 selects greedy decoding. The default output limit is 64
tokens; each request may ask for 1–256 tokens. Prompt plus requested output
must fit the current **2,048-token runtime context limit**. Requests are also
bounded to 64 KiB of JSON, 64 messages and 32,768 prompt characters.
Unsupported tool calls, custom stop strings and other unimplemented sampling
options return an explicit request error. A concurrent generation receives
HTTP 409. Stop or a disconnected client signals cancellation at the next
safe runtime boundary.

## Running as a local background process

The launcher above runs in its console. The optional local process manager
starts the same server with the current Python 3.11 interpreter and records
startup details:

```powershell
cd N:\QIN
py -3.11 .\scripts\manage_server.py start --port 8261 --pinned-host-gib 12
py -3.11 .\scripts\manage_server.py status --port 8261
```

Run `status` after the start command has exited to confirm the live process
remains available. The manager reuses an existing healthy QIN listener and
leaves an unrecognized listener untouched. Startup logs append to
`N:\QIN\runtime\server.log`; process metadata is recorded in
`N:\QIN\runtime\server_info.json`. A metadata file alone does not establish
that a server is still running.

For a single terminal generation:

```powershell
cd N:\QIN
py -3.11 -m qin generate --chat --prompt "What is 17 multiplied by 19? Answer with the integer only." --max-tokens 32
```

Each terminal invocation creates its own runtime. Use the server when you
want the model's in-memory weight cache to survive between requests.

## Source and validation

| Source | Responsibility |
| --- | --- |
| [`qin/weight_memory.py`](qin/weight_memory.py) | Shared source-bound SSD/RAM/VRAM weight provider |
| [`qin/gguf_cuda.py`](qin/gguf_cuda.py) | Native fused packed Q4_K/Q6_K CUDA matrix-vector kernels |
| [`qin/gguf_torch.py`](qin/gguf_torch.py) | Native packed-weight decoding and numerical reference path |
| [`qin/qwen35_text_decoder.py`](qin/qwen35_text_decoder.py) | Selected model's main decoder stack and recurrent/attention state |
| [`qin/gguf_tokenizer.py`](qin/gguf_tokenizer.py) | GGUF tokenizer and checkpoint chat template |
| [`qin/runtime.py`](qin/runtime.py) | Persistent inference session and token-generation loop |
| [`qin/server.py`](qin/server.py), [`qin/webui.html`](qin/webui.html) | Local API, streaming and browser chat |

Use the existing CUDA-enabled Python 3.11 environment on the workstation.
For development, the project extras declare the native runtime and test
dependencies:

```powershell
cd N:\QIN
py -3.11 -m pip install -e ".[native,test]"
py -3.11 -m pytest -q
```

Component tests cover packed decoding, memory admission and reuse, decoder
math, tokenizer behavior, runtime state and HTTP streaming/cancellation.
Real-model verification lives in `benchmarks/verify_memory_inference.py` and
`benchmarks/verify_live_memory_server.py`; their JSON receipts separate model
outputs, reference comparisons and observed memory/timing. A passing route
test or isolated token match does not establish complete language-quality
equivalence. Performance claims must identify their actual workload,
backend, cold/warm state and measured result.

## SubBit and Tripair research

QIN retains its SubBit structured operators, recursive addressing, lexical
encoding, Tripair control and bounded admission experiments. They remain
part of the project's research direction. The modules include
`qin/subbit.py`, `qin/recursive_subbit.py`, `qin/lexical_subbit.py`,
`qin/tripair.py`, `qin/structured_moe.py` and `qin/admission.py`.

The optional [`qin/learned_projection.py`](qin/learned_projection.py) adapter
now connects trained structured banks to the same memory-provider interface.
`benchmarks/distill_learned_projection.py` trains against a complete real
5120-input, 48-output model projection, with coherent and classical routing
controls. Source identity, stored bytes, held-out errors and model-level
quality gates govern admission. The completed candidate runs in shadow mode;
its current bank outputs fail fidelity, so exact pretrained inference remains
authoritative. [Training and shadow evidence](docs/MEMORY_ENGINE_VERIFICATION_20261121.md#learned-subbittripair-integration)

The optional [rectangular SubBit operator](docs/RECTANGULAR_SUBBIT_CAPABILITY.md)
now supports an exact 5120-input, 48-output layout without square padding.
Its CPU numerical, gradient and compatibility tests passed. It has not been
trained or admitted as a replacement. The saved square artifact and its
quality gates remain unchanged.

A compact operator can address a very large set of virtual coefficients.
That count is distinct from independently stored or trained parameters and
does not establish trained trillion-parameter language capacity. Applying a
structured representation or Tripair control to the selected model requires
measured fidelity and task-quality evidence for that specific change.
Ordinary memory-cache improvements do not establish a SubBit or Tripair
language-quality benefit. The current native path preserves the selected
pretrained checkpoint's weights.

Earlier Qwen3-Coder MoE experiments and dated reports remain historical
component evidence. The selected `qwen35` dense hybrid model determines the
current decoder and memory behavior. QIN is the writable project; Brain and
QSA remain read-only architectural references. Pretrained model files are
not included in GitHub.


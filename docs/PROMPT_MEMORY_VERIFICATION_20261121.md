# Bounded prompt-memory verification — 2026-11-21

## Verified outcome

QIN's existing memory-inference engine now reuses a packed projection window
across a bounded chunk of prompt tokens. The Windows RTX 4080 workstation
completed the native-model qualification and live chat/API acceptance using
the installed `huihui_ai/Qwen3.8-abliterated:27b` checkpoint. The matched warm
chat prefill improved **2.37×** while preserving token IDs, complete final
logits and every layer's saved state. This report records local execution
evidence; publication status is tracked separately.

The earlier **1.91×** warm eight-token memory improvement remains a separate
checkpoint in [the preceding execution report](MEMORY_ENGINE_VERIFICATION_20261121.md).
Its workload and timings are not combined with the prompt measurements below.

## Execution and configuration

The shared weight provider accepts 1–16 activation rows and stages each
packed window once for those rows. Each row uses the original matrix-vector
arithmetic. The decoder batches independent projections while preserving
per-token normalization, nonlinear operations, recurrent updates and causal
attention KV insertion. It does not materialize a dense copy of the model.
Generated tokens continue through the single-token path.

| Entry point | Prompt chunk | Selection |
| --- | ---: | --- |
| `QINRuntime` construction, either device | Default 1 | `prefill_chunk_size` keyword |
| CUDA CLI or server | 8 | Selected in application source |
| CPU CLI or server | 1 | Selected in application source |

The runtime keyword accepts 1–16; the CLI and server expose no command-line
override. The full-model comparison qualified chunk size 8 against serial
size 1. Live `/api/status` reports the selected value.
Cancellation checks at safe layer boundaries discard a partially processed
prefill state while retaining the packed weight cache.

## Matched warm measurements

The [native qualification receipt](../benchmarks/results/qin_prompt_batch_qualification_20261121_r1.json)
contains paired runs within one initialized runtime. Both pairs had warm QIN
weight caches, identical prompts and sampling, and zero reused prefix tokens.
The chat request was “What is 17 multiplied by 19? Answer with the integer
only.” Its template produced 29 prompt tokens. Both runs returned `323` and
stopped after four completion IDs, including the stop token; eight was the
requested maximum, not the number generated.

| Workload and measure | Serial chunk 1 | Batched chunk 8 |
| --- | ---: | ---: |
| Chat prefill | 54.162 s | 22.883 s |
| Chat synchronized total wall time | 59.966 s | 28.809 s |
| Chat host-to-device bytes | 270,918,481,920 | 62,522,753,920 |
| Chat source-fetch bytes | 92,160 | 92,160 |
| English prefill, 5 prompt tokens | 9.546 s | 4.503 s |
| English synchronized total, 8 output tokens | 23.203 s | 18.028 s |
| English host-to-device bytes | 108,373,699,840 | 75,030,383,360 |

These are individual matched measurements. Chat prefill improved
2.3669×; its host-to-device transfer count fell to 23.078% of the serial count.
The batched chat performed 1,984 projection-batch calls. The source-fetch
counts in the warm runs cover embedding rows only. They count copies from
the file mapping, not measured physical SSD traffic.

The English prompt was `The capital of Alaska is`; both runs produced
` Juneau, which is located on the` with the eight historically verified token
IDs. Within each pair, processed-token sequences, generated IDs, complete
final-logit hashes, and all 64 layers' recurrent/convolution/KV state hashes
matched exactly. Final sequence positions were 12 for English and 32 for
chat. This establishes equivalence for these workloads, not general
language-quality equivalence.

All **15 native qualification gates passed**: English and chat equivalence,
historical English IDs/logits, correct arithmetic, shadow equivalence and
coverage, cache/workspace limits, valid memory observations, embedding-only
warm fetches, absence of prefix shortcuts, actual batching, reduced chat
transfers, improved prefill, and cancellation-state disposal. The isolated
prefill-cancellation control stopped after layer 0 in 0.136 seconds, produced
no tokens and discarded the partial sequence state.

## Memory and source preservation

The native comparison and live service used a **24 GiB host cache**, **6 GiB
GPU cache**, **12 GiB pinned subset within the host limit**, and **256 MiB
workspace limit**. Pinning does not add another 12 GiB to the host allowance.
The following packed residency was retained across the warm native cases:

| Packed memory | Observed resident bytes |
| --- | ---: |
| Host weights | 15,821,244,416 |
| GPU weights | 6,442,450,816 |
| Pinned host subset | 9,378,793,600 |

The shadow candidate additionally reserved 6,008 host bytes for its 1,502
stored FP32 scalars. The peak decode-workspace estimate was 268,433,808 bytes,
below the 268,435,456-byte limit. No pinned-allocation failures or host
low-memory rejections were recorded. The backend was
`qin_nvrtc_packed_q4k_q6k_fp32`, with device-wide NVML observations under WDDM.
Across the qualification cases, the largest sampled global GPU usage was
9,659,514,880 bytes and process RSS was 37,384,761,344 bytes. Packed-cache
budgets do not include all mapped pages, recurrent/KV state, activations and
framework allocations; the observed totals are reported separately.

The checkpoint's size, modification timestamp, device and inode matched
before and after the native comparison. Its previously verified digest is
`6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6`;
this run did not recompute the full checkpoint SHA-256. No Ollama inference,
weight rewrite or model download was used. “Cold” in these receipts means
empty QIN caches; the operating system's file cache was not flushed.

## Separate live-service acceptance

The [live acceptance receipt](../benchmarks/results/qin_live_prompt_batch_service_acceptance_20261121.json)
records the server at `127.0.0.1:8261`, reporting `qin_native`, CUDA and
`prefill_chunk_size: 8`. Its first chat started with zero resident QIN weight
bytes. It returned `323` with a complete SSE stream and measured **45.303
seconds to first token**, **45.297 seconds of prefill** and **51.115 seconds
of runtime total**. Client-observed first text and complete-request wall time
were 45.419 and 51.231 seconds. Server initialization was measured separately.
These cold-cache values are not the matched warm comparison above.

All **18 live acceptance gates passed**. The checks covered the served UI,
model identity, reference-matching arithmetic chat and completed streaming,
raw completion and prefix reuse, persistent packed weights and monotonic
counters, embedding-only warm source fetches, checkpoint identity, actual
pinned residency, cache/workspace limits, physical memory accounting and
cancellation followed by an idle server. The continuation reused five prompt
tokens and returned `au` after the preceding ` June`. A separate cancellation
request curtailed generation after the first visible text; the stream closed
2.019 seconds after cancellation, and the service returned to idle with its
packed cache intact.

## Test scope and learned-operator limits

| Execution | Result | Scope |
| --- | --- | --- |
| [CUDA gate](../benchmarks/results/qin_prefill_cuda_gate_20261121.json) | 19 passed, 0 failed/errors/skipped | Windows Python 3.11; 4 CPU backend/cache contract tests, 11 original CUDA tests and 4 CUDA batch-transfer tests; synthetic GGUF fixtures |
| [Rectangular/compatibility R2](../benchmarks/results/qin_rectangular_subbit_verification_20261121_r2.json) | 115 passed, 0 failed/errors/skipped | Windows Python 3.11; selected CPU numerical, gradient, legacy compatibility, runtime-option and server tests; no model generation or training |
| Native qualification | 15/15 gates | Actual installed model on CUDA; paired serial/batched runs, shadow audit and prefill cancellation |
| Live acceptance | 18/18 gates | Actual local CUDA service, HTTP/SSE, prefix reuse and cancellation |

These selections overlap and are not summed into a full-suite test count.
The rectangular R1 run had three stale CLI assertions after application
startup began passing the `prefill_chunk_size` runtime keyword; the
expectations were corrected and the R2 selection
passed. This report does not substitute those local results for a Linux CI
result or a publication check.

The English shadow run audited **12 native executions**: five prompt rows
and seven subsequently processed output tokens. The trained square
SubBit/Tripair candidate recorded 12 shadow calls, zero replacements, zero
candidate errors and unchanged exact output/state. Its maximum relative
error remained 1.29347 and maximum absolute error 6.73007; activation and
model qualification were both false. Successful integration and preserved
outputs therefore establish execution of the audit path, not learned
replacement quality or acceleration.

The [rectangular SubBit capability](RECTANGULAR_SUBBIT_CAPABILITY.md) provides
an optional exact 5120-by-48 representation whose numerical and gradient
tests now pass. It remains untrained. The existing square artifact and its
quality gates were preserved. A declared bounded fitting experiment with
held-out evaluation and coherent/classical controls remains the next
learned-operator task.

English reference evidence remains valid for the tested eight-token workload.
Arabic independent-reference parity remains unresolved at generated token 6;
the earlier Q8-activation and FP16-KV controls did not justify changing
production arithmetic. This prompt-memory run made no new Arabic parity
claim and admitted no learned replacements.

## Receipt integrity

The original raw JSON files preserve full integer metadata. The authoritative
N-drive/Git receipt bytes have these SHA-256 values; line-ending-normalized
working copies have different file hashes:

| Receipt | SHA-256 |
| --- | --- |
| `qin_prefill_cuda_gate_20261121.json` | `f238bfdf6eeca5b33278f0089f78115042dc97eac7ca9b0d201a1f8946ec51b4` |
| `qin_prompt_batch_qualification_20261121_r1.json` | `237ffa131247b1dea29d8a84c819fff663b8823a3dfeca54883debffa1ddc102` |
| `qin_rectangular_subbit_verification_20261121_r2.json` | `c1156b6e739a6b9a6f8c43d8b5ac1115f7d597908b85a922979c4a1fc589e834` |
| `qin_live_prompt_batch_service_acceptance_20261121.json` | `d679fe5fd644fe80952af33c73ef646a5ef8ea6e7c2ccafe1c5ca611cfce61d3` |

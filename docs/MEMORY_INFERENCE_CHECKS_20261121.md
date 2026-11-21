# QIN memory-inference checks — 2026-11-21

## Executed outcome

The original native QIN memory-inference service is running on the owner's
workstation at **http://127.0.0.1:8261**. An actual browser request returned
**323**, completed normally, re-enabled its controls, and left the same
source-bound SSD/RAM/VRAM provider ready for another request. A separate API
acceptance run passed all 18 gates, including streaming, persistent packed
weights, prompt-prefix reuse, cancellation, and bounded memory.

The new independent **CPU-placement reference agrees with all eight Arabic
selected-token byte arrays** from the preserved native run. The current
CUDA API separately reproduces the same complete eight-token text. The
earlier reference with GPU residency still differs at token six. This
changes the diagnosis: the result is sensitive to the independent reference's
execution placement/backend. It does not justify changing QIN's FP32 math.

This continuation added diagnostic drivers, tests, receipts, and current
documentation. It did not change the already qualified production kernels,
decoder, memory provider, or pretrained checkpoint. The shared packed-window
and batch-launch changes already published in
[`b8f024a`](https://github.com/R-D-BioTech-Alaska/QIN/commit/b8f024a0e7e2794e4079c8de60523210976b037f)
remain the serving implementation. The
[project contract](PROJECT_GOAL.md) remains authoritative and unchanged.

## Live service and browser acceptance

The API acceptance ran before the isolated CPU reference. After that reference
unloaded its owned model, QIN was restored once. An interrupted restoration
response was recovered by reading the existing process record and listener;
no duplicate server was started. The browser verification then exercised that
restored service from a new, initially empty chat tab without clearing any
existing conversation.

| Observation | Executed result |
| --- | --- |
| Browser prompt | `What is 17 multiplied by 19? Answer with the integer only.` |
| Visible response | `323` |
| Browser controls | Completed, ready, message input and Send re-enabled |
| Request usage | 29 prompt tokens, 4 completion tokens; normal stop |
| UI elapsed display | 50.6 s |
| Runtime elapsed for browser request | 50.398591 s |
| Runtime prefill / first token | 44.537159 s / 44.545048 s |
| Decode rate shown / runtime | 0.51 / 0.511892 token/s |
| Verified server process | PID 56228; creation time 1795258188.3914044 |
| Independent process/status observation | 2026-11-21 10:55:59 UTC; healthy, ready, idle |
| Packed host / GPU residency | 15,821,244,416 / 6,442,450,816 bytes |
| Pinned subset within host residency | 9,378,793,600 bytes |
| Host / GPU / pinned admission limits | 24 / 6 / 12 GiB |
| Peak explicit decode-workspace estimate | 268,433,808 bytes within 268,435,456-byte limit |
| Runtime configuration | Native CUDA; eight-token prompt chunks; context limit 2048 |

The browser result has 15 recorded checks and a screenshot; it is a real UI
observation in addition to the earlier HTTP delivery check. The 50.6 s display
is the UI's client-side elapsed timer, from request submission to receipt of
the final completion event; no separate observer stopwatch measurement was
taken. Its 0.51 token/s value is server-reported decode throughput, not
prompt-inclusive throughput.

[Browser receipt](../benchmarks/results/qin_browser_chat_acceptance_20261121_r1.json)

![QIN completed the live chat and retained its memory caches.](assets/qin_chat_verified_20261121.jpg)

The separate API run measured client-visible first text at **45.131238 s**
and total client wall time at **51.149541 s** from empty QIN caches. Its warm
five-token English prefix took 4.077747 s. The continuation reused all five
prefix tokens and took 1.956931 s. Cancellation closed the stream 1.952296 s
after cancellation was requested and left the service idle. These are
distinct requests from the browser run, not another matched speedup claim.

Initialization of the restored service took 16.469413 s and is separate from
generation timing. Cold QIN caches do not imply a flushed operating-system
file cache. The source-fetch counter measures copies from the read-only file
mapping; it is not physical SSD traffic. Packed residency is not total process
RAM or total CUDA allocation. Physical GPU headroom continues to use
device-wide NVML observations.

[18-gate API receipt](../benchmarks/results/qin_live_postdiagnostic_service_acceptance_20261121_r1.json)


## Arabic reference evidence: eight-token CPU agreement

The explicit CPU-placement reference completed on **2026-11-21 at
10:48:20 UTC**. For the unchanged raw prompt ` المط`, **all eight selected
token-byte arrays agree with the preserved native QIN run**. A separate
capture of the current QIN CUDA API also reproduced that run's **complete
eight-token UTF-8 output**, with one prompt token, no reused prefix, and no
Ollama inference. The API capture passed all 12 of its acceptance gates.

These are distinct observations: the CPU reference supplies selected-token
byte arrays; the current QIN API supplies complete response text and token
counts, **not raw token IDs or per-token byte arrays**. Its receipt's
`baseline_token_ids` are historical IDs, not newly observed API IDs. The
native byte comparison uses the prior six-token byte audit, the repeated
seventh token ID, and the remaining eighth-token byte span in the complete
saved native output.

### Controlled placement and sixth-token result

The reference used installed Ollama **0.40.14** and the same selected model,
checkpoint identity, prompt, greedy sampler, non-speculative setting, and
top-20 probability request as the preserved reference. Only
`options.num_gpu: 0` and `keep_alive: "20s"` were added/changed. The observed
loaded model had the expected digest, **integer `size_vram: 0`**, and context
length 2048. Its verified `llama-server.exe` process also reported
**`gpu_layers: "0"`**. The owned reference model was explicitly unloaded and
its subsequent absence confirmed.

The CPU and earlier reference outputs agree through the first five generated
tokens and diverge at token 6. Define the sixth-token margin as the score of
`ٌ` minus the score of ` الكتاب` (including its leading space). These byte
strings map to GGUF IDs 154876 and 182191, respectively; the reference API
does not directly return raw IDs. Log-probability differences and logit
differences express the same pairwise margin.

| Execution | Sixth-token margin | Selected sixth token |
| --- | ---: | --- |
| Explicit CPU reference, new capture | −0.0785439014 | ` الكتاب` |
| Earlier reference with observed GPU residency | +0.0224759579 | `ٌ` |
| Preserved native QIN FP32 diagnostic | −0.1103897095 | ` الكتاب` |

All three margin comparisons use the same preceding five generated tokens.
The CPU-versus-earlier-reference probability comparison stops at position 6;
later positions have different generated histories. The native margin is
from the preserved diagnostic, not a new logit measurement from the live API.

### Interpretation and engineering decision

This establishes **reference execution-placement/backend sensitivity on this
specific prompt**, together with an eight-token behavioral match between the
explicit CPU reference and preserved native QIN. The earlier GPU-resident
reference disagreement remains part of the record. It no longer supports
treating that particular sixth-token choice, by itself, as proof of a native
QIN decoder defect.

**Preserve the current FP32 arithmetic.** The control changed reference
placement and left QIN's production math unchanged. It does not identify an
individual numerical kernel or establish equal logits, layer activations,
recurrent/KV state, or general Arabic language quality. The differing margins
show that matching selected tokens is not numerical equivalence. No new
precision adjustment or architectural change follows from this result.

The receipts record unchanged source/evidence hashes and checkpoint stat
identity. The previously verified model remained unmodified; these captures
did not recompute the full checkpoint SHA-256.

### Authoritative receipts

Both files are under `N:\QIN\benchmarks\results`. The following SHA-256
values identify the original raw bytes, read through BrainBridge and
reconstructed locally without line-ending normalization:

| Receipt | SHA-256 |
| --- | --- |
| `qin_cpu_arabic_reference_20261121_r1.json` | `6f081ebcc95323aae0244b8766fa21e66b9162fa97ed9f0b344b594e01b3e99c` |
| `qin_current_arabic_api_baseline_20261121_r1.json` | `aade62f20da21667c1da63d0e85a44287901e72ca1d74c294bd1fa27fdd755a2` |

## Request-thread latency: tested explanation

The controlled run did **not support a request-thread explanation for the earlier latency difference**. The main thread reproduced the live service's timing range, and a reused worker did not recover the historical faster result. These observations do not justify changing the serving thread policy or adding an HTTP experiment solely to explain that historical comparison.

### Matched execution and results

One native QIN runtime retained its packed weight provider throughout the run. A cold one-token request warmed the cache, then four measured requests each reset sequence state and generated two tokens from `The capital of Alaska is`. Each measured request processed five prompt tokens and one autoregressive continuation. Budgets remained 24 GiB host, 6 GiB GPU, 12 GiB pinned host, and 256 MiB workspace; prompt chunks remained capped at eight tokens.

| Execution mode, in measured order | Prefill (s) | One decode step (s) | Synchronized generation wall (s) |
|---|---:|---:|---:|
| Main thread, before worker | 4.165 | 1.960 | 6.126 |
| Fresh worker, first request | 4.243 | 2.034 | 6.278 |
| Same worker, second request | 4.382 | 1.952 | 6.335 |
| Main thread, final control | 3.996 | 1.842 | 5.839 |

Values are rounded to milliseconds. The worker entered timed generation before any Torch CUDA call; a preceding `cuCtxGetCurrent` call only observed its context. The controller synchronized before dispatch. The fresh worker initially had no current CUDA context, then used the same primary context as the main thread. Its second request retained that context.

The receipt passed **all 13 gates**, and the job exited successfully. All four cases had identical output token IDs `[5361, 2770]`, output text, full causal-state hashes, final-logit hashes, processed-token IDs, and measured work counters. Each case recorded:

- **18,757,604,480 bytes** copied from host to device.
- **17,280 source-fetch bytes**, corresponding to the six embedding rows; this counter does not measure physical disk traffic.
- **496 fused batch-window launches**.
- **Zero reused prefix tokens**.

The resident cache remained unchanged, and provider budgets and workspace bounds passed. Checkpoint stat identity and all recorded source-code hashes were unchanged. The runtime closed successfully. Total diagnostic elapsed time, including initialization, warmup, measurements, state hashing, and cleanup, was **73.0722692 seconds**.

### Interpretation and limits

The fresh worker's prefill was approximately 1.9% above the first main-thread case. The reused worker's prefill was approximately 5.2% above that main case, while the final main control was faster. This ordering provides no evidence of a large first-request penalty that a persistent inference worker would remove. It also reproduces the previously observed live-service range, approximately 4.24 seconds for the five-token prefix and 1.94 seconds for a single continuation, within the direct runtime itself.

A preceding CPU-only probe found four intra-op threads on both the configured main thread and fresh workers, with inference mode enabled and gradients disabled inside the inference scope. It created no CUDA context. Together with the source review, that excludes the proposed loss of CPU thread-count settings or inference scope as an explanation for this observation.

This was one ordered diagnostic with one request per position, not a repeated performance study. The wall column measures local generation plus its final CUDA synchronization; it is not client-visible HTTP latency or streaming time to first text. The slow prefix requests in the acceptance procedure used non-streaming JSON, so SSE token serialization and flushes did not occur during their measured generation. No HTTP-versus-direct timing claim or repeatable speedup is established here. The difference from the earlier faster benchmark remains unattributed.

### Immutable execution evidence

- Runtime receipt: `N:\QIN\benchmarks\results\qin_request_thread_latency_20261121_r1.json`.
  SHA256: `37edd91922d2123df0d0d0e932037fdd37118a932d7693a63804ade86565b3ed`.
- Executed driver: `N:\QIN\benchmarks\diagnose_request_thread_latency_20261121.py`.
  SHA256: `0647f12ac8a73bd01e58e411512bb380cdb41a6fa88b7b53878c9fbfafe02643`.
- CPU-only environment receipt: `N:\QIN\benchmarks\results\qin_request_thread_environment_20261121.json`.
  SHA256: `e01bd60b41f6a5a8d85229e702a680fcdade1f1c2fc43e9a1a005f91cae34cce`.

The hashes identify the authoritative raw receipts. The checkpoint's full SHA256 was not recomputed during this diagnostic; unchanged checkpoint identity is the measured preservation check. The serving policy was retained. Service acceptance and structured-capacity qualification are separate evidence sections.

## SubBit/Tripair: measured capacity boundary

The full-teacher CPU diagnostic used the real `blk.0.ssm_beta.weight`
projection, shape **48 by 5120**, and the original 256 training plus 64
validation activations. It completed in 6.810656 s; its separate synthetic
verification passed 16 tests. CUDA was not initialized, no structured
candidate was fitted, and no learned replacement was enabled. The source,
packed teacher binding, checkpoint stat identity, and saved artifact were
unchanged. Held-out embeddings and labels were not loaded.

The fully observed **960 by 256** unfolding is shared by the old padded
bank's ninth cut and the rectangular bank's seventh cut. The compared rank-4
bank configurations have rank at most 4 at that cut, so removing output
padding alone retains this limit.

| Fixed rank | Global relative Frobenius error floor | Relaxed validation mean relative error | Relaxed validation maximum relative error | Relaxed validation maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| 4 | 0.956354 | 0.783403 | 0.976513 | 4.878477 |
| 8 | 0.919305 | 0.642399 | 0.916600 | 4.481386 |

Rank 8 describes a **constant, input-independent mixture of two banks**;
that bound does not apply to activation-dependent Tripair routing. The SVD
reconstructions relax all other MPO cuts and are not deployable operators.
Their activation errors are observations, not activation-error lower bounds.
The global Frobenius floors alone do not prove language failure.

The training activations had numerical rank 256. Validation activations had
only 7.2835% of their input energy in that training span on average. A
training-only minimum-norm baseline fitted its training targets near
numerical precision but had validation mean relative error 0.452209 and
maximum relative error 0.652613. This records limited calibration coverage;
it is not a generalization impossibility result. Validation selected no new
rank, layout, or parameters.

The unchanged admission thresholds are maximum relative error **0.02** and
maximum absolute error **0.02**, together with source, storage and model-level
quality gates. The earlier native prompt run executed 12 shadow evaluations
with exact native outputs and zero replacements. The saved learned candidate
remains unqualified; the tested rectangular operator remains untrained.

**Engineering decision:** do not repeat the same shared rank-4 fit on the
strength of padding removal. The next learned-inference task is to predeclare
and measure a structural change addressing this capacity restriction before
another fit; any eventual candidate must pass the existing gates.
One design proposal is an output-local SubBit bank, preserving Tripair
routing and the exact provider fallback. Its capacity must be measured before
fitting. That proposal has not been implemented or qualified. No architecture
replacement or threshold relaxation is included in this release.

[Capacity receipt](../benchmarks/results/qin_subbit_shared_cut_capacity_20261121_r1.json)
· [CPU test receipt](../benchmarks/results/qin_subbit_capacity_verification_20261121_r1.json)
· [Rectangular operator](RECTANGULAR_SUBBIT_CAPABILITY.md)

## Verification scopes and preservation

| Scope | Observed result |
| --- | --- |
| Source-bearing diagnostic commit `9fbceae` CPU CI | 376 passed, 61 skipped, 59 subtests passed; 4.37 s |
| Earlier source-bearing diagnostic commit `3d38fb2` CPU CI | 367 passed, 61 skipped, 40 subtests passed |
| New capacity diagnostic workstation tests | 16 passed; no skips |
| Request-thread full-model comparison | 13/13 gates passed |
| Current native Arabic API capture | 12/12 gates passed |
| Post-diagnostic live API acceptance | 18/18 gates passed |
| Browser and subsequent live-state checks | 15/15 checks passed |
| Preserved production CUDA selection | 59 passed, zero skips: 16 CPU and 43 CUDA cases |
| Preserved full-model batch-launch qualification | 17/17 gates passed |

These scopes overlap and must not be added into an aggregate test count.
The CI skips cover device/optional checks; CPU CI is not evidence of CUDA
execution. The CUDA selection and full-model qualification belong to the
unchanged production source. Final publication checks can be read from the
published commit's GitHub Actions run; the source-bearing CI recorded here is
[run 44895921278](https://github.com/R-D-BioTech-Alaska/QIN/actions/runs/44895921278).

The original CUDA regression was already resolved by replacing a misleading
FP32-to-FP32 comparison with an independent FP64 oracle and an explicit
forward-error bound. The measured fused projection was closer to that oracle
than the compared cuBLAS result. This continuation does not modify that
qualified kernel or loosen its test.
[Earlier numerical evidence](MEMORY_ENGINE_VERIFICATION_20261121.md#numerical-and-language-gates)

All 34 recorded `qin` Python source hashes in the request-thread diagnostic
match the preceding full-model batch-launch qualification. The staged GGUF
remains **16,810,714,400 bytes**, with exact modification time
**1793849725911920700 ns** and previously verified staging digest
`6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6`.
The new checks verify stat identity and selected packed/source bindings;
they do not claim a fresh complete 16.8 GB SHA-256 pass. No model download,
repacking, checkpoint rewrite, or learned parameter publication occurred.
The integrity manifest records raw receipt hashes without JSON number or
line-ending normalization.

## Remaining work

The original memory-managed chat/API path is usable and was left running.
Cold first-response latency remains about 45 seconds after initialization in
the measured arithmetic request, and single-token decode remains roughly
two seconds in the latest live run. The controlled thread experiment does
not justify a serving-thread rewrite; the older faster timing remains
unattributed on a shared workstation.

The learned SubBit/Tripair path still needs a candidate that passes fidelity
and model-quality admission. English eight-token reference agreement and the
new CPU-reference Arabic eight-token agreement do not establish broad language
quality or backend-independent logit equivalence. The earlier GPU-resident
reference's sixth-token disagreement remains explicitly recorded.

These are the unfinished performance, learned-capacity and broader numerical
qualification tasks. They do not require discarding the working native memory
provider, restarting the decoder architecture, or overwriting the installed
model.

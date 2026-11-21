# QIN memory-engine verification — 2026-11-21

This report records execution against the authoritative `N:\QIN` workspace.
The selected staged checkpoint remains read-only. The native decoder is the
existing compatibility substrate; these changes extend its shared QIN
SSD/RAM/VRAM provider, persistent runtime, and gated learned operator interface.

## Memory path and exact-output regression

The packed host cache now has an explicit pinned-memory subset. Allocation
copies original bytes directly from the read-only mapping into owned pinned
storage, prioritizes tensors that must stream to the GPU, retains the host
budget and free-memory reserve, and falls back to pageable storage if pinning
is unavailable. The original packed model representation is unchanged.

CUDA finite-value predicates now collect within a token and synchronize at
the token boundary. Every predicate remains; invalid outputs cannot return
from the token. Diagnostic callbacks flush before exposing intermediate
results. CPU and direct component calls retain immediate validation.

GPU admission uses a UUID-verified NVML device-wide observation in addition
to CUDA context accounting. Allocator reserves cannot inflate global free
bytes. Observations occur at startup, token boundaries, and plausible new
cache admissions. Unavailable accounting fails closed. Observations are not
reservations against other processes.

| Workload | Original memory path | Pinned/batched path |
| --- | ---: | ---: |
| Matched warm Arabic, 8 tokens, 6 GiB packed GPU budget | 17.7028 s | 9.2780 s |
| Decode rate for that run | 0.44725 token/s | 0.85717 token/s |
| Warm copied source bytes | 23,040 | 23,040 |
| Persistent packed GPU bytes | 6,442,450,816 | 6,442,450,816 |
| Pinned host bytes | 0 | 9,378,793,600 |

The matched synchronized wall-time speedup is **1.9080×**. All complete Arabic
runs have the same eight IDs and the same final full-logit SHA-256
`b3e5ed0580cd4ab0e5b95531a517bbb8f04f313d596cea2fa9ce0e44827b266b`.
English still matches the preserved independent eight-token reference. The
candidate's cold eight-token Arabic run took 24.8265 s; cold means empty QIN
caches, not a flushed operating-system file cache. All host, GPU, pinned and
workspace gates passed.

[Matched full-model receipt](../benchmarks/results/qin_matched_memory_runtime_20261121_r1.json)

The separate real 50,135,040-byte weight probe measured **4.0153×** faster
transfer and **3.0803×** faster projection. Original packed bytes and complete
projection outputs were bit-identical, and an independent FP64 row oracle
passed. These component ratios are not full-model throughput claims.
[Transfer receipt](../benchmarks/results/qin_pinned_transfer_probe_20261121.json)

The attempted 12 GiB expansion was skipped because observed physical headroom
was below the declared additional-residency-plus-1.5-GiB guard. No allocation
was forced and no other process was stopped. A separate fresh-runtime 11 GiB qualification passed IDs, complete logits,
English reference, memory budgets, and reduced-transfer gates. However, its
warm Arabic run took 13.7015 s (0.58742 token/s) and English took 19.4136 s
(0.60908 token/s), slower than the preceding 6 GiB measurements. These are
separate-run observations, not an isolated causal attribution. The deployed
configuration therefore retains the faster verified **6 GiB GPU / 24 GiB host /
12 GiB maximum pinned-host subset / 256 MiB workspace** setting.
[11 GiB qualification](../benchmarks/results/qin_11gib_memory_qualification_20261121.json)

## Numerical and language gates

The former CUDA regression compared two FP32 reductions too strictly near a
small result. The fused output differed from an FP64 decoded-weight oracle
by 1.20e-6; the cuBLAS comparison differed by 8.83e-6. The test now uses an
independent FP64 oracle and a forward-error bound; no projection kernel or
arbitrary tolerance was changed. [Diagnostic](../benchmarks/results/qin_cuda_projection_diagnosis_20261121.json)

The local suite passed **226 tests, with 11 explicitly gated CUDA tests
skipped**, in 41.25 s. The opt-in fused-kernel suite had independently passed
15 tests on the same unchanged kernel source. The new benchmark-only FP16 KV
control also passed 12 fake-only tests. These scopes remain distinct from
actual model execution.

**Eight-token Arabic independent-reference parity still fails at token six.**
The fixed prefix agrees through five emitted tokens. QIN selects token 182191
(` الكتاب`), while the preserved reference selects 154876 (`ٌ`). A new
reference-placement capture reproduced all eight reference token bytes and
the sixth-token log probabilities exactly, then unloaded its model.
[Reference capture](../benchmarks/results/qin_reference_placement_20261121_r2.json)

The output-head FP64 audit did not explain the divergent margin. A
benchmark-only Q8 activation control worsened the 18-candidate log-probability
RMSE from 0.17406 to 0.20104. A separate FP16 K/V insertion control produced
RMSE 0.17420 and retained the wrong sixth choice. Neither control changed
production arithmetic, and the failed controls did not trigger more complete
qualification runs. Actual reference GPU layer placement and cache type were
not exposed by the recorded interfaces; they are not inferred from VRAM size.
[Activation control](../benchmarks/results/qin_activation_precision_profile_20261121.json) ·
[KV control](../benchmarks/results/qin_fp16_kv_compatibility_20261121.json)

## Running native service and live acceptance

The managed native server was started on `127.0.0.1:8261` with 24 GiB host,
6 GiB packed GPU, and a 12 GiB pinned subset. A separate post-start process
observation verified PID 40696, its creation time, exact interpreter/module,
workspace, listener ownership and readiness after the manager exited.
[Process evidence](../benchmarks/results/qin_service_process_verification_20261121.json)

The complete live acceptance job passed all 18 gates:

- Real native chat streamed **323** for the fixed 17×19 arithmetic prompt,
  matched the saved independent reference, and finished with usage and SSE
  `[DONE]`. It consumed 29 prompt tokens and four completion tokens.
- Raw completion returned ` June`; appending that output returned `au` while
  reusing all five prior prompt tokens. The combined output matches the
  English reference prefix.
- Packed weights persisted across requests. Counters remained monotonic;
  source copies after warmup were bounded by embedding-row requests. Both
  the prefix test and cancellation test copied only 17,280 source bytes.
- Cancellation was acknowledged after the first output token and closed the
  active stream **1.9273 seconds** later, before normal completion. Runtime
  and server were ready and idle afterward.
- The local UI HTML and model listing were served correctly. UI delivery was
  checked over HTTP; this receipt does not assert visual browser inspection.
- Source identity, host/GPU/pinned limits, bounded workspace and physical
  GPU-accounting gates all passed. No independent inference server was called.

The cold chat's native elapsed time was **87.6867 s**, with **78.2607 s** to the
first token and a measured decode rate of **0.31810 token/s**. The earlier
identical chat receipt took 172.36 s; that is a separate-session comparison.
The matched memory benchmark above supplies the controlled 1.9080× result.
**Interactive latency is still a material limitation.** The cold chat moved
277,360,932,736 host-to-device bytes while processing 32 native forward tokens,
although its packed weights remained resident in RAM. These are GPU transfer
bytes, not physical SSD reads.

[Live service acceptance](../benchmarks/results/qin_live_memory_service_acceptance_20261121.json) ·
[Earlier live chat](../benchmarks/results/qin_live_memory_server_successor_20261121.json) ·
[Test execution evidence](../benchmarks/results/qin_release_test_evidence_20261121.json)

The launcher now enables the verified pinned subset. The service stays on
the faster measured 6 GiB cache configuration. The next immediate memory
optimization is bounded prefill reuse: reduce repeated packed-weight transfers
across prompt tokens while preserving causal recurrent/KV state, source
identity, all finite checks, and complete-output regression gates.

## Learned SubBit/Tripair integration

QIN now has an optional, source-identified learned projection adapter at the
existing shared memory-provider boundary. The first trained artifact was
executed during real native inference in **shadow mode**: eight calls, zero
candidate errors, and zero replacements. All eight generated Arabic token IDs
and the final full-logit vector remained bit-exact against the original native
path. The candidate's largest observed relative error was **1.09356**. Its
activation and model-quality gates remain false, and replacement remains
disabled. This verifies integration and exact-output preservation, not a
successful learned approximation. [Native shadow evidence](../benchmarks/results/qin_matched_memory_runtime_20261121_r1.json)

The completed CPU experiment trained two SubBit banks and a Tripair routing
head on the full **5120→48 `blk.0.ssm_beta.weight` projection**, using real
first-block normalized token embeddings and the original decoded weights as
teacher. All four routing controls completed 80 steps with identical initial
parameters, batches, and scalar budgets. The 256 training, 64 validation, and
64 heldout vocabulary IDs are disjoint. Coherent routing's heldout mean
relative error was **0.86176**, maximum relative error **1.35533**, and maximum
absolute error **7.44680**; both admission limits are **0.02**. The other
controls also failed, and coherent advantage was not established. The student
has **1,502 stored scalars**, a **6,008-byte FP32 payload**, and a **56,988-byte
JSON artifact**, compared with **138,240 packed source bytes**. Failed quality
prevents admitting those storage savings. [Training evidence](../benchmarks/results/qin_learned_projection_distillation_20261121_r1.json)

A subsequent CPU diagnostic reused the exact saved artifact and original
token IDs without optimization. It reproduced the published fit and computed
the best per-sample convex mixture of the two fitted banks using teacher
labels. That non-deployable oracle reduced heldout normalized MSE from
**0.76087 to 0.64750**, but its maximum relative error remained **1.33227**.
Therefore, no convex router over these two fitted banks can meet the gate.
The artifact, checkpoint identity, and earlier receipt remained
unchanged. [Bank diagnostic](../benchmarks/results/qin_learned_bank_fit_20261121.json)

**Next structural step:** implement a rectangular SubBit bank for the actual
5120-input, 48-output projection, with explicit per-axis modes and bounded
contraction. The current square representation computes 8,192 outputs and
contains **400 structurally unused core scalars**. Verify the rectangular
operator's outputs, gradients, and memory accounting before fitting one
predeclared candidate against the unchanged real workload and admission
limits. Removing unused work does not itself establish fidelity; the exact
pretrained projection remains authoritative until numerical and model-quality
gates pass.

## Preserved source contract

The language checkpoint remains the staged 16,810,714,400-byte GGUF whose
verified staging digest is
`6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6`.
The new runs verify its file identity before/after; they do not claim another
complete 16.8 GB SHA pass. No pretrained checkpoint was modified, copied,
repacked, downloaded, or included in the repository. New learned artifact
values remain local under `runtime/structured`; only source and evidence are
published. The original local source was snapshot-protected and modified
with expected-SHA exact edits.

Full independent Arabic parity and admitted learned replacement remain open
gates. Passing memory, serving and shadow tests does not change either result.

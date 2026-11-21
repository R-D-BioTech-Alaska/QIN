# Verified memory-inference improvements — 2026-11-21

QIN's existing native 27B inference engine now has a qualified combination of
bounded asynchronous host transfers and cheaper allocator accounting. The
installed-model comparison passed all **33 gates**, and the configured local
service passed all **18 functional acceptance gates**. These changes preserve
the checkpoint and native inference results; they do not qualify a learned
SubBit/Tripair replacement.

## Qualified execution path

The provider reuses one **64 MiB GPU staging buffer** for owned pinned host
weights, with copies and packed-kernel consumption ordered on the supported
default CUDA stream. The buffer remains inside the existing workspace
accounting. Allocator admission reads both counters from one public nested
statistics snapshot, while retaining fresh device-free-memory queries, the
physical-memory bound, and conservative fallback behavior.

The [launcher](../scripts/START_QIN.cmd) selects
`--host-transfer-mode staged_async --kernel-variant legacy`. The
[startup verification](../benchmarks/results/qin_optimized_service_start_20261121_r1.json)
passed eight gates, including a separate later process check. The
[live acceptance receipt](../benchmarks/results/qin_live_memory_improvements_acceptance_20261121_r1.json)
observes `staged_async`, with `legacy` both requested and active. Runtime and
server kernel defaults remain `legacy`.

The qualified settings are 24 GiB host cache, 6 GiB GPU cache, a 12 GiB pinned
subset of the host budget, 256 MiB workspace, prompt chunks of eight tokens,
and context limit 2,048, using PyTorch `2.6.0+cu124`.

Source identities recorded by the comparison and startup receipts:

| File | SHA-256 |
|---|---|
| `qin/weight_memory.py` | `253449deed9b03d18325ea4ecf0ce1550a1a24734b1676f0e727368486c522a3` |
| `qin/runtime.py` | `7bf09a766c5485f183dd207046e40bf7b35497ad708a558de06725407f397ebb` |
| `qin/gguf_cuda.py` | `70590ab8b3a9c2c80b6371cb5dbe8ae4012c46d95e27da7b8649c27004107174` |
| `qin/qwen35_text_decoder.py` | `c076af19c3a37f22b4b537161707384bdf8d66bc142d27292c8806814dc8b1e7` |
| `scripts/START_QIN.cmd` | `4fc016c9e66810c52a4c38bfe414d525dea3bddc84c5eb2dd6aa01f212ef1e5b` |

## Matched installed-model results

The [six-request comparison](../benchmarks/results/qin_memory_improvements_20261121_r1.json)
used one persistent runtime and the legacy kernel throughout. Each language
ran an original control, the combined memory candidate, and another original
control. Controls used blocking transfers and the exact previous allocator
lookup. Cold loading, setup, and state hashing were excluded from the
synchronized request timings; no profiler was used.

| Eight-token request | Control before | Memory candidate | Control after | Candidate latency reduction |
|---|---:|---:|---:|---:|
| English | 11.390470 s | **7.967107 s** | 10.398570 s | **23.4–30.1%** |
| Arabic | 9.492048 s | **7.057950 s** | 9.758624 s | **25.6–27.7%** |

| Candidate timing | English | Arabic |
|---|---:|---:|
| Prefill | 1.845971 s | 0.855824 s |
| Seven decode steps combined | 6.120400 s | 6.201333 s |
| Decode throughput | 1.143716 tokens/s | 1.128790 tokens/s |

All 64 final layer states, final logit bits, processed token IDs, output IDs,
and UTF-8 output matched within each three-case comparison. The preserved
native references matched; no prefix shortcut was used. Work and transferred
bytes matched, and cache, workspace, and physical-memory checks passed.
Checkpoint stat identity, source-code bytes, and reference receipts were preserved;
a complete checkpoint digest was not recomputed. The supervisor exited
successfully in 89.895 seconds and closed its runtime.

These results measure the combined change in this run. They do not isolate
the allocator contribution, establish repeated-run performance, or measure
cold startup latency.

## Live service and regression evidence

The [live service acceptance](../benchmarks/results/qin_live_memory_improvements_acceptance_20261121_r1.json)
passed **18/18 gates**: UI delivery, model listing, streamed chat and arithmetic,
reference output, five-token prefix reuse, persistent packed weights, bounded
memory, physical accounting, cancellation, and return to idle. Its cold chat
request took 28.319 seconds, including 25.612 seconds to first text; warm
comparison timings above must not be presented as cold response times.
This request began with empty QIN weight caches; the operating-system file
cache was not flushed.
Cancellation curtailed generation, with stream closure 0.900 seconds after
the cancellation request. The receipt ends with the service ready and idle.

The [owner regression run](../benchmarks/results/qin_memory_environment_verification_20261121_r1.json)
recorded **552 passed, 71 skipped, zero failed** in 33.23 seconds, with source
compilation passing. That runner did not generate from the installed model;
the matched-model and live-service receipts provide that execution evidence.
The [focused trainer verification](../benchmarks/results/qin_ffn_training_environment_20261121_r1.json)
recorded **39 passed, zero failures, errors, or skips**. Those tests used CPU
fixtures, did not initialize CUDA, and did not train on the real replay data.

## Remaining limits

- **Dense weight traffic remains.** Both matched paths transferred about
  75.030 GB per eight-token request. The candidate staged 9,378,793,600 packed
  bytes per forward pass through 417 windows. Warm checkpoint-source reads
  were only 34,560 bytes for English and 23,040 for Arabic, corresponding to
  embedding rows. These counters are not physical disk-I/O measurements.
  This change reduces overhead without reducing the learned dense work or
  its per-token packed-weight traffic.
- **Arabic behavior depends on the reference backend.** The
  [CPU reference control](../benchmarks/results/qin_cpu_arabic_reference_20261121_r1.json)
  matches the preserved native output across all eight token byte spans.
  The historical mixed-placement reference differs from token six. This is
  behavioral agreement with the CPU control, not universal numerical
  certification. The new comparison preserves native Arabic behavior; its
  64-state comparison is between the new cases, since the historical Arabic
  receipt has no full-state hashes.
- **The optional streamlined kernel is unqualified.** Its
  [installed-model trial](../benchmarks/results/qin_streamlined_runtime_observable_qualification_20261121_r1.json)
  exited during `english_streamlined` with Windows access-violation status
  `0xC0000005`. It is disabled in the qualified launcher and live-service
  configuration. The legacy kernel supplied every successful memory result
  above.
- **Replay collection is not learned-model qualification.** The
  [full-projection replay receipt](../benchmarks/results/qin_ffn_up_replay_collection_20261121_r1.json)
  records 768 activation rows across 24 documents for
  `blk.63.ffn_up.weight`, using the full target rather than a cropped matrix.
  Collection completed, callbacks were restored, and source and checkpoint
  identities were unchanged. That receipt explicitly records no structured
  training, no enabled learned replacement, and no quality or speed
  qualification. The focused trainer tests do not change those claims.

Primary receipt SHA-256 values:

- Matched comparison: `8249ee5d72c9d79e3a64e197edeaafc3e2a3214fc2f72931123df20d63f88c86`.
- Live service acceptance: `1ff94db63d9b18419a6ea487fd95e5e10ce36434a85b7c6cac6fa9dffb880f34`.

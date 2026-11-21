# Fused prompt-memory execution — 2026-11-21

## Outcome and scope

The existing QIN memory provider now launches a bounded batch of packed
Q4_K/Q6_K projections in one CUDA grid. It retains the original per-row
reduction and the same read-only checkpoint. On the installed 27B model,
all 17 full-model checks passed, including complete recurrent/KV state,
final logits, generated IDs, source identity and memory limits.
[Native qualification receipt](../benchmarks/results/qin_fused_prompt_batch_qualification_20261121_r1.json)

This extends the [qualified bounded prompt reuse](PROMPT_MEMORY_VERIFICATION_20261121.md).
That earlier change reduced repeated host-to-device transfers across prompt
rows. The present change reduces launches within each shared packed window.
Generated tokens continue through the existing single-token path.

## Matched measurement

One runtime used 24 GiB host, 6 GiB GPU, a maximum 12 GiB pinned subset within
the host limit, and a 256 MiB workspace. Both chat cases started with warm
weight caches and fresh sequence state; neither reused a prompt prefix.
The same 29-token chat prompt generated `323` and the stop token: four
completion IDs, with eight only the requested maximum.

| Measure | Eight-token row loop | Fused batch |
| --- | ---: | ---: |
| Prompt prefill | 11.305526 s | 10.376217 s |
| Synchronized generation wall time | 14.616736 s | 13.709450 s |
| Host-to-device bytes | 62,522,753,920 | 62,522,753,920 |
| Source-fetch bytes | 92,160 | 92,160 |
| Actual fused batch-window launches | 0 | 1,984 |

The observed reductions were **8.22% in prefill** and **6.21% in total time**,
equivalent to speedup ratios of 1.08956 and 1.06618. These are one ordered,
matched pair. Repeatability is not established. The current row-loop baseline
was itself faster than the earlier measurement, so the historical 22.883-second
prefill must not be used to attribute a larger gain to this change.

The fused English case generated the eight reference IDs
`[5361, 2770, 11, 864, 369, 7172, 383, 279]`. Its final logits and all
64 layer-state records matched the previously qualified result exactly.
Its measured prefill was 2.094919 seconds and synchronized total 9.938350
seconds; there was no fresh English timing baseline in this run.

Prefill excludes prompt tokenization and chat templating. Synchronized total
includes the generation call and a final CUDA synchronization, and excludes
runtime initialization and subsequent state hashing. The cold one-token
warmup is not a cold-chat latency measurement. Source-fetch counters measure
copies from the file mapping, not physical disk traffic.

## Execution checks and memory preservation

The [workstation kernel/provider receipt](../benchmarks/results/qin_fused_batch_cuda_gate_20261121.json)
records **59 passing tests, no failures, errors or skips**, in 5.46 seconds.
These comprise 16 CPU contract cases and 43 actual CUDA cases, including
Q4_K/Q6_K, batch sizes 1/3/16, representative aligned widths, nondefault
streams, noncontiguous input, short final windows, fallback and error
propagation. The new batch outputs matched the original row kernel's FP32
bits. The original single-vector CUDA source and its reduction were retained.

CPU CI for the candidate passed **351 tests and 40 subtests**, with 61
device/optional checks skipped. These counts overlap the workstation
selection and are not summed. The source hashes for all 34 QIN Python
modules matched between the CUDA check and installed-model qualification.
The six serving/provider integration files were independently rehashed
after qualification with no mismatch.

The full-model check recorded the following retained packed weights:

| Tier | Resident bytes |
| --- | ---: |
| Host | 15,821,244,416 |
| GPU | 6,442,450,816 |
| Pinned host subset | 9,378,793,600 |

The peak decode-workspace estimate was 268,433,808 bytes against the
268,435,456-byte limit. The largest sampled global GPU usage was
9,659,580,416 bytes and process RSS was 37,313,626,112 bytes.
Packed cache limits exclude recurrent/KV state, activations, mapped pages
and framework overhead. NVML observations remained device-wide under WDDM.

The selected checkpoint's stat identity stayed unchanged, and the benchmark
closed its runtime. Its previously verified digest is
`6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6`.
The complete 16.8 GB hash was not recomputed. Original raw receipts retain
the exact integer metadata. No model bytes were written or uploaded.

## Live service acceptance

The restored native service passed **all 18 live acceptance gates**.
[Live receipt](../benchmarks/results/qin_live_fused_batch_service_acceptance_20261121.json)

The process manager started PID 24672; a later independent HTTP test
established survival after the manager exited. The service reported CUDA,
prompt chunks of eight, the installed model and the expected cache limits.
The first chat began with empty QIN weight caches, returned `323`, and
completed its SSE stream. It recorded 1,984 fused batch-window launches.

| Live measure | Observed result |
| --- | ---: |
| Runtime initialization, separately measured | 7.945 s |
| Cold chat runtime prefill | 45.542 s |
| Cold chat internal time to first token | 45.548 s |
| Cold chat client time to first nonempty text | 45.672 s |
| Cold chat runtime total | 51.578 s |
| Cold chat client total | 51.703 s |
| Prefix tokens reused by the continuation | 5 |
| Cancellation request to stream close | 1.936 s |

The first raw completion and continuation combined to ` Juneau` and
matched the saved reference. Weights stayed resident across requests,
subsequent source fetches were limited to embedding rows, and cancellation
left the service ready and idle. The final counter was 2,976 fused batch
windows. The UI HTML was served; visual browser QA was not performed.
Cold-start latency remains substantial, and this service run does not
establish a cold-chat speedup over the preceding release.

An initial verification command selected the legacy driver and rejected its
unsupported argument before generation. The successful run used the
unchanged, SHA-verified `verify_memory_service_acceptance_20261121.py`
driver. The execution manifest retains both job identities.

The CUDA application selects prompt chunks of eight; CPU application entry
points and generic `QINRuntime` construction default to one. The runtime
keyword accepts 1–16. The CLI/server expose no prompt-chunk override.
The launcher and existing cache budgets remain the documented serving path.

## Remaining engineering work

English reference equality is established for the tested workload. Arabic
independent-reference parity still diverges at the sixth generated token.
The prior Q8-activation and FP16-KV controls did not justify an arithmetic
change. The remaining diagnosis needs the selected reference runner's actual
load/backend evidence; configuration requests and allocation estimates do not
establish its executed layer or kernel placement.

SubBit/Tripair remains integrated through the source-bound memory-provider
adapter. The earlier batched native run executed 12 learned shadow
evaluations with exact fallback and zero replacements. The saved candidate
still fails its fidelity gate. The optional rectangular 5120-to-48 operator
has passed numerical, gradient and compatibility tests, but has not been
fitted or admitted. This kernel work does not establish learned quality,
compression fidelity, quantum advantage or independent trillion-parameter
capacity.

## Integrity and execution references

| Artifact | SHA-256 |
| --- | --- |
| CUDA gate receipt | `792f735ebfda776dd9aff10ec142a177056912a2ba0652514a98537e154decd4` |
| Full-model receipt | `9c0aa34fa41b68716fc4914b92e9277720d57e92a91eef57d1e695f47e57b8bd` |
| Live receipt | `151a034c8002e333a135985681dc866418e2098aae8ef6d4a888d770afeacbe0` |
| CUDA module | `e542bec034d72d9394cef21ad851fd8114bfca8aeac9aad38c836b0a615d3c9f` |
| Memory provider | `7ee027600775486d0b4ccc80ec14ba31342f3f253635f9b84463e9a75d03cd04` |

The [bounded-prefill integrity manifest](BOUNDED_PREFILL_INTEGRITY_20261121.json)
records the preceding promoted checkpoint separately.
The new [fused execution manifest](FUSED_PROMPT_INTEGRITY_20261121.json)
binds this source and these receipts. Initial candidate CPU CI is
[run 44892370398](https://github.com/R-D-BioTech-Alaska/QIN/actions/runs/44892370398).

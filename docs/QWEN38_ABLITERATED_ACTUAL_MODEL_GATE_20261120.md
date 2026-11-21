# QIN — Actual Abliterated Qwen3.8 Capability Gate

**Date:** 2026-11-20 Alaska / 2026-11-21 UTC

## Owner-selected checkpoint (verified from local Ollama 0.40.14)

This is the owner's model, **not** the 30B-A3B Qwen3-Coder
abliterated checkpoint used in earlier QIN experiments.

| Field | Value |
|---|---|
| Ollama model ID | `huihui_ai/Qwen3.8-abliterated:27b` |
| Source architecture | `qwen35` |
| Declared parameter count | 27,320,697,856 |
| Ollama stored model size | 17,741,871,954 bytes |
| Quantization | Q4_K_M |
| Hidden width | 5,120 |
| FFN width | 17,408 |
| Main language blocks | 64 |
| Auxiliary MTP block | 1 |
| Gated DeltaNet blocks | 48 |
| Full-attention blocks | 16 |
| Query/KV heads | 24 / 4 |
| Attention key/value head width | 256 |
| Rotary dimension | 64 |
| SSM inner size | 6,144 |
| SSM state size | 128 |
| SSM groups | 16 |
| SSM conv kernel | 4 |
| Context metadata | 262,144 |

The `/api/show` result lists **two model blobs on the I: drive** under
`I:\AI\Q3_K-GGUF\blobs` (one may be an associated projector), which is
currently **outside BrainBridge's explicitly approved root aliases**.
QIN must not assume a Qwen3MoE decoder can load this dense/hybrid model.
The model is accessible to Ollama's **inference API**, but not through an
approved direct read of the GGUF checkpoint for QIN-native weight execution.
No checkpoint bytes have been copied, downloaded or modified.

## Real end-to-end reference results

A small deterministic five-case benchmark exercised the exact installed
model using localhost Ollama `/api/generate`, temperature=0,
`think=false`, context budget=1,024 and output budget=24 tokens.

| Test | Expected | Actual | Correct | Reference generation tokens/sec |
|---|---|---|---|---:|
| 17 × 19 | 323 | 323 | yes | 14.12 |
| 29² | 841 | 841 | yes | 16.40 |
| Capital of Alaska | Juneau | Juneau | yes | 12.56 |
| 15 in binary | 1111 | 1111 | yes | 20.00 |
| Reverse "stressed" | desserts | desserts | yes | 6.20 |

**Reference pass: 5/5.** This is a small functionality smoke test, not a
credible measure of model quality, reasoning intelligence, or long-horizon
generalization. An earlier single-question cold run answered "323" and
measured 9.94 eval tokens/sec with 31.02 seconds model load time. The
expanded suite's initial load time was about 15.385 seconds and subsequent
calls were warm. Short response timing is highly variable.

**Critical evidence boundary: Ollama generated every answer above.**
QIN is **not** yet producing native tokens from this checkpoint.
These numbers establish a reproducible independent reference, not a
performance achievement of SubBit or Tripair.

The machine-readable evidence is
`benchmarks/results/qwen38_reference_suite_20261120.json`.

## Additional real capability check and limitation

Ollama's `/api/embed` endpoint responded **HTTP 501 Not Implemented**
for this model. We therefore have not obtained live hidden activations
through that API, and no QIN structured-embedding adapter or activation
parity claims are admitted from it.

## Actual QIN development completed

- `qin/qwen38_reference.py`: exact model ID and architecture admission;
  fixed local API transport; bounded generation; explicit non-native status
- `qin/qwen35_topology.py`: checks the model's qwen35 architecture
  and maps 48 Gated DeltaNet, 16 full attention, and the auxiliary MTP
- `tests/test_qwen38_reference.py`: fail-closed tests rejecting the
  older Qwen3-Coder MoE and incorrect architectures, plus reference safety
- `tests/test_qwen35_topology.py`: real metadata invariants and layer
  indexing tests
- `benchmarks/qwen38_reference_suite.py`: deterministic end-to-end
  reference suite run on the owner's own workstation

The older `qin/gguf_native.py` decoder is still valid for the
**different** Qwen3-Coder 30B-A3B checkpoint. It does **not** implement
Qwen3.8/Qwen35 Gated DeltaNet or attention.

## What remains unproven

**NOT ESTABLISHED:**
1. Native QIN Qwen3.8 autoregressive text generation.
2. Per-layer or logits/tokens numerical parity between QIN and Ollama.
3. QIN native throughput, latency, disk streaming or full-model memory.
4. Improvement from SubBit/Tripair on **this model's** quality, performance
   or storage. Earlier SubBit results on other structured and pretrained
   matrices cannot be generalized to this checkpoint.
5. A 27B-parameter weight codec achieving a specified compression rate
   at unchanged held-out language perplexity.

## Next executable acceptance gate

**First needed access:** expose the existing GGUF weights on
`I:\AI\Q3_K-GGUF` to BrainBridge as an explicitly approved
**read-only root**, or supply a manifest-backed approved model store with
enough free space. Do not implicitly traverse unapproved drives from
QIN's script runner.

**Then implement:** QIN's own GGUF index and selected-tensor reader for
`qwen35`; validate the tokenizer and embeddings; implement gated
DeltaNet and full attention with independent numerical checks; implement
64-block decode and sampling. Measure logits/tokens parity against the
local Ollama reference using fixed prompts and seeds. Only after exact or
bounded accepted parity: replace eligible weights with rank-adaptive
SubBit/TriPair/ternary encoding, retaining original weights as fallback,
and compare quality, VRAM, RAM, disk traffic, cold/warm tokens/sec.

No other repository or project checkpoint is to be modified. QIN GitHub
is the sole authorized writable repository.

# QIN — Direct native execution of owner's abliterated Qwen3.8 27B

**Engineering date:** 2026-11-20 Alaska / 2026-11-21 UTC
**Writable GitHub repository:** R-D-BioTech-Alaska/QIN only
**Source checkpoints:** immutable, already SHA-256-verified GGUF on B:

## Goal

Determine what QIN can genuinely do with the owner's existing
`huihui_ai/Qwen3.8-abliterated:27b` weights, beyond synthetic
trillion-coefficient address-space demonstrations. Build native math
and quantify the numerical and hardware effects. Never replace
pretrained weights with approximations failing accuracy gates.

## Verified checkpoint anatomy

Two original Ollama blobs were copied as exact, separately hashed files:

- Language checkpoint: 16,810,714,400 bytes, 866 GGUF tensors,
  `qwen35` architecture, **27,320,697,856 tensor elements**.
- Companion CLIP/vision checkpoint: 931,145,888 bytes, 334 GGUF tensors,
  **460,730,096 tensor elements**. This is NOT a second language shard.
- Both staged files passed full SHA-256 comparison during the owner's copy.
- The decoder in this package uses the language file read-only; no copy
  of the GGUF binaries is checked into QIN GitHub.
- The qwen35 language stack: **64 main layers: 48 Gated DeltaNet, 16
  gated full attention**, plus one auxiliary MTP block. 5,120 hidden
  channels, 17,408 SwiGLU intermediate channels, 24 query heads, 4 KV
  heads, 256-d attention heads, partial 64-d rotary embedding.
- The separate tokenizer vocabulary has 248,320 token IDs. Actual
  GGUF special tokens: 248044 = <|endoftext|>, 248045 = <|im_start|>,
  248046 = <|im_end|>. Raw token ID 151644 is an Arabic-language BPE
  token, NOT the ChatML start token.

## Native pretrained computations completed

All real weights were decoded by QIN-native readers from staged GGUF;
Ollama was NOT invoked for these computations.

| Real pretrained calculation | CPU | RTX 4080 | Relative CPU/CUDA output L2 disagreement |
|---|---:|---:|---:|
| Full layer-0 SwiGLU FFN incl. RMSNorm and residual | 4.973 s | 5.416 s | 2.246e-7 |
| Full layer-0 Gated DeltaNet + FFN, first token, zero history | 7.231 s | 7.793 s | 3.532e-7 |
| Full layer-3 gated attention + FFN, first token, empty KV | 6.286 s | 6.876 s | 6.260e-7 |

The recurrent state's CPU/CUDA relative difference was 1.230e-6,
while the full attention key cache CPU/CUDA disagreement was 5.303e-7.
These are *same-algorithm-device-parity* checks, not independent
llama.cpp activation parity. Model validity beyond those tests is not
yet certified.

A real native embedding at token ID 151644 passed through the complete
first four consecutive pretrained blocks, including three recurrent
and one full-attention layer, without nonfinite activations. Measured
RTX 4080 elapsed time: **32.25 seconds**, including disk/dequantization.
The full 64-main-layer and vocab-head investigation has a separate
script and must not be declared successful until its own receipt exists.

## Cached FFN execution

- Streaming/dequantized full-precision CPU layer reference: 4.948 s.
- Reconstruct/cache one pretrained FFN in FP16 GPU memory: 5.047 s.
- Additional resident FP16 weights: 534,794,240 bytes.
- Repeated **resident** RTX 4080 computation: **1.8419 ms median**
  (warm samples; first sample contained first-run overhead).
- Relative L2 error versus FP32 streamed reference: **2.1584e-4**.
- Unlike unbounded GPU cache, only one layer is admitted under the
  explicitly set VRAM budget. No claim is made that all 64 layers
  can fit simultaneously or that a 2,700x whole-language speedup
  has been demonstrated. This comparison changes the read/dequant
  cost and dtype as well as caching.

## SubBit fidelity on ACTUAL abliterated model weights

Six 256x256 sampled projection windows from qwen35 layers 0,3,63
were decoded from real Q4_K/Q6_K pretrained matrices. Five TT/MPO
rank limits were compared on 128 synthetic held-out input vectors
per sampled window.

| Rank limit | Median weight relative L2 error | Median output relative L2 error | Stored scalar ratio (original/MPO) |
|---:|---:|---:|---:|
| 1 | 0.999285 | 0.999620 | 2,048x |
| 2 | 0.998033 | 0.998476 | 585.14x |
| 4 | 0.995415 | 0.995561 | 157.54x |
| 8 | 0.986197 | 0.986506 | 49.95x |
| 16 | 0.953091 | 0.954345 | 14.12x |

**NONE** of the 30 Qwen3.8 sampled-window TT-SVD compression trials
met a 5% relative-weight-error admission threshold. At rank16,
the float64 MPO cores did not beat original ~4-bit GGUF byte storage
for any sampled window. This excludes direct rank1–16 post-hoc
replacement of these specific pretrained tensors from production.
It does NOT establish that SubBit/Tripair cannot support enormous
*trained generative* logical operators. That is a distinct
training/distillation experiment requiring held-out language quality.

## Code and tests

- `qin/gguf_matrix.py`: bounded read-only native GGUF matrix windows
- `qin/qwen35_ffn.py`: full real pretrained SwiGLU FFN
- `qin/qwen35_ffn_cache.py`: memory-admitted FP16 GPU resident FFN
- `qin/qwen35_delta.py`: candidate recurrent Gated DeltaNet block
- `qin/qwen35_attention.py`: candidate gated full-attention block
- `qin/qwen35_text_decoder.py`: candidate composition of all 64 blocks,
  token embeddings and full logits head
- `qin/gguf_tokenizer_index.py`, `qin/gguf_token_labels.py`:
  direct GGUF tokenizer ID inspection and byte-token labels
- `qin/subbit.py`: vectorized, bounded MPO dense-reference contraction
  used for real-weight fidelity probes
- `benchmarks/`: executable hardware probes and machine-readable
  aggregate receipts, no GGUF model files
- `tests/`: full QIN suite, including exact-shape and negative gates

## Complete native first-token parity — corrected head mapping

The original QIN-native 64-layer candidate produced a wrong next-token
prediction: token ID 100794 / `蒙古`, whereas the independent Ollama model
predicted `ال` when its raw prompt processed exactly one input token.

Inspection of the independent llama.cpp CUDA recurrence showed the
required query/key-head index mapping is `value_head % 16`; the original
QIN code incorrectly repeated Q/K heads in consecutive groups of three.
After correcting the head mapping and adding a regression test, QIN
recomputed all 64 main layers and 248,320 output logits using the same
staged model, exactly the same token ID151644, and **no Ollama inference**.
Its corrected top-1 became **ID30350 / `ال`**, identical to the
independent reference. The GGUF byte token for input ID151644 is
unique, and the Ollama raw prompt reported one input and one output
token. Corrected full cold execution: **503.6985 seconds**.

**Acceptance: PASS one independent next-token behavioral match.**
This is *not* yet independent full-logits parity, multi-token model
quality, practical throughput, or trained SubBit/Tripair improvement.
See [one-token parity diagnosis](QWEN38_NATIVE_TOKEN_PARITY_DIAGNOSIS_20261121.md)
and the compact evidence receipt in
`benchmarks/results/qwen38_native_one_token_verified_compact_20261120.json`.

## QIN release requirements

1. **Completed:** full native single-token forward and 248,320 logits.
2. **Completed, limited:** original failed native token; corrected cyclic
   Q/K mapping now matches one independently generated reference token.
3. **Remaining:** compare additional tokens and recurrent/KV-cache state
   against an independent trusted backend. One matching top-1 token is
   not a full logits or general-language parity proof.
4. **Remaining:** measured per-layer streaming/cache plan for sustainable
   autoregressive generation. Cold ~504 seconds/token is not viable
   production throughput; FP16 residence for all layers exceeds 16 GB.
5. **Remaining:** train and evaluate SubBit/Tripair adapters or structured
   experts with held-out perplexity/task quality and fail-closed
   weight/activation fidelity gates; preserve original model fallback.

## Repository boundaries

Only QIN GitHub may be written. QSA, Brain, third-party references,
original Ollama store and the user's staged pretrained checkpoints remain
read-only.

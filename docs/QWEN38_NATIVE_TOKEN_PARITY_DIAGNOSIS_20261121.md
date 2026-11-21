# QIN native Qwen3.8 one-token parity — failed reference and the head-layout correction

Checkpoint: owner's exact staged `huihui_ai/Qwen3.8-abliterated:27b`,
27,320,697,856 main language-model parameters. Both approved B: staging
blobs were SHA-256-verified; neither model nor any other repository was written.

## First full native candidate (UNADMITTED)

QIN completed all 64 main decoder blocks (48 Gated DeltaNet + 16 causal
full-attention) and computed 248,320 logits directly from pretrained
Q4_K/Q6_K GGUF, without using Ollama for the computation.

- Input ID: **151644**, GGUF token bytes correspond to text ` المط`.
- Separate full vocabulary scan confirmed this GGUF token byte string
  appears **exactly once** (at ID151644).
- First QIN native top-1: ID **100794**, decoded `蒙古`.
- Independent Ollama reference used raw prompt, temperature 0, 1 output
  token; its `prompt_eval_count` and `eval_count` were **both 1**.
- Reference output: `ال`.
- Result: **FAIL native next-token behavioral parity**. No independent
  full-logits parity was available; this is not a certified language model.
- Native streamed forward elapsed approximately **503.67 s**, so
  even if corrected, current QIN streaming is not practical tokens/s.
- Full original receipts are local under `N:\QIN\benchmarks\results`.
  The compact failed-parity receipt can be checked into QIN without model weights.

## Independently located source-level mismatch

In the read-only independent reference
`ggml-org/llama.cpp/ggml/src/ggml-cuda/gated_delta_net.cu`,
the GatedDeltaNet CUDA kernel indexes query/key head by
`iq1 = fastmodulo(h_idx, neqk1_magic)`, i.e. **h_idx % 16**
for 48 value heads and 16 query/key heads.

The previous QIN source incorrectly used
`q.repeat_interleave(3,dim=0)` and
`k.repeat_interleave(3,dim=0)`:
heads 0,1,2 all received Q/K group 0, while the source kernel
requires groups 0,1,2.

QIN now maps `q[h%16]` and `k[h%16]`, leaving recurrent value heads
and FFN weights unchanged. The dedicated test
`test_recurrent_head_mapping_matches_llama_cuda_modulo_contract`
covers the 48-head pattern and checks that head 1 maps to QK head 1
and heads 16,32 wrap to head 0.

**A source-level correction and passing component regression are not
proof of end-to-end parity.** The corrected 64-layer result must be
compared again to the same raw Ollama reference. Preserve the failed
receipt and report a second failure accurately if it remains.

## Absolute acceptance rules

1. Do not claim native Qwen3.8 language inference parity solely because
   a 64-layer tensor execution finishes or CPU/GPU agree.
2. Retain exact input token evidence and compare next-token outputs
   to the independent model. Do not silently change prompts, templates,
   decoder configuration, or checkpoint.
3. Do not replace actual pretrained weight tensors by rank1–16 SubBit MPO
   approximations: all 30 real-weight trials failed the 5% fidelity gate.
4. Do not claim a synthetic trillion-coefficient matrix represents a
   trillion independently trained meaningful language parameters.
5. Continue developing original QIN-native algorithms. QSA, Brain,
   llama.cpp, other repositories and staged model files are read-only.

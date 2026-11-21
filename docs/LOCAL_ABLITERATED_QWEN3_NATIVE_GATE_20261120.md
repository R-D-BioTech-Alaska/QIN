# QIN — Installed Abliterated Qwen3-Coder Native Gate (2026-11-20)

## Target and scope

This is the owner's **existing** local abliterated Qwen3 model, NOT
Qwen3.8-Flash-Next, NOT Qwen4-Max, and NOT a model downloaded by QIN.

- Ollama ID: `huihui_ai/qwen3-coder-abliterated:30b-a3b-instruct-q4_K_M`
- Manifest: `N:/Ollama/Models/manifests/registry.ollama.ai/huihui_ai/qwen3-coder-abliterated/30b-a3b-instruct-q4_K_M`
- Blob: `N:/Ollama/Models/blobs/sha256-9fddd9b57b678ca9f9f7b07b02c6f7107bc0f8b307e2383a68cf7a513e6ae0f5`
- File size: **18,556,688,736 bytes**
- GGUF v3, declared architecture: `qwen3moe`
- Logical elements across all tensor specifications: **30,532,122,624**
- GGUF tensor records: **579**
- Layers: **48**; experts per layer: **128**; selected experts per token: **8**
- Router tensors: FP32 (`blk.N.ffn_gate_inp.weight`)
- Selected expert up/gate tensors: Q4_K (`blk.N.ffn_{gate,up}_exps.weight`)
- Selected expert down tensors: Q6_K (`blk.N.ffn_down_exps.weight`)

**Preflight passed:** file exists, indexed byte length matches, manifest points
to the expected blob digest, entire GGUF tensor directory and declared tensor
spans fit inside the local file, and architecture/parameter/layer/expert
metadata match. **A complete streaming SHA-256 verification has not been
performed**; manifest association and declared tensor-span validity are not a
cryptographic proof of intact weight bytes.

## Native QIN implementation

1. `qin/model_catalog.py` pins the precise local Ollama blob and performs
   fail-closed, read-only architecture and manifest checks.
2. `qin/gguf_index.py` performs bounded metadata-only GGUF inspection.
3. `qin/gguf_native.py` indexes tensor offsets, decodes GGUF Q4_K/Q6_K
   numerical blocks into FP32, extracts the requested expert by layer and
   ID without reading other experts, and runs a single expert.
4. `NativeGGUF.forward_routed(...)` evaluates the pretrained FP32 router,
   selects the top eight experts, normalizes their scores, executes the
   selected pretrained experts and accumulates their output. This is
   **only the MoE component**, not the complete transformer layer.
5. `tests/test_local_abliterated.py` compares vectorized Q4_K and Q6_K
   decoders against separate scalar formulations with independent seeded
   input bytes. It validates fail-closed invalid-block handling, fixture
   GGUF indexing, routing math, and model ID distinction.
6. All model data remain on the installed drive and are accessed
   **read-only**. The GitHub repository contains source, tests and
   aggregate scalar measurements, not pretrained tensor bytes.

## Measured real-checkpoint outputs

### Experiment A: selected expert

- Layer 0, seeded synthetic 2,048-dimensional activation.
- Router selects expert ID **99** as its strongest for that activation.
- CPU: **200.2 ms** including the initial GGUF reads/dequantization.
- RTX 4080: **366.3 ms** including reads/dequantization and transfer.
- CPU/CUDA relative L2 difference: **2.9310e-7**.
- Expert output has finite values; no complete Qwen3 token was generated.
- CPU and CUDA are executing **the same QIN decode**; this is not yet
  numerical parity against a separate independent inference engine.

### Experiment B: all 8 routed experts

- Layer 0, separate seeded synthetic activation.
- Selected expert IDs: **[120, 29, 98, 43, 90, 16, 31, 111]**.
- CPU: **1,467.6414 ms** including loading/decoding eight experts.
- RTX 4080: **1,080.9497 ms** including reading/dequantization and transfer.
- CPU/CUDA relative L2 difference: **2.6166e-7**.
- Top-eight routing-weight sum: **0.9999999**.
- No pretrained model state was modified, copied or uploaded.
- Machine-readable aggregate result:
  `benchmarks/results/qwen3_abliterated_routed_layer_20261120.json`.

These timings are single runs that mix disk, dequantization, transfers and
matrix computation. They are **not** GPU steady-state throughput or
tokens per second; caching and warmed pure-kernel timing remain unmeasured.

## Commands

In `N:\\QIN`:

```powershell
py -3 -m pip install -e ".[native,test]"
py -3 -m pytest -q
py -3 -m qin model-preflight
py -3 -m qin abliterated-expert --layer 0 --expert 99 --device cuda
py -3 .\benchmarks\run_local_abliterated_qwen3.py
py -3 .\benchmarks\verify_qwen3_routed_layer.py
```

These commands do not download model weights.

## Current acceptance boundary and next milestone

**Verified:** QIN can operate directly on actual quantized pretrained MoE
expert matrices in the existing local checkpoint, rather than only on
synthetic structured virtual operators.

**Not verified:** numerical parity with an independent trusted
implementation for full attention/router/activation semantics; running
entire 48-layer decoder, embedding and tokenizer, KV cache, sampling,
real prompts, language quality or tokens/sec. The experiments use seeded
synthetic *activations* against real pretrained *weights*.

**Next high-value work:** an end-to-end native Qwen3-MoE decoder with
validated layer-by-layer reference activations. Then compare full
language generation, memory traffic and quality to the original installed
model before applying SubBit/Tripair replacement to experts. Preserve the
existing fail-closed rank/fidelity admission logic.

**Repository boundaries:** only `R-D-BioTech-Alaska/QIN` is writable.
Other source repositories, Brain, QSA and the installed model blob remain
unchanged.

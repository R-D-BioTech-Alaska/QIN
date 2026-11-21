# Exact abliterated Qwen3.8 transfer to QIN (two blobs, not the model store)

The owner-selected model is installed in the existing Ollama `I:\AI\Q3_K-GGUF` model store, which contains unrelated models and must **not** be copied wholesale.

**One command on the Windows workstation**:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "N:\QIN\scripts\COPY_QWEN38_TO_QIN_STAGING.ps1"
```

The script selects precisely these **two** model-file paths from Ollama's confirmed `/api/show` Modelfile:

```text
I:\AI\Q3_K-GGUF\blobs\sha256-6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6
I:\AI\Q3_K-GGUF\blobs\sha256-c9a09064683620bea3d3bfed5d4462e1a97a7d2fff7e5045d6862a0a85eeb5b5
```

The script never recursively copies a directory or copies any other model. It reads the original sources, copies each to the approved **B:** destination:

```text
B:\QELM-Training\Brain\QIN_MODEL_STAGING\Qwen38Abliterated
```

The source paths remain unchanged. The script checks free space, validates full SHA-256 of each original and copy, writes a small receipt to QIN, and invokes the QIN staged-model preflight and bounded native matrix-row test. If the source files or destination cannot be verified, it stops instead of claiming success.

The selected model is about 17.74 GB in Ollama; the exact combined bytes and copy requirement are measured by the script from the two referenced paths before any copy starts. Current B: free space was measured at 84 GB, vs 16 GB free on N:.

QIN code involved:

- `qin/qwen35_checkpoint.py`: exact two-file inventory and integrity.
- `qin/gguf_matrix.py`: bounded GGUF Q4_K/Q6_K/F16/F32 matrix-row decoder.
- `qin/qwen35_native_probe.py`: real pretrained matrix-row CPU/CUDA comparison, not full tokens.
- `tests/test_qwen35_stage.py`: mocked GGUF stage, hash and matrix decoding.
- `tests/test_transfer_safety.py`: asserts only the two exact blobs can be selected, no recursive copy or source move.

**Verified without access to the I: model files:** source compiles, the full QIN local test suite passes, and the generic pretrained matrix reader matches rows of the previously available legacy GGUF tensor exactly. **Not yet verified:** successful copy of the two I: source files, Qwen3.8-native GGUF reader on those specific blobs, full Qwen3.8 autoregressive inference, quality-preserving SubBit/Tripair integration.

Original Ollama model and all non-QIN repositories must remain untouched.

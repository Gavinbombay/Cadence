# How Cadence Works

## Overview

Cadence is a 33M-parameter conversational memory reranker (`MiniLM-L12`, Apache-2.0) distilled from `BAAI/bge-reranker-v2-m3` (568M). It runs as a lightweight loopback HTTP service (`cadence_rerank_server.py`) on an NPU or integrated GPU so that local LLM runtimes such as **AMD Lemonade Server** keep 100% of discrete GPU VRAM free for generation.

## Step-by-Step Request Flow

1. **Startup and compilation**: `cadence_rerank_server.py` loads the tokenizer and compiles or initializes the selected backend (`openvino-npu`, `onnx-dml`, `onnx-cpu`, or `vitisai-xdna2`). Compiled blobs are cached locally (`.ov_cache/` or `.vaip_cache_xdna2/`) so restarts skip recompilation.
2. **Client rerank call**: An agent or memory store sends a `POST /v1/rerank` JSON request to `http://127.0.0.1:18648/v1/rerank` with `query`, `documents`, and `top_n`.
3. **Static-shape batching**: Query-document pairs are tokenized to `max_length=384` and chunked into static `[20, 384]` batches when running on NPU backends (`openvino-npu`, `vitisai-xdna2`).
4. **Thread-safe inference**: A per-engine lock serializes calls to the underlying NPU/DirectML session and returns calibrated relevance scores sorted descending.
5. **Local LLM grounding**: The caller (`examples/lemonade_memory_demo.py` or a memory engine like Thaladex) passes the top-k reranked turns to **AMD Lemonade Server** at `http://127.0.0.1:13305/api/v1/chat/completions`.

## Runtime Locations

| Component | Default Endpoint | Local Cache / Files |
| --- | --- | --- |
| Cadence Rerank Server | `http://127.0.0.1:18648/v1/rerank` | `--model-dir` + `.ov_cache/` or `.vaip_cache_xdna2/` |
| AMD Lemonade Server | `http://127.0.0.1:13305/api/v1/chat/completions` | Lemonade model cache (`Qwen3-4B-Instruct-2507-GGUF`) |

## Health and Logs

- `GET http://127.0.0.1:18648/health` returns JSON with `status`, `model`, `backend`, `max_length`, `static_batch`, and `load_ms`.
- `GET http://127.0.0.1:18648/v1/models` returns an OpenAI-compatible model listing.
- Request access logs are written to `stderr` prefixed with `[cadence]`.

## Common Failure Modes

- **Oversized POST payload**: Requests exceeding `2 MiB` (`MAX_REQUEST_BYTES`) are rejected with HTTP `400`.
- **Missing ONNX or OpenVINO IR**: If `--model-dir` does not contain `openvino_model.xml` (for `openvino-npu`) or `model.onnx` (for ONNX backends), startup exits immediately with `FileNotFoundError`.
- **Wrong DirectML adapter**: On dual-GPU Windows laptops (AMD Radeon 780M iGPU + discrete GPU), pass `--dml-device-id 1` to pin Cadence to the integrated Radeon 780M so the discrete GPU stays at `0 MiB` reranker VRAM.
- **XDNA1 INT8 degradation**: AMD XDNA1 (Hawk Point / Phoenix) requires static INT8 quantization that partitions MiniLM-L12 into 60 VAIP subgraphs and degrades ranking parity (`rho=0.159`). Use `--backend onnx-dml` on XDNA1 laptops and reserve `--backend vitisai-xdna2` for XDNA2 (Strix Halo) native BF16/FP16 hardware.

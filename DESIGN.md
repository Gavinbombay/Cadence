# Cadence Design

## Architectural Boundaries

Cadence separates **retrieval reranking** from **generative inference** across hardware accelerators on a single local machine:

- **Reranking plane (`cadence_rerank_server.py`)**: Pure Python stdlib `ThreadingHTTPServer` + `numpy` + `tokenizers` + a single pluggable runtime (`OpenVINO`, `ONNX Runtime DirectML`, `ONNX Runtime CPU`, or `VitisAI EP`). Zero web framework dependencies and zero outbound network calls.
- **Generation plane (`AMD Lemonade Server`)**: OpenAI-compatible local LLM server (`http://127.0.0.1:13305/api/v1`) consuming only the compact top-k context selected by Cadence.
- **Memory client (`examples/lemonade_memory_demo.py`)**: Stateless orchestrator that connects the two loopback services using standard HTTP and the official `openai` Python client.

## Core Invariants

1. **Zero discrete GPU VRAM for reranking**: On Intel Core Ultra (NPU FP16) and AMD Ryzen 9 8945H (Radeon 780M DirectML), Cadence allocates `0 MiB` on any discrete GPU.
2. **Loopback-only default bind**: `--host` defaults to `127.0.0.1` so the reranker is never accidentally exposed on a LAN interface.
3. **Bounded request surface**: Request payloads are capped at `2 MiB` and strictly validated (`query` non-empty string, `documents` non-empty list of strings or `{"text": str}`).
4. **Static-shape NPU compatibility**: NPU backends always pad chunks to `[static_batch, max_length]` (`[20, 384]`) so compiled static graphs execute without dynamic-shape recompilation.
5. **Calibrated teacher logit alignment**: Cadence v1.0 weights carry baked affine calibration (`classifier` head scale and bias) aligned to `BAAI/bge-reranker-v2-m3` validation logits, preserving downstream score thresholds.

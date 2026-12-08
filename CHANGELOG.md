# Changelog

All notable changes to Cadence are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-08

### Added
- **Cadence v2.0 (`cadence-reranker-v2`, 512-token context):** 33.36M MiniLM-L12 cross-encoder (`v2i_blend65_v8_v2a` calibrated blend distilled from `BAAI/bge-reranker-v2-m3`) supporting full `512`-token pairs for long conversational and behavioral memory logs.
- **Intel NPU 4-Bucket Execution (`--npu-per-doc-buckets 128,256,384,512`):** Compiles `B=1` OpenVINO FP16 NPU buckets from `ov_fp16/` with persistent blob caching (`0.477 s` warm startup), cutting LoCoMo compile latency **`4.8x`** (`1207 ms -> 251 ms`) and running **`2.48x` faster than CPU FP16** with `1.0000` Spearman rank parity.
- Added `openvino-gpu` and `openvino-cpu` backend options alongside `openvino-npu`, `onnx-dml`, `onnx-cpu`, and `vitisai-xdna2` so rigs without an NPU can run Cadence v2.0 on iGPU or plain CPU.
- Offline CI workflow (`.github/workflows/ci.yml`), community templates, and Cadence v2.0 tournament chart (`docs/assets/cadence-v2-tournament.png`).

### Changed
- Raised default `--max-length` from `384` to `512` and default `--model-name` to `cadence-v2.0-minilm-l12` while preserving full backwards compatibility with `cadence-reranker-v1` bundles.

## [1.0.0] - 2026-12-04

### Added
- Initial public release of Cadence (`33.36M` distilled `MiniLM-L12` cross-encoder reranker, `63 MB` FP16 weights).
- Loopback-only `/v1/rerank`, `/v1/models`, and `/health` HTTP server (`cadence_rerank_server.py`) with `2 MiB` request body cap and zero runtime outbound network calls.
- Multi-backend inference support: OpenVINO Intel NPU (`openvino-npu`, static FP16 `[20, 384]`), ONNX Runtime DirectML (`onnx-dml`), ONNX Runtime CPU (`onnx-cpu`), and staged AMD XDNA2 VitisAI (`vitisai-xdna2`).
- End-to-end AMD Lemonade Server memory QA example (`examples/lemonade_memory_demo.py`) and verified run artifact (`artifacts/a15_lemonade_live_demo.json`).
- Architecture and verification docs (`DESIGN.md`, `HOW-IT-WORKS.md`, `AUDIT.md`, `docs/SECURITY.md`, `NOTICE`).

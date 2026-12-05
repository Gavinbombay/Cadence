# Changelog

All notable changes to Cadence are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Offline CI workflow (`.github/workflows/ci.yml`) covering Python bytecode compilation, CLI `--help` verification, JSON artifact validation, and loopback HTTP handler smoke tests.
- Community templates (`CONTRIBUTING.md`, root `SECURITY.md`, GitHub issue forms, and pull request template).
- Top-of-fold 3-command quickstart with `uv` / `uvx` one-liners, thin Python client example, and prominent links to Hugging Face weights and [Thaladex](https://github.com/Gavinbombay/Thaladex).

## [1.0.0] - 2026-12-04

### Added
- Initial public release of Cadence (`33.36M` distilled `MiniLM-L12` cross-encoder reranker, `63 MB` FP16 weights).
- Loopback-only `/v1/rerank`, `/v1/models`, and `/health` HTTP server (`cadence_rerank_server.py`) with `2 MiB` request body cap and zero runtime outbound network calls.
- Multi-backend inference support: OpenVINO Intel NPU (`openvino-npu`, static FP16 `[20, 384]`), ONNX Runtime DirectML (`onnx-dml`), ONNX Runtime CPU (`onnx-cpu`), and staged AMD XDNA2 VitisAI (`vitisai-xdna2`).
- End-to-end AMD Lemonade Server memory QA example (`examples/lemonade_memory_demo.py`) and verified run artifact (`artifacts/a15_lemonade_live_demo.json`).
- Architecture and verification docs (`DESIGN.md`, `HOW-IT-WORKS.md`, `AUDIT.md`, `docs/SECURITY.md`, `NOTICE`).

<p align="center"><img src="docs/assets/cadence-mark.png" alt="Cadence mark: teal prism diamond with amber cadence pulse" width="88"></p>

# Cadence

### Thirty-three million parameters. Zero GPU.

[![License: Apache License 2.0](docs/badges/license.svg)](LICENSE)
[![Build: 4/4 verified + hygiene PASS](docs/badges/build.svg)](#quickstart)
[![Security audit: Hygiene PASS, audit tracked](docs/badges/security-audit.svg)](AUDIT.md)

![Warm amber and teal optical signal pulses across a dark architectural silicon grid](docs/assets/cadence-hero.jpg)

**Cadence is a 33M-parameter cross-encoder reranker (`63 MB` FP16) and loopback `/v1/rerank` HTTP server that offloads Stage-2 memory retrieval onto NPUs and integrated accelerators with `0 MiB` discrete GPU VRAM, `+6.5 W` NPU load delta (`6.1x` lower than 568M iGPU), and `+4.93 pp` higher 2-benchmark retrieval accuracy (`60.88%` vs `55.95%`).**

Built as the Stage-2 reranker companion to [Thaladex](https://github.com/Gavinbombay/Thaladex) and local OpenAI-compatible runtimes such as AMD Lemonade Server, with pre-exported PyTorch, ONNX FP32, and OpenVINO FP16 weights published on Hugging Face ([`Gavinbombay/cadence-reranker-v2`](https://huggingface.co/Gavinbombay/cadence-reranker-v2) for v2.0 512-token 4-bucket NPU, and [`Gavinbombay/cadence-reranker-v1`](https://huggingface.co/Gavinbombay/cadence-reranker-v1) for v1.0).

[3-Command Quickstart](#3-command-quickstart) · [For AI agents](#for-ai-agents) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [HF Weights](https://huggingface.co/Gavinbombay/cadence-reranker-v1) · [Thaladex](https://github.com/Gavinbombay/Thaladex) · [How it works](HOW-IT-WORKS.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md)

## What's New in Cadence v2.0

![Cadence v2.0 Tournament and NPU Bucketing](docs/assets/cadence-v2-tournament.png)

- **Full 512-Token Context (`v2i_blend65_v8_v2a`):** Extends context from `384` to `512` tokens so long multi-session and behavioral agent logs are no longer truncated at rerank time.
- **Intel NPU 4-Bucket Execution (`128,256,384,512`, `0 MB` GPU VRAM):** Cuts LoCoMo compile latency **`4.8x`** (`1207 ms -> 251 ms`), runs **`2.48x` faster than CPU FP16** with **`1.0000` Spearman rank parity**, and warms from OpenVINO cache in **`0.477 s`**.
- **No NPU? You're Not Left Out:** Run `--backend openvino-gpu`, `--backend openvino-cpu`, `--backend onnx-dml`, or `--backend onnx-cpu` on any iGPU or plain CPU with any local AI service.
- **Matched `Thaladex v0.4.0` Parity:** On `Qwen3-30B-A3B-Instruct`, 33M Cadence v2.0 on Intel NPU (`56.23%`) lands within **`0.25 pp`** of the 17x larger `568M` `bge-reranker-v2-m3` on iGPU (`56.48%`) while running `182 ms` faster on LongMemEval p50.
- **Gemma 4 12B Q8_0 Lift (`Thaladex v0.4.0`):** Turning on Cadence v2.0 NPU lifts LongMemEval **`+13.3 pp`** (`41.7% -> 55.0%`), CL-bench-Life 27 to **`71.3%`** (`+3.7 pp`), and Behavioral Logs **`+10.8 pp`** (`48.9% -> 59.7%`).

| NPU Bucket (`B=1`, FP16) | Intel NPU (20 docs) | Per-Doc Latency | CPU FP16 (20 docs) | NPU Speedup | Rank Parity |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `S=128` | `122.4 ms` | `6.12 ms/doc` | `~295 ms` | `2.41x` | `1.0000` Spearman |
| `S=256` | `274.2 ms` | `13.71 ms/doc` | `~620 ms` | `2.26x` | `1.0000` Spearman |
| `S=384` | `417.0 ms` | `20.85 ms/doc` | `~1,020 ms` | `2.45x` | `1.0000` Spearman |
| `S=512` | `592.2 ms` | `29.61 ms/doc` | `1,471.5 ms` | **`2.48x`** | `1.0000` Spearman |

## 3-Command Quickstart

Run Cadence locally with `uv` / `uvx` (or `pipx run`) and zero discrete GPU VRAM:

```sh
# 1. Fetch pre-exported weights from Hugging Face (uvx or pipx run)
uvx --from huggingface_hub hf download Gavinbombay/cadence-reranker-v2 --local-dir ./models/cadence-v2.0

# 2. Start the loopback /v1/rerank server (backends: openvino-npu | onnx-dml | onnx-cpu)
uv run --with-requirements requirements.txt cadence_rerank_server.py   --model-dir ./models/cadence-v2.0 --backend openvino-npu --npu-per-doc-buckets 128,256,384,512 --max-length 512 --port 18648

# 3. Call /v1/rerank over loopback
curl -s http://127.0.0.1:18648/v1/rerank   -H "Content-Type: application/json"   -d '{"query":"preferred coffee roast","documents":["User switched to light roast Ethiopian beans.","Weather is mild today."],"top_n":1}'
```

Thin Python client (stdlib only):

```python
import json, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:18648/v1/rerank",
    data=json.dumps({"query": "preferred coffee roast", "documents": ["User switched to light roast Ethiopian beans.", "Weather is mild today."], "top_n": 1}).encode(),
    headers={"Content-Type": "application/json"},
)
print(json.loads(urllib.request.urlopen(req, timeout=10).read())["results"])
```

## Features

- **Zero discrete GPU VRAM**: Runs Stage-2 cross-encoder reranking on OpenVINO Intel NPU (`FP16`, static `[20, 384]`), DirectML integrated GPU, or CPU so discrete GPU memory remains free for LLM inference.
- **17x smaller than 568M baselines**: Distilled from `BAAI/bge-reranker-v2-m3` (`568M`) onto `MiniLM-L12` (`33.36M`) with `63 MB` FP16 weights and zero benchmark test-set overlap.
- **Lower power draw under load**: Measured via host RAPL on a 20-document batch, Intel NPU FP16 adds `+6.5 W` above idle (`14.4 W` package total, `0.00 W` iGPU uncore) compared to `+39.8 W` (`47.7 W` package total) for the 568M model on integrated GPU.
- **Standard `/v1/rerank` contract**: Loopback-only HTTP server (`127.0.0.1:18648`) with strict `2 MiB` request body limits, deterministic batching, and zero outbound runtime network calls.
- **Native AMD Lemonade integration**: Includes a runnable end-to-end memory QA example (`examples/lemonade_memory_demo.py`) connecting Cadence `/v1/rerank` to AMD Lemonade Server (`http://127.0.0.1:13305/api/v1/chat/completions`).
- **Pre-exported model formats**: Published on Hugging Face (`Gavinbombay/cadence-reranker-v1`) with PyTorch FP16 safetensors, FP32 ONNX, and static OpenVINO FP16 IR artifacts.

## For AI agents

- Call `GET http://127.0.0.1:18648/health` before submitting rerank batches to confirm backend readiness and active device.
- Send `POST http://127.0.0.1:18648/v1/rerank` with JSON `{"query": "...", "documents": ["..."], "top_n": 5}`.
- Keep payloads under `2 MiB` and pass candidate passages already bounded by Stage-1 hybrid retrieval (typically 20 to 48 documents).
- Consume `results[].index` and `results[].relevance_score` directly; scores are calibrated logits aligned to `bge-reranker-v2-m3`.

| Endpoint | Method | Purpose | Notes |
| --- | --- | --- | --- |
| `/health` | `GET` | Server and backend readiness | Returns active backend, device, and model path |
| `/v1/rerank` | `POST` | Cross-encoder document reranking | Loopback-only, `2 MiB` body cap, sorted descending |
| `/api/v1/chat/completions` | `POST` | Local LLM generation (AMD Lemonade) | External OpenAI-compatible runtime on `127.0.0.1:13305` |

## Architecture

```mermaid
flowchart LR
    Query["User / Agent Query"] --> Stage1["Stage-1 Hybrid Retrieval (FTS5 + Vector)"]
    Stage1 -->|"Top-N Candidates"| Rerank["Cadence v1.0 (/v1/rerank, 33M)"]
    Rerank -->|"OpenVINO NPU / DirectML / CPU"| TopK["Top-K Reranked Context"]
    TopK -->|"OpenAI /api/v1/chat/completions"| Lemonade["AMD Lemonade Server (Local LLM)"]
    Lemonade --> Answer["Grounded Local Response"]
```

## Benchmarks

### Retrieval Accuracy (Thaladex v0.3.3, `Qwen3-30B-A3B-Instruct`)

Evaluated apples-to-apples on clean `Thaladex v0.3.3` (`profiles_standard`, `reader_profile=auto`, `episode_decay=0.88`) across LoCoMo (`93` QA) and LongMemEval (`60` QA):

| Model | Params | Hardware Backend | LoCoMo (93 QA) | LongMemEval (60 QA) | 2-Bench Avg | Delta vs 568M GPU |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **Cadence v1.0** | **33M** | **Intel Core Ultra NPU (FP16)** | 63.44% | **58.33%** | **60.88%** | **+4.93 pp** |
| Cadence v11 | 278M | Intel Core Ultra NPU (FP16) | **64.52%** | 51.67% | 58.09% | +2.14 pp |
| Cadence v13 | 568M | Intel Core Ultra NPU (FP16) | 62.37% | 53.33% | 57.85% | +1.90 pp |
| Cadence v12 | 278M | Intel Core Ultra NPU (FP16) | 62.37% | 51.67% | 57.02% | +1.07 pp |
| Stock `bge-reranker-v2-m3` | 568M | Intel Arc 140T iGPU (FP16) | 60.22% | 51.67% | 55.95% | baseline |
| Stock `bge-reranker-v2-m3` | 568M | Intel Core Ultra NPU (FP16) | 59.14% | 50.00% | 54.57% | -1.38 pp |

### Power and Latency (20-Document Batch, `seq=384`)

Measured on the same Intel Core Ultra host via Linux RAPL (`7.89 W` host idle):

| Model & Backend | p50 Latency | Package Power | Delta Above Idle | iGPU Uncore Power |
| --- | ---: | ---: | ---: | ---: |
| Stock `bge-reranker-v2-m3` (568M, Arc 140T iGPU) | 42.5 ms | 47.70 W | +39.81 W | 20.49 W |
| **Cadence v1.0 (33M, Intel NPU FP16)** | **525.8 ms** | **14.40 W** | **+6.51 W (6.1x lower)** | **0.00 W** |

### Cross-Hardware Profiling (Cadence v1.0, `[20, 384]`)

| Hardware Backend | Runtime & Precision | p50 Latency | Spearman vs FP32 | Discrete VRAM | Status |
| --- | --- | ---: | ---: | ---: | --- |
| NVIDIA RTX 4060 Laptop | ONNX DirectML (FP32) | 133.8 ms | 1.0000 | +176 MiB | Reference |
| **Intel Core Ultra NPU** | **OpenVINO Static (FP16)** | **529.7 ms** | **0.9982** | **0 MiB** | **Verified** |
| **AMD Radeon 780M iGPU** | **ONNX DirectML (FP32)** | **1,210.1 ms** | **1.0000** | **0 MiB** | **Verified** |
| AMD Ryzen 9 8945H CPU | ONNX Runtime (FP32) | 1,230.2 ms | 1.0000 | 0 MiB | Verified |
| AMD Ryzen 9 8945H XDNA1 NPU | Ryzen AI 1.9.0 VitisAI (INT8) | 2,006.5 ms | 0.1593 | 0 MiB | Unsupported (CNN-only) |

Live profiling on AMD Hawk Point XDNA1 (`Ryzen 9 8945H`, Ryzen AI `1.9.0`) confirmed CNN NPU execution (`398/400` ops on AMD's official CNN test), while 12-layer BERT/MiniLM graphs partition into 60 VAIP subgraphs with severe INT8 rank degradation (`rho=0.1593` on NPU vs `rho=0.9056` on CPU for the same quantized ONNX). Ryzen AI `1.9.0` restricts Hawk Point XDNA1 to CNN INT8 and ships Transformer dynamic-dispatch kernels (`strx/base.xclbin`, BF16/A16W8) exclusively for XDNA2 (`Ryzen AI 300/400`).

### Live AMD Lemonade End-to-End Verification

Verified on AMD Ryzen 9 8945H running portable AMD Lemonade Server `v2026.49.0` (`Qwen3-4B-Instruct-2507-GGUF`) paired with Cadence v1.0 (`onnx-dml`, Radeon 780M iGPU, `0 MiB` discrete VRAM) over 4 multi-session memory QA queries (`artifacts/a15_lemonade_live_demo.json`):

| Metric | Measured Result |
| --- | --- |
| Multi-session QA accuracy | 4/4 (knowledge update, preference update, multi-hop, temporal) |
| Avg Cadence v1.0 rerank latency (20 turns -> top-5) | `1,237.27 ms` |
| Avg AMD Lemonade LLM latency | `468.45 ms` |
| Avg AMD Lemonade generation throughput | `62.46 tok/s` |

## Quickstart

### 1. Install dependencies

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Cadence v1.0 weights

```sh
pip install huggingface_hub
hf download Gavinbombay/cadence-reranker-v1 --local-dir ./models/cadence-v1.0
```

### 3. Start AMD Lemonade Server (`v2026.49.0`)

```sh
lemond.exe --host 127.0.0.1 --port 13305 --no-broadcast
lemonade.exe --host 127.0.0.1 --port 13305 pull Qwen3-4B-Instruct-2507-GGUF
lemonade.exe --host 127.0.0.1 --port 13305 load Qwen3-4B-Instruct-2507-GGUF
```

### 4. Start the Cadence `/v1/rerank` server

```sh
# Intel Core Ultra NPU (OpenVINO static FP16 [20, 384]):
python cadence_rerank_server.py \
  --model-dir ./models/cadence-v1.0 \
  --backend openvino-npu \
  --port 18648

# AMD Radeon 780M iGPU (Windows DirectML, 0 MiB discrete VRAM):
python cadence_rerank_server.py \
  --model-dir ./models/cadence-v1.0 \
  --backend onnx-dml \
  --dml-device-id 1 \
  --port 18648

# AMD XDNA2 NPU (Ryzen AI 300/400, VitisAI EP with strx/base.xclbin):
python cadence_rerank_server.py \
  --model-dir ./models/cadence-v1.0 \
  --backend vitisai-xdna2 \
  --xclbin strx/base.xclbin \
  --port 18648
```

### 5. Health check and end-to-end demo

```sh
curl -s http://127.0.0.1:18648/health
python examples/lemonade_memory_demo.py \
  --rerank-url http://127.0.0.1:18648/v1/rerank \
  --lemonade-url http://127.0.0.1:13305/api/v1 \
  --model Qwen3-4B-Instruct-2507-GGUF
```

## Capability status

| Capability | Status | Evidence |
| --- | --- | --- |
| Intel Core Ultra NPU (`openvino-npu`) | Proven | `529.7 ms` / 20 docs, `rho=0.9982`, `+6.51 W` delta, `60.88%` Thaladex v0.3.3 |
| AMD Lemonade + Radeon 780M (`onnx-dml`) | Proven | Live 4/4 memory QA on Ryzen 9 8945H (`62.46 tok/s`, `0 MiB` discrete VRAM) |
| Cross-platform CPU (`onnx-cpu`) | Proven | `1,230.2 ms` / 20 docs, `rho=1.0000` |
| AMD XDNA1 NPU (Hawk Point / Phoenix) | Unsupported | CNN/INT8-only hardware fragments MiniLM-L12 into 60 subgraphs (`rho=0.1593`) |
| AMD XDNA2 NPU (`vitisai-xdna2`) | Staged | `strx/base.xclbin` VitisAI EP path implemented; pending XDNA2 hardware test |

## Security notes

`cadence_rerank_server.py` binds strictly to loopback (`127.0.0.1:18648`), enforces a `2 MiB` POST body limit, and makes zero outbound network calls at runtime. See [docs/SECURITY.md](docs/SECURITY.md) for trust boundaries and private vulnerability reporting.

## Security audit

Pre-release hygiene (`crew-scan.py`) passes with `0` raw hits, `0` unruled hits, and `0` namegrep hits. Full audit status is tracked in [AUDIT.md](AUDIT.md).

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for third-party model and runtime attributions.

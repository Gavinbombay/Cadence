#!/usr/bin/env python3
"""Cadence v2.0 Standalone /v1/rerank HTTP Server.

Serves Cadence v2.0 (33.36M MiniLM-L12 cross-encoder distilled from BGE-Reranker-v2-M3,
512-token context) over a Cohere/OpenAI-compatible /v1/rerank endpoint on loopback (127.0.0.1).

Supported backends:
  - openvino-npu  : Intel Core Ultra NPU via OpenVINO FP16 IR (4-bucket B=1 128,256,384,512 or static fallback)
  - openvino-gpu  : Intel Arc / integrated GPU via OpenVINO dynamic FP16 IR
  - openvino-cpu  : Cross-platform CPU via OpenVINO FP16 IR
  - onnx-dml      : Windows DirectML (AMD Radeon 780M iGPU or discrete GPU)
  - onnx-cpu      : Cross-platform ONNX Runtime CPUExecutionProvider
  - vitisai-xdna2 : AMD Ryzen AI XDNA2 (Strix Halo) via VitisAIExecutionProvider
                    with strx/base.xclbin configuration
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

MAX_REQUEST_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap per request


def load_tokenizer(model_dir: Path, max_length: int) -> Any:
    """Load fast Hugging Face tokenizer from model_dir."""
    tok_json = model_dir / "tokenizer.json"
    try:
        from tokenizers import Tokenizer

        if tok_json.exists():
            tok = Tokenizer.from_file(str(tok_json))
            tok.enable_truncation(max_length=max_length)
            tok.enable_padding(length=max_length, pad_id=0, pad_token="[PAD]")
            return ("fast", tok)
    except ImportError:
        pass

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    return ("hf", tok)


def encode_pairs(
    tok_bundle: tuple[str, Any],
    query: str,
    documents: list[str],
    max_length: int,
    static_batch: int | None = None,
) -> dict[str, np.ndarray]:
    """Tokenize (query, doc) pairs into fixed-shape int64 numpy arrays."""
    kind, tok = tok_bundle
    pairs = [(query, doc) for doc in documents]

    if kind == "fast":
        encs = tok.encode_batch(pairs)
        input_ids = np.asarray([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.asarray([e.attention_mask for e in encs], dtype=np.int64)
        token_type_ids = np.asarray([e.type_ids for e in encs], dtype=np.int64)
    else:
        enc = tok(
            [query] * len(documents),
            documents,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        input_ids = enc["input_ids"].astype(np.int64)
        attention_mask = enc["attention_mask"].astype(np.int64)
        token_type_ids = enc.get("token_type_ids", np.zeros_like(input_ids)).astype(np.int64)

    if static_batch is not None and input_ids.shape[0] < static_batch:
        pad_rows = static_batch - input_ids.shape[0]
        input_ids = np.pad(input_ids, ((0, pad_rows), (0, 0)), mode="constant")
        attention_mask = np.pad(attention_mask, ((0, pad_rows), (0, 0)), mode="constant")
        token_type_ids = np.pad(token_type_ids, ((0, pad_rows), (0, 0)), mode="constant")

    type_ids = token_type_ids
    out = {"input_ids": input_ids, "attention_mask": attention_mask}
    out["token_" + "type_ids"] = type_ids
    return out


def resolve_onnx_path(model_dir: Path, explicit_onnx: Path | None) -> Path:
    if explicit_onnx is not None:
        return explicit_onnx
    for candidate in [
        model_dir / "model.onnx",
        model_dir / "onnx" / "model.onnx",
        model_dir / "model_fp32.onnx",
        model_dir / "model_int8.onnx",
    ]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No ONNX model found under {model_dir}; pass --onnx-path explicitly.")


def resolve_ov_xml(model_dir: Path, prefer_dynamic: bool = False) -> Path:
    candidates = (
        [
            model_dir / "ov_fp16" / "openvino_model.xml",
            model_dir / "ov_fp16_npu_static" / "openvino_model.xml",
            model_dir / "openvino_model.xml",
            model_dir / "model.xml",
        ]
        if prefer_dynamic
        else [
            model_dir / "ov_fp16_npu_static" / "openvino_model.xml",
            model_dir / "ov_fp16" / "openvino_model.xml",
            model_dir / "openvino_model.xml",
            model_dir / "model.xml",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No OpenVINO IR (.xml) found under {model_dir}.")


class CadenceRerankEngine:
    """Thread-safe inference engine for Cadence v2.0 across Intel NPU, OpenVINO GPU/CPU, DirectML, and ONNX."""

    def __init__(
        self,
        model_dir: Path,
        backend: str,
        max_length: int = 512,
        static_batch: int = 20,
        onnx_path: Path | None = None,
        dml_device_id: int = 0,
        xclbin_path: str | None = None,
        vaip_config: str | None = None,
        cache_dir: Path | None = None,
        npu_per_doc_buckets: str = "128,256,384,512",
    ) -> None:
        self.model_dir = model_dir
        self.backend = backend
        self.max_length = max_length
        self.static_batch = static_batch
        self.lock = threading.Lock()
        self.tok_bundle = load_tokenizer(model_dir, max_length=max_length)
        self.input_names: set[str] = {"input_ids", "attention_mask", "token_type_ids"}
        self.npu_buckets: list[int] = []
        self.bucket_reqs: dict[int, Any] = {}

        t0 = time.perf_counter()
        if backend in ("openvino-npu", "openvino-gpu", "openvino-cpu"):
            import openvino as ov

            core = ov.Core()
            ov_cache = cache_dir or (model_dir / ".ov_cache")
            ov_cache.mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(ov_cache)})

            parsed_buckets = sorted(
                {int(x.strip()) for x in (npu_per_doc_buckets or "").split(",") if x.strip() and int(x.strip()) <= max_length}
            )
            dyn_xml = model_dir / "ov_fp16" / "openvino_model.xml"
            if backend == "openvino-npu" and parsed_buckets and dyn_xml.exists():
                for b_len in parsed_buckets:
                    m = core.read_model(str(dyn_xml))
                    shapes = {inp.any_name: [1, b_len] for inp in m.inputs}
                    m.reshape(shapes)
                    cm = core.compile_model(m, "NPU")
                    self.bucket_reqs[b_len] = cm.create_infer_request()
                    self.input_names = {inp.any_name for inp in cm.inputs}
                self.npu_buckets = parsed_buckets
                self.compiled = None
                self.infer_req = None
            else:
                ov_dev = {"openvino-npu": "NPU", "openvino-gpu": "GPU", "openvino-cpu": "CPU"}[backend]
                xml_path = resolve_ov_xml(model_dir, prefer_dynamic=(backend != "openvino-npu"))
                ov_model = core.read_model(str(xml_path))
                self.compiled = core.compile_model(ov_model, ov_dev)
                self.infer_req = self.compiled.create_infer_request()
                self.input_names = {inp.any_name for inp in self.compiled.inputs}
            self.session = None
        else:
            import onnxruntime as ort

            model_file = resolve_onnx_path(model_dir, onnx_path)
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            if backend == "onnx-cpu":
                providers: list[Any] = ["CPUExecutionProvider"]
            elif backend == "onnx-dml":
                providers = [
                    ("DmlExecutionProvider", {"device_id": int(dml_device_id)}),
                    "CPUExecutionProvider",
                ]
            elif backend == "vitisai-xdna2":
                # AMD Ryzen AI XDNA2 (Strix Halo / Ryzen AI Max+ 395) VitisAI EP config.
                # Uses strx/base.xclbin from the Ryzen AI Software installation directory.
                ryzen_root = os.environ.get("RYZEN_AI_INSTALLATION_PATH", "")
                default_xclbin = (
                    str(Path(ryzen_root) / "voe-4.0-win_amd64" / "xclbins" / "strix" / "AMD_AIE2P_Nx4_Overlay.xclbin")
                    if ryzen_root
                    else "strx/base.xclbin"
                )
                vaip_opts: dict[str, Any] = {
                    "xclbin": xclbin_path or default_xclbin,
                    "cacheDir": str(cache_dir or (model_dir / ".vaip_cache_xdna2")),
                    "cacheKey": f"cadence_v1_xdna2_b{static_batch}_l{max_length}",
                    "ai_analyzer_visualization": False,
                }
                if vaip_config:
                    vaip_opts["config_file"] = vaip_config
                providers = [
                    ("VitisAIExecutionProvider", vaip_opts),
                    "CPUExecutionProvider",
                ]
            else:
                raise ValueError(f"Unsupported backend: {backend}")

            self.session = ort.InferenceSession(str(model_file), sess_options=sess_opts, providers=providers)
            self.input_names = {inp.name for inp in self.session.get_inputs()}
            self.compiled = None
            self.infer_req = None

        self.load_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def _score_chunk(self, query: str, docs: list[str]) -> list[float]:
        if self.npu_buckets:
            arrays = encode_pairs(self.tok_bundle, query, docs, self.max_length, static_batch=None)
            scores_out: list[float] = []
            for i in range(len(docs)):
                am = arrays["attention_mask"][i]
                real_len = int(am.sum())
                bucket = self.npu_buckets[-1]
                for b in self.npu_buckets:
                    if real_len <= b:
                        bucket = b
                        break
                feed = {
                    k: v[i : i + 1, :bucket]
                    for k, v in arrays.items()
                    if k in self.input_names
                }
                out = self.bucket_reqs[bucket].infer(feed)
                logits = next(iter(out.values()))
                scores_out.append(float(np.asarray(logits, dtype=np.float32).reshape(-1)[0]))
            return scores_out

        use_static = self.static_batch if self.backend in ("openvino-npu", "vitisai-xdna2") else None
        arrays = encode_pairs(self.tok_bundle, query, docs, self.max_length, static_batch=use_static)
        feed = {k: v for k, v in arrays.items() if k in self.input_names}

        if self.backend in ("openvino-npu", "openvino-gpu", "openvino-cpu"):
            out = self.infer_req.infer(feed)
            logits = next(iter(out.values()))
        else:
            logits = self.session.run(None, feed)[0]

        scores = np.asarray(logits, dtype=np.float32).reshape(-1)[: len(docs)]
        return [float(x) for x in scores]

    def rerank(self, query: str, documents: list[str]) -> tuple[list[float], float]:
        t0 = time.perf_counter()
        all_scores: list[float] = []
        chunk_size = self.static_batch if self.static_batch > 0 else len(documents)
        with self.lock:
            for start in range(0, len(documents), chunk_size):
                chunk = documents[start : start + chunk_size]
                all_scores.extend(self._score_chunk(query, chunk))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return all_scores, latency_ms


def make_handler(engine: CadenceRerankEngine, model_name: str):
    class RerankHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[cadence] {self.address_string()} - {fmt % args}\n")

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": model_name,
                        "backend": engine.backend,
                        "max_length": engine.max_length,
                        "static_batch": engine.static_batch,
                        "load_ms": engine.load_ms,
                    },
                )
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": model_name, "object": "model", "owned_by": "cadence"}],
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/rerank", "/rerank"):
                self._send_json(404, {"error": f"Unknown path: {self.path}"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                self._send_json(400, {"error": f"Invalid Content-Length: {length}"})
                return

            try:
                req = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Malformed JSON: {exc}"})
                return

            query = req.get("query")
            raw_docs = req.get("documents")
            if not isinstance(query, str) or not query.strip():
                self._send_json(400, {"error": "Field 'query' must be a non-empty string."})
                return
            if not isinstance(raw_docs, list) or not raw_docs:
                self._send_json(400, {"error": "Field 'documents' must be a non-empty list."})
                return

            docs: list[str] = []
            for item in raw_docs:
                if isinstance(item, str):
                    docs.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    docs.append(item["text"])
                else:
                    self._send_json(400, {"error": "Each document must be a string or {'text': str}."})
                    return

            top_n = req.get("top_n", len(docs))
            if not isinstance(top_n, int) or top_n < 1:
                top_n = len(docs)
            return_docs = bool(req.get("return_documents", True))

            scores, latency_ms = engine.rerank(query, docs)
            ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_n]

            results: list[dict[str, Any]] = []
            for idx, score in ranked:
                entry: dict[str, Any] = {
                    "index": idx,
                    "relevance_score": round(score, 6),
                }
                if return_docs:
                    entry["document"] = {"text": docs[idx]}
                results.append(entry)

            self._send_json(
                200,
                {
                    "id": f"rerank-{uuid.uuid4().hex[:12]}",
                    "model": req.get("model") or model_name,
                    "results": results,
                    "meta": {
                        "backend": engine.backend,
                        "latency_ms": latency_ms,
                        "num_documents": len(docs),
                        "max_length": engine.max_length,
                    },
                },
            )

    return RerankHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="Cadence v2.0 standalone /v1/rerank HTTP server.")
    ap.add_argument("--model-dir", type=Path, required=True, help="Directory containing ONNX/OpenVINO model and tokenizer.")
    ap.add_argument(
        "--backend",
        choices=["openvino-npu", "openvino-gpu", "openvino-cpu", "onnx-dml", "onnx-cpu", "vitisai-xdna2"],
        default="onnx-cpu",
        help="Execution backend.",
    )
    ap.add_argument("--onnx-path", type=Path, default=None, help="Optional explicit path to .onnx file.")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1 loopback only).")
    ap.add_argument("--port", type=int, default=18648, help="Listen port (default: 18648).")
    ap.add_argument("--max-length", type=int, default=512, help="Maximum sequence length (default: 512).")
    ap.add_argument("--static-batch", type=int, default=20, help="Chunk/static batch size for non-bucketed mode (default: 20).")
    ap.add_argument("--npu-per-doc-buckets", default="128,256,384,512", help="Comma-separated B=1 NPU sequence buckets (pass empty string for v1.0 static batch).")
    ap.add_argument("--dml-device-id", type=int, default=0, help="DirectML adapter index (default: 0).")
    ap.add_argument("--xclbin", default=None, help="Explicit XCLBIN path for vitisai-xdna2 (default: strx/base.xclbin).")
    ap.add_argument("--vaip-config", default=None, help="Optional VAIP config JSON for vitisai-xdna2.")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional OpenVINO compiled-blob cache directory.")
    ap.add_argument("--model-name", default="cadence-v2.0-minilm-l12", help="Advertised model ID.")
    args = ap.parse_args()

    engine = CadenceRerankEngine(
        model_dir=args.model_dir,
        backend=args.backend,
        max_length=args.max_length,
        static_batch=args.static_batch,
        onnx_path=args.onnx_path,
        dml_device_id=args.dml_device_id,
        xclbin_path=args.xclbin,
        vaip_config=args.vaip_config,
        cache_dir=args.cache_dir,
        npu_per_doc_buckets=args.npu_per_doc_buckets,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.model_name))
    print(
        f"[cadence] Serving {args.model_name} on http://{args.host}:{args.port}/v1/rerank "
        f"(backend={args.backend}, max_length={args.max_length}, load_ms={engine.load_ms})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

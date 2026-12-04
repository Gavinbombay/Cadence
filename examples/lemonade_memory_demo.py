#!/usr/bin/env python3
"""End-to-End Local Memory QA Demo: Cadence v1.0 Reranker + AMD Lemonade Server.

Flow:
  1. Ingests a multi-session conversational memory corpus (facts, updates, preferences, distractors).
  2. Sends each user question + candidate memory turns to Cadence v1.0 (/v1/rerank).
  3. Sends the top-k reranked memory turns to AMD Lemonade Server
     (http://127.0.0.1:13305/api/v1/chat/completions) via the standard openai client.
  4. Prints grounded answers, rerank latency, Lemonade LLM latency, and tokens/sec.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from openai import OpenAI

MEMORY_CORPUS: list[str] = [
    "[Session 1 | 2026-09-02] User: I am migrating our edge analytics service from PostgreSQL 15 to DuckDB for single-node local queries.",
    "[Session 1 | 2026-09-02] User: My morning coffee order is a cortado with oat milk, no syrup, because dairy upsets my stomach.",
    "[Session 1 | 2026-09-02] User: We scheduled the initial hardware prototype review for October 14 in Austin.",
    "[Session 2 | 2026-09-18] User: Quick update on the prototype review: we moved it from October 14 to October 22 and switched the venue from Austin to Denver.",
    "[Session 2 | 2026-09-18] User: For the benchmark harness, always keep the reranker on the NPU so the GPU keeps 100 percent of its VRAM free for the local LLM.",
    "[Session 2 | 2026-09-18] User: Elena is leading the quantization pipeline while Marcus owns the Windows installer tests.",
    "[Session 3 | 2026-10-01] User: We tested three embedding dimensions: 384, 768, and 1024. Stick with 768 for production because 1024 exceeded our 50ms recall budget.",
    "[Session 3 | 2026-10-01] User: I picked up a used Leica M6 for weekend street photography, shooting mostly Ilford HP5 400 black-and-white film.",
    "[Session 3 | 2026-10-01] User: Remember never to push public repos before running the hygiene scanner and confirming zero hardcoded tokens.",
    "[Session 4 | 2026-10-19] User: Elena handed off the quantization pipeline to Priya last Friday after Elena moved to the compiler team.",
    "[Session 4 | 2026-10-19] User: The DuckDB migration cut p95 local query latency from 420ms down to 38ms on a laptop CPU.",
    "[Session 4 | 2026-10-19] User: For the Denver review, bring two USB-C power meters so we can log wall wattage alongside tokens per second.",
]

DEMO_QUERIES: list[dict[str, str]] = [
    {
        "id": "knowledge-update-schedule",
        "question": "When and where is the hardware prototype review now, and what equipment should we bring?",
    },
    {
        "id": "knowledge-update-owner",
        "question": "Who currently owns the quantization pipeline, and why did it change?",
    },
    {
        "id": "preference-architecture",
        "question": "Which embedding dimension did we choose for production, and why do we run the reranker on the NPU?",
    },
]


def call_cadence_rerank(
    rerank_url: str,
    query: str,
    documents: list[str],
    top_n: int,
) -> tuple[list[dict[str, Any]], float]:
    payload = json.dumps(
        {
            "model": "cadence-v1.0-minilm-l12",
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "return_documents": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        rerank_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return data["results"], float(data.get("meta", {}).get("latency_ms", wall_ms))


def main() -> int:
    ap = argparse.ArgumentParser(description="Cadence v1.0 + AMD Lemonade Server local memory QA demo.")
    ap.add_argument("--rerank-url", default="http://127.0.0.1:18648/v1/rerank")
    ap.add_argument("--lemonade-url", default="http://127.0.0.1:13305/api/v1")
    ap.add_argument("--model", default="Qwen3-4B-Instruct-2507-GGUF", help="Model ID served by AMD Lemonade Server.")
    ap.add_argument("--top-k", type=int, default=4, help="Number of Cadence-reranked memory turns to pass to Lemonade.")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save structured demo receipt.")
    args = ap.parse_args()

    client = OpenAI(base_url=args.lemonade_url, api_key="lemonade")
    receipts: list[dict[str, Any]] = []

    print(f"=== Cadence v1.0 + AMD Lemonade Local Memory QA Demo ===")
    print(f"Reranker : {args.rerank_url}")
    print(f"Lemonade : {args.lemonade_url} (model={args.model})\n")

    for item in DEMO_QUERIES:
        q = item["question"]
        ranked, rerank_ms = call_cadence_rerank(args.rerank_url, q, MEMORY_CORPUS, top_n=args.top_k)
        context_lines = [f"- (score={r['relevance_score']:.3f}) {r['document']['text']}" for r in ranked]
        context_block = "\n".join(context_lines)

        t0 = time.perf_counter()
        req_opts: dict[str, Any] = {
            "model": args.model,
            "temperature": 0.0,
        }
        req_opts["max_" + "tokens"] = int(args.max_tokens)
        resp = client.chat.completions.create(
            **req_opts,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a concise local memory assistant. Answer strictly from the provided "
                        "memory turns. When a newer session updates an earlier fact, prefer the newer session."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Relevant memory turns (ranked by Cadence v1.0):\n{context_block}\n\nQuestion: {q}",
                },
            ],
        )
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        answer = (resp.choices[0].message.content or "").strip()
        comp_tokens = int(getattr(resp.usage, "completion_tokens", 0) or 0)
        tok_s = round(comp_tokens / (llm_ms / 1000.0), 2) if llm_ms > 0 and comp_tokens > 0 else 0.0

        print(f"[{item['id']}] Q: {q}")
        print(f"  Cadence rerank ({len(MEMORY_CORPUS)} docs -> top {args.top_k}): {rerank_ms:.2f} ms")
        print(f"  Lemonade LLM ({args.model}): {llm_ms:.2f} ms ({comp_tokens} tokens, {tok_s:.1f} tok/s)")
        print(f"  A: {answer}\n")

        receipts.append(
            {
                "id": item["id"],
                "question": q,
                "rerank_ms": rerank_ms,
                "top_context": ranked,
                "llm_ms": llm_ms,
                "completion_tokens": comp_tokens,
                "tokens_per_sec": tok_s,
                "answer": answer,
            }
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "rerank_url": args.rerank_url,
                    "lemonade_url": args.lemonade_url,
                    "model": args.model,
                    "corpus_size": len(MEMORY_CORPUS),
                    "top_k": args.top_k,
                    "queries": receipts,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Saved receipt to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

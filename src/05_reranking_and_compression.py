"""Lesson 05: Two-Pass Retrieval — Cross-Encoder Reranking & Contextual Compression.

Stage 1 (Fast & Rough): Hybrid search pulls top 10-50 candidates.
Stage 2 (Slow & Precise): Cross-Encoder ('cross-encoder/ms-marco-MiniLM-L-6-v2')
scores each (query, chunk) pair jointly to push the best answers to Top-1.

The Cross-Encoder portion runs 100% locally with NO API key!
Optional --llm-rerank and --compress flags demonstrate LLM reranking and compression.

Usage:
    python src/05_reranking_and_compression.py
    python src/05_reranking_and_compression.py --llm-rerank
    python src/05_reranking_and_compression.py --compress
"""

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Dict, List

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentence_transformers import CrossEncoder

from src.config import chat_completion, get_llm_client_and_model
from src.datasets import ACME_DOCUMENTS, OPS_DOCUMENTS
from src.rag_utils import LocalHybridRetriever, chunk_recursive, cross_encoder_rerank


def llm_rerank(
    question: str,
    candidates: List[Dict],
    client,
    model: str,
    top_k: int = 3,
) -> List[Dict]:
    """Ask an LLM to re-order candidate chunks by relevance (returns JSON indices)."""
    candidate_text = ""
    for i, c in enumerate(candidates):
        candidate_text += f"\n[{i}] {c['meta']['title']}: {c['chunk'][:220]}..."

    prompt = (
        f'Given the query: "{question}"\n\n'
        "Rank these documents by relevance. Return ONLY a JSON array of indices.\n"
        "Example: [2, 0, 4, 1, 3]\n\n"
        f"Documents:{candidate_text}\n\n"
        "Ranking (JSON array only):"
    )
    resp = chat_completion(client, [{"role": "user", "content": prompt}], model=model, max_tokens=100)
    try:
        match = re.search(r"\[.*?\]", resp, re.DOTALL)
        if match:
            ranking = json.loads(match.group())
            ordered = []
            seen = set()
            for rank, idx in enumerate(ranking):
                if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
                    seen.add(idx)
                    item = dict(candidates[idx])
                    item["rerank_score"] = float(len(candidates) - rank)
                    ordered.append(item)
            if ordered:
                return ordered[:top_k]
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return candidates[:top_k]


def compress_chunk(question: str, chunk: str, client, model: str) -> str:
    """Contextual Compression: extract only the sentences relevant to the question."""
    prompt = (
        "Extract ONLY the sentences or facts from the text below that directly help answer "
        "the question. Preserve exact numbers, dates, commands, and IDs. "
        "If nothing is relevant, output NONE.\n\n"
        f"Question: {question}\n\n"
        f"Text:\n{chunk}\n\n"
        "Relevant facts:"
    )
    return chat_completion(client, [{"role": "user", "content": prompt}], model=model, max_tokens=200).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-pass retrieval with Reranking & Compression.")
    parser.add_argument("--llm-rerank", action="store_true", help="Also run LLM-based reranking (needs API key).")
    parser.add_argument("--compress", action="store_true", help="Also run LLM contextual compression (needs API key).")
    args = parser.parse_args()

    all_chunks: List[str] = []
    chunk_meta: List[Dict] = []
    for doc in ACME_DOCUMENTS:
        for chunk in chunk_recursive(doc["content"], max_size=100):
            all_chunks.append(chunk)
            chunk_meta.append({"title": doc["title"], "source": doc["source"]})

    retriever = LocalHybridRetriever(all_chunks, chunk_meta)
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("[OK] Loaded local Cross-Encoder: cross-encoder/ms-marco-MiniLM-L-6-v2")

    question = "What are the known issues with ACME's authentication system?"
    candidates = retriever.hybrid_search(question, top_k=10)

    print("\n" + "=" * 70)
    print(f"Query: {question}")
    print("=" * 70)
    print("\nStage 1 — Hybrid Search (Top 6 of 10):")
    for i, c in enumerate(candidates[:6], start=1):
        print(f"  [{i}] RRF={c['rrf_score']:.4f} | {c['meta']['title']}")
        print(f"      {c['chunk'][:90].replace(chr(10), ' ')}...")

    top_ce = cross_encoder_rerank(question, candidates, reranker, top_k=3)
    print("\nStage 2 — Cross-Encoder Reranked (Top 3):")
    for i, c in enumerate(top_ce, start=1):
        print(f"  [{i}] score={c['rerank_score']:.3f} | {c['meta']['title']}")
        print(f"      {c['chunk'][:110].replace(chr(10), ' ')}...")

    if args.llm_rerank:
        client, model = get_llm_client_and_model()
        ops_chunks = [f"{d['title']}. {d['content']}" for d in OPS_DOCUMENTS]
        ops_metas = [{"id": d["id"], "title": d["title"]} for d in OPS_DOCUMENTS]
        ops_retriever = LocalHybridRetriever(ops_chunks, ops_metas)
        q_ops = "How do I debug a login failure related to token expiry or rate limiting?"
        ops_cands = ops_retriever.hybrid_search(q_ops, top_k=6)
        ops_reranked = llm_rerank(q_ops, ops_cands, client, model, top_k=3)
        print("\nLLM Reranking Demo (Ops Corpus):")
        for i, c in enumerate(ops_reranked, start=1):
            print(f"  [{i}] {c['meta']['title']}")

    if args.compress:
        client, model = get_llm_client_and_model()
        print("\nContextual Compression (stripping noise from Top-3):")
        for i, c in enumerate(top_ce, start=1):
            compressed = compress_chunk(question, c["chunk"], client, model)
            print(f"  [{i}] {c['meta']['title']} -> {compressed}")


if __name__ == "__main__":
    main()

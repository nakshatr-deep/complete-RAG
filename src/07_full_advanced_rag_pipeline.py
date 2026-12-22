"""Lesson 07: Full Advanced RAG Pipeline & Side-by-Side Comparison.

Compares:
  Approach 1: Naive RAG (Semantic search only)
  Approach 2: Hybrid RAG (Semantic + BM25 + RRF)
  Approach 3: Full Pipeline (Contextualized + Hybrid + Cross-Encoder Rerank + Citations)

Also includes the Class 7b `ops_advanced_rag` pipeline (HyDE + Cross-Encoder Rerank).

Usage:
    python src/07_full_advanced_rag_pipeline.py
    python src/07_full_advanced_rag_pipeline.py --skip-contextualize   # Faster, skips per-chunk LLM enrichment
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, List

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import chat_completion, get_llm_client_and_model
from src.datasets import ACME_DOCUMENTS, OPS_DOCUMENTS
from src.rag_utils import (
    LocalHybridRetriever,
    build_grounded_prompt,
    chunk_recursive,
    contextualize_chunk_openai_compat,
    cross_encoder_rerank,
    hyde_search_docs,
)


def run_answer(client, model: str, question: str, items: List[Dict]) -> str:
    pairs = [(item["chunk"], item["meta"]) for item in items]
    prompt = build_grounded_prompt(question, pairs)
    return chat_completion(client, [{"role": "user", "content": prompt}], model=model, temperature=0.0)


def acme_side_by_side_shootout(client, model: str, skip_contextualize: bool = False) -> None:
    """Exercise 6 from Class 7: Naive vs. Hybrid vs. Full Pipeline on a dual-difficulty query."""
    question = (
        "What is the Slack rollback command and what are the security requirements "
        "for remote workers?"
    )

    raw_chunks: List[str] = []
    chunk_meta: List[Dict] = []
    for doc in ACME_DOCUMENTS:
        for chunk in chunk_recursive(doc["content"], max_size=100):
            raw_chunks.append(chunk)
            chunk_meta.append({"title": doc["title"], "source": doc["source"]})

    raw_retriever = LocalHybridRetriever(raw_chunks, chunk_meta)
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # 1. Naive RAG (Semantic only)
    print("\n" + "=" * 70)
    print("APPROACH 1: NAIVE RAG (Semantic Only)")
    print("=" * 70)
    sem_top = [
        {"chunk": raw_chunks[idx], "meta": chunk_meta[idx], "score": sc}
        for idx, sc in raw_retriever.semantic_search(question, top_k=5)
    ]
    for i, r in enumerate(sem_top, start=1):
        print(f"  [{i}] sim={r['score']:.3f} | {r['meta']['title']}")
    print("\nAnswer:\n", run_answer(client, model, question, sem_top))

    # 2. Hybrid Search (Semantic + BM25 + RRF)
    print("\n" + "=" * 70)
    print("APPROACH 2: HYBRID SEARCH (Semantic + BM25 + RRF)")
    print("=" * 70)
    hyb_top = raw_retriever.hybrid_search(question, top_k=5)
    for i, r in enumerate(hyb_top, start=1):
        print(f"  [{i}] RRF={r['rrf_score']:.4f} | {r['meta']['title']}")
    print("\nAnswer:\n", run_answer(client, model, question, hyb_top))

    # 3. Full Pipeline (Contextual + Hybrid + Cross-Encoder Rerank)
    print("\n" + "=" * 70)
    print("APPROACH 3: FULL PIPELINE (Contextual + Hybrid + Cross-Encoder Rerank)")
    print("=" * 70)
    if skip_contextualize:
        print("(--skip-contextualize enabled: running Hybrid + Cross-Encoder on raw chunks)")
        ctx_retriever = raw_retriever
    else:
        print("Contextualizing ACME chunks (one-time ingestion step)...")
        ctx_chunks = []
        for idx, (chunk, meta) in enumerate(zip(raw_chunks, chunk_meta), start=1):
            doc = next(d for d in ACME_DOCUMENTS if d["title"] == meta["title"])
            ctx_chunks.append(contextualize_chunk_openai_compat(client, model, chunk, doc["content"], doc["title"]))
            if idx % 10 == 0:
                print(f"  {idx}/{len(raw_chunks)} done...")
        ctx_retriever = LocalHybridRetriever(ctx_chunks, chunk_meta)

    candidates = ctx_retriever.hybrid_search(question, top_k=10)
    top_reranked = cross_encoder_rerank(question, candidates, reranker, top_k=3)
    for i, r in enumerate(top_reranked, start=1):
        print(f"  [{i}] rerank={r['rerank_score']:.3f} | {r['meta']['title']}")
    print("\nAnswer:\n", run_answer(client, model, question, top_reranked))


def ops_advanced_rag(client, model: str, query: str, use_hyde: bool = True, use_rerank: bool = True) -> str:
    """Class 7b Part 2.6: HyDE / Hybrid -> Cross-Encoder Rerank -> Grounded Generation."""
    print("\n" + "=" * 70)
    print(f"OPS ADVANCED RAG | HyDE: {'ON' if use_hyde else 'OFF'} | Rerank: {'ON' if use_rerank else 'OFF'}")
    print(f"Query: {query}")
    print("=" * 70)

    chunks = [f"{d['title']}. {d['content']}" for d in OPS_DOCUMENTS]
    metas = [{"id": d["id"], "title": d["title"]} for d in OPS_DOCUMENTS]

    if use_hyde:
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        doc_embeddings = embedder.encode(chunks, normalize_embeddings=True)
        hypo, hyde_hits = hyde_search_docs(
            query, client, model, embedder, doc_embeddings, OPS_DOCUMENTS, top_k=5
        )
        print(f"HyDE hypothetical answer: {hypo[:150]}...")
        candidates = [{"chunk": f"{d['title']}. {d['content']}", "meta": d} for d, _ in hyde_hits]
    else:
        retriever = LocalHybridRetriever(chunks, metas)
        candidates = retriever.hybrid_search(query, top_k=5)

    if use_rerank:
        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        final_docs = cross_encoder_rerank(query, candidates, reranker, top_k=3)
    else:
        final_docs = candidates[:3]

    print("Final selected docs:")
    for d in final_docs:
        print(f"  - Doc {d['meta']['id']}: {d['meta']['title']}")

    answer = run_answer(client, model, query, final_docs)
    print(f"\nAnswer:\n{answer}")
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full End-to-End Advanced RAG Comparison.")
    parser.add_argument(
        "--skip-contextualize",
        action="store_true",
        help="Skip per-chunk LLM contextualization during Approach 3 for a faster run.",
    )
    args = parser.parse_args()

    client, model = get_llm_client_and_model()
    acme_side_by_side_shootout(client, model, skip_contextualize=args.skip_contextualize)
    ops_advanced_rag(
        client,
        model,
        "Our users are getting 429 errors when trying to log in during peak hours. How should we fix this?",
        use_hyde=True,
        use_rerank=True,
    )


if __name__ == "__main__":
    main()

"""Lesson 03: Hybrid Search (Dense Semantic + Sparse BM25 + RRF) & Metadata Filtering.

Runs 100% locally using SentenceTransformers ('all-MiniLM-L6-v2') + rank_bm25
with NO API key required! Also demonstrates metadata pre-filtering on ACME docs.

Usage:
    python src/03_hybrid_search.py
"""

from pathlib import Path
import sys
from typing import Dict, List

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets import ACME_DOCUMENTS, OPS_DOCUMENTS
from src.rag_utils import LocalHybridRetriever, chunk_recursive


def demo_ops_hybrid() -> None:
    """Compare Semantic vs. BM25 vs. Hybrid (RRF) on the 10-doc Ops corpus (Class 7b)."""
    chunks = [f"{d['title']}. {d['content']}" for d in OPS_DOCUMENTS]
    metas = [{"id": d["id"], "title": d["title"]} for d in OPS_DOCUMENTS]
    retriever = LocalHybridRetriever(chunks, metas)

    query = "What happens when I get a 429 error on the authentication endpoint?"
    print("\n" + "=" * 70)
    print("DEMO 1: SEMANTIC vs. BM25 vs. HYBRID (RRF) ON OPS CORPUS")
    print("=" * 70)
    print(f"Query: {query}\n")

    print("Semantic only:")
    for idx, score in retriever.semantic_search(query, top_k=3):
        print(f"  [{score:.3f}] Doc {metas[idx]['id']}: {metas[idx]['title']}")

    print("\nBM25 only:")
    for idx, score in retriever.bm25_search(query, top_k=3):
        print(f"  [{score:.3f}] Doc {metas[idx]['id']}: {metas[idx]['title']}")

    print("\nHybrid (RRF):")
    for res in retriever.hybrid_search(query, top_k=3):
        print(f"  [{res['rrf_score']:.4f}] Doc {res['meta']['id']}: {res['meta']['title']}")


def demo_acme_exact_and_filtered() -> None:
    """Retry the exact-match ACME queries that broke Naive RAG + test metadata filtering."""
    all_chunks: List[str] = []
    chunk_meta: List[Dict] = []
    for doc in ACME_DOCUMENTS:
        for chunk in chunk_recursive(doc["content"], max_size=100):
            all_chunks.append(chunk)
            chunk_meta.append(
                {
                    "title": doc["title"],
                    "source": doc["source"],
                    "year": doc["year"],
                    "quarter": doc["quarter"],
                    "department": doc["department"],
                }
            )

    retriever = LocalHybridRetriever(all_chunks, chunk_meta)

    print("\n" + "=" * 70)
    print("DEMO 2: HYBRID SEARCH FIXES EXACT DATES, COMMANDS & ACRONYMS (ACME CORP)")
    print("=" * 70)
    for q in [
        "What changed on 2024-09-15?",
        "What is the Slack command to trigger a rollback?",
        "What was the RS256 migration and when did it happen?",
    ]:
        print(f"\nQuery: {q}")
        for rank, res in enumerate(retriever.hybrid_search(q, top_k=3), start=1):
            print(f"  [{rank}] RRF={res['rrf_score']:.4f} | {res['meta']['title']}")
            print(f"      {res['chunk'][:95].replace(chr(10), ' ')}...")

    print("\n" + "=" * 70)
    print("DEMO 3: METADATA PRE-FILTERING (THE 'WHERE' CLAUSE)")
    print("=" * 70)
    q_rev = "What was total revenue and gross margin?"
    print(f"Query: '{q_rev}' with filter={{'quarter': 'Q3', 'department': 'finance'}}")
    for rank, res in enumerate(
        retriever.hybrid_search(q_rev, top_k=2, metadata_filter={"quarter": "Q3", "department": "finance"}),
        start=1,
    ):
        print(f"  [{rank}] {res['meta']['title']} ({res['meta']['quarter']}): {res['chunk'][:90]}...")


if __name__ == "__main__":
    demo_ops_hybrid()
    demo_acme_exact_and_filtered()

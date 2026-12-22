"""Lesson 04: Contextual Retrieval (Anthropic's Approach).

Prepends an LLM-generated situating context (2-3 sentences naming the document,
section, key entities, and time period) to every chunk BEFORE embedding and BM25 indexing.

Usage:
    python src/04_contextual_retrieval.py           # Uses Anthropic if ANTHROPIC_API_KEY is set
    python src/04_contextual_retrieval.py --openai  # Uses OpenAI / OpenRouter fallback
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, List

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_anthropic_client, get_llm_client_and_model
from src.datasets import ACME_DOCUMENTS, CORE_ACME_DOCUMENTS
from src.rag_utils import (
    LocalHybridRetriever,
    build_contextualization_prompt,
    chunk_recursive,
    contextualize_chunk_openai_compat,
)


def contextualize_chunk_anthropic(ant_client, chunk: str, full_doc: str, title: str) -> str:
    """Prepend Claude-generated context to a chunk before embedding."""
    resp = ant_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=150,
        messages=[{"role": "user", "content": build_contextualization_prompt(chunk, full_doc, title)}],
    )
    ctx = resp.content[0].text.strip()
    return f"{ctx}\n\n{chunk}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Anthropic Contextual Retrieval demo.")
    parser.add_argument(
        "--openai",
        action="store_true",
        help="Use OPENAI_API_KEY / OPENROUTER_API_KEY instead of ANTHROPIC_API_KEY.",
    )
    parser.add_argument(
        "--all-docs",
        action="store_true",
        help="Contextualize all 17 docs (default uses the 5 core ACME docs to keep demo fast/cheap).",
    )
    args = parser.parse_args()

    docs = ACME_DOCUMENTS if args.all_docs else CORE_ACME_DOCUMENTS

    if args.openai:
        llm_client, model = get_llm_client_and_model()
        ctx_fn = lambda c, d, t: contextualize_chunk_openai_compat(llm_client, model, c, d, t)
        print(f"[OK] Contextualizing with OpenAI-compatible model: {model}")
    else:
        ant_client = get_anthropic_client()
        ctx_fn = lambda c, d, t: contextualize_chunk_anthropic(ant_client, c, d, t)
        print("[OK] Contextualizing with Anthropic Claude (claude-sonnet-4-20250514)")

    raw_chunks: List[str] = []
    ctx_chunks: List[str] = []
    chunk_meta: List[Dict] = []

    for doc in docs:
        for chunk in chunk_recursive(doc["content"], max_size=100):
            raw_chunks.append(chunk)
            chunk_meta.append({"title": doc["title"], "source": doc["source"]})
            ctx_chunks.append(ctx_fn(chunk, doc["content"], doc["title"]))
            if len(ctx_chunks) % 5 == 0:
                print(f"  Contextualized {len(ctx_chunks)} chunks...")

    print("\n" + "=" * 70)
    print("BEFORE vs. AFTER CONTEXTUALIZATION")
    print("=" * 70)
    print("BEFORE:\n", raw_chunks[0][:200])
    print("\nAFTER:\n", ctx_chunks[0][:350])

    print("\n" + "=" * 70)
    print("CROSS-DOCUMENT QUERY TEST")
    print("=" * 70)
    retriever = LocalHybridRetriever(ctx_chunks, chunk_meta)
    query = "What is ACME's AI strategy and how does it connect to current products?"
    results = retriever.hybrid_search(query, top_k=3)
    print(f"Query: {query}\n")
    for rank, res in enumerate(results, start=1):
        print(f"[{rank}] RRF={res['rrf_score']:.4f} | {res['meta']['title']}")
        print(f"    {res['chunk'][:180].replace(chr(10), ' ')}...\n")


if __name__ == "__main__":
    main()

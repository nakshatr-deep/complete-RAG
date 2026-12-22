"""Lesson 02: Naive RAG — Build It, Then Watch It Break.

Demonstrates Level 1-2 RAG (Recursive Chunking -> Embeddings -> ChromaDB -> LLM)
on the 17-document ACME corpus, showing baseline passes and exact-match/cross-doc failures.

Usage:
    python src/02_naive_rag.py
"""

from pathlib import Path
import sys
from typing import Dict, List, Tuple

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb

from src.config import chat_completion, get_openai_client
from src.datasets import ACME_DOCUMENTS
from src.rag_utils import build_grounded_prompt, chunk_recursive


def get_embeddings(oai_client, texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    """Batch embed texts with OpenAI embeddings."""
    cleaned = [t.replace("\n", " ").strip() for t in texts]
    resp = oai_client.embeddings.create(input=cleaned, model=model)
    return [d.embedding for d in resp.data]


def build_naive_index(oai_client, max_chunk_words: int = 100):
    """Chunk all ACME documents recursively and store embeddings in ChromaDB."""
    all_chunks: List[str] = []
    chunk_meta: List[Dict] = []

    for doc in ACME_DOCUMENTS:
        for chunk in chunk_recursive(doc["content"], max_size=max_chunk_words):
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

    chroma = chromadb.Client()
    try:
        chroma.delete_collection("naive_rag")
    except Exception:
        pass

    collection = chroma.create_collection("naive_rag", metadata={"hnsw:space": "cosine"})
    embeddings = get_embeddings(oai_client, all_chunks)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(all_chunks))],
        embeddings=embeddings,
        documents=all_chunks,
        metadatas=chunk_meta,
    )
    print(f"[OK] Stored {len(all_chunks)} chunks across {len(ACME_DOCUMENTS)} docs in ChromaDB")
    return collection, all_chunks, chunk_meta


def naive_rag(oai_client, collection, question: str, k: int = 5, verbose: bool = True) -> Tuple[str, List[Dict]]:
    """Simplest RAG: semantic vector search -> stuff top-k into prompt -> generate."""
    q_emb = get_embeddings(oai_client, [question])[0]
    results = collection.query(query_embeddings=[q_emb], n_results=k)

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    if verbose:
        print(f"\n[Query] '{question}'")
        print(f"Retrieved {k} chunks:")
        for i, (doc_text, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
            print(f"  [{i}] dist={dist:.3f} | {meta['title']}")
            print(f"      {doc_text[:90].replace(chr(10), ' ')}...")

    prompt = build_grounded_prompt(question, list(zip(docs, metas)))
    answer = chat_completion(
        oai_client,
        messages=[{"role": "user", "content": prompt}],
        model="gpt-4o-mini",
        temperature=0.0,
    )
    if verbose:
        print(f"\n[Answer]\n{answer}")
    return answer, metas


def main() -> None:
    oai_client = get_openai_client()
    collection, _, _ = build_naive_index(oai_client)

    print("\n" + "=" * 70)
    print("PART A: BASELINE QUERIES THAT USUALLY PASS")
    print("=" * 70)
    naive_rag(oai_client, collection, "What was ACME's total revenue in Q3 2024?")
    naive_rag(oai_client, collection, "What is the home office stipend for remote workers?")

    print("\n" + "=" * 70)
    print("PART B: QUERIES THAT BREAK OR EXPOSE WEAK RETRIEVAL")
    print("Watch the retrieved chunks — not just the LLM's guess.")
    print("=" * 70)
    hard_queries = [
        "What changed on 2024-09-15?",
        "What is the Slack command to trigger a rollback?",
        "What was the RS256 migration and when did it happen?",
        "What is ACME's overall AI strategy and how does it connect to their current products?",
    ]
    for q in hard_queries:
        naive_rag(oai_client, collection, q)


if __name__ == "__main__":
    main()

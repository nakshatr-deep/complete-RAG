"""Lesson 06: Query Transformation — Rewriting, Multi-Query, HyDE & Step-Back.

Demonstrates all 4 query transformation techniques on the 10-doc Ops corpus
using local SentenceTransformers ('all-MiniLM-L6-v2') + OpenAI/OpenRouter LLM calls.

Usage:
    python src/06_query_transformation.py
"""

import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Tuple

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import chat_completion, get_llm_client_and_model
from src.datasets import OPS_DOCUMENTS
from src.rag_utils import hyde_search_docs


class QueryTransformerDemo:
    """Implements Rewriting, Multi-Query, HyDE, and Step-Back retrieval."""

    def __init__(self, client, model: str, docs: List[Dict]):
        self.client = client
        self.model = model
        self.docs = docs
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.doc_texts = [f"{d['title']}. {d['content']}" for d in docs]
        self.doc_embeddings = self.embedder.encode(self.doc_texts, normalize_embeddings=True)

    def semantic_search(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        scores = np.dot(self.doc_embeddings, q_emb.T).flatten()
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.docs[i], float(scores[i])) for i in top_idx]

    def rewrite_query(self, messy_query: str) -> str:
        """1. Rewriting: turn a messy/conversational query into a clean search query."""
        prompt = (
            "Rewrite the user's messy question into a concise, standalone technical search query "
            "optimized for documentation retrieval. Return ONLY the rewritten query.\n\n"
            f"User question: {messy_query}\n\nRewritten query:"
        )
        return chat_completion(
            self.client, [{"role": "user", "content": prompt}], model=self.model, max_tokens=80
        ).strip()

    def multi_query_search(self, query: str, n_variants: int = 3, top_k: int = 3) -> List[Tuple[Dict, float]]:
        """2. Multi-Query: generate N alternative phrasings, search all, and deduplicate."""
        prompt = (
            f"Generate {n_variants} diverse search query phrasings for the user question below. "
            "Return ONLY a JSON array of strings.\n\n"
            f"Question: {query}\n\nVariations (JSON array):"
        )
        resp = chat_completion(
            self.client, [{"role": "user", "content": prompt}], model=self.model, max_tokens=200
        )
        variants = [query]
        match = re.search(r"\[.*?\]", resp, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                variants.extend([str(v) for v in parsed if v])
            except json.JSONDecodeError:
                pass

        print("   Multi-Query variants:", variants)
        best_scores: Dict[int, Tuple[Dict, float]] = {}
        for v in variants:
            for doc, score in self.semantic_search(v, top_k=top_k):
                did = doc["id"]
                if did not in best_scores or score > best_scores[did][1]:
                    best_scores[did] = (doc, score)

        return sorted(best_scores.values(), key=lambda x: x[1], reverse=True)[:top_k]

    def hyde_search(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        """3. HyDE: generate a hypothetical answer and embed THAT instead of the question."""
        hypo_answer, hits = hyde_search_docs(
            query, self.client, self.model, self.embedder, self.doc_embeddings, self.docs, top_k=top_k
        )
        print(f"   Hypothetical answer: {hypo_answer[:150]}...")
        return hits

    def step_back_search(self, specific_query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        """4. Step-Back Prompting: ask a broader background question to pull foundational docs."""
        prompt = (
            "Given the specific technical question below, write ONE broader, high-level "
            "background question that retrieves the underlying system architecture or policy. "
            "Return ONLY the step-back question.\n\n"
            f"Specific question: {specific_query}\n\nStep-back question:"
        )
        step_back_q = chat_completion(
            self.client, [{"role": "user", "content": prompt}], model=self.model, max_tokens=80
        ).strip()
        print(f"   Step-back question: {step_back_q}")

        combined: Dict[int, Tuple[Dict, float]] = {}
        for q in (specific_query, step_back_q):
            for doc, score in self.semantic_search(q, top_k=top_k):
                did = doc["id"]
                if did not in combined or score > combined[did][1]:
                    combined[did] = (doc, score)
        return sorted(combined.values(), key=lambda x: x[1], reverse=True)[:top_k]


def main() -> None:
    client, model = get_llm_client_and_model()
    demo = QueryTransformerDemo(client, model, OPS_DOCUMENTS)

    vague_query = "Our users can't log in, what could be wrong?"
    print("=" * 70)
    print(f"VAGUE QUERY: '{vague_query}'")
    print("=" * 70)

    print("\nBaseline Semantic Search:")
    for doc, score in demo.semantic_search(vague_query, top_k=3):
        print(f"  [{score:.3f}] Doc {doc['id']}: {doc['title']}")

    print("\n1) Rewritten Query:")
    rewritten = demo.rewrite_query("hey users keep getting kicked out when trying to sign in during rush hour idk why")
    print(f"   Rewritten -> '{rewritten}'")
    for doc, score in demo.semantic_search(rewritten, top_k=3):
        print(f"  [{score:.3f}] Doc {doc['id']}: {doc['title']}")

    print("\n2) Multi-Query Search:")
    for doc, score in demo.multi_query_search(vague_query, n_variants=3, top_k=3):
        print(f"  [{score:.3f}] Doc {doc['id']}: {doc['title']}")

    print("\n3) HyDE (Hypothetical Document Embeddings):")
    for doc, score in demo.hyde_search(vague_query, top_k=3):
        print(f"  [{score:.3f}] Doc {doc['id']}: {doc['title']}")

    print("\n4) Step-Back Prompting:")
    for doc, score in demo.step_back_search("Why would POST /auth/refresh invalidate all user tokens?", top_k=3):
        print(f"  [{score:.3f}] Doc {doc['id']}: {doc['title']}")


if __name__ == "__main__":
    main()

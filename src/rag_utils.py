"""Reusable chunking, tokenization, rank fusion, hybrid retrieval, reranking, and prompting utilities."""

import re
from typing import Any, Dict, List, Optional, Tuple

from src.config import chat_completion


def chunk_fixed(text: str, chunk_size: int = 200, overlap: int = 50) -> List[str]:
    """Split text into fixed-size word chunks with overlap (naive baseline)."""
    words = text.split()
    step = max(1, chunk_size - overlap)
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def chunk_recursive(text: str, max_size: int = 200, min_words: int = 11) -> List[str]:
    """Split text along natural boundaries: paragraphs first, then sentences."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []

    for para in paragraphs:
        if len(para.split()) <= max_size:
            chunks.append(para)
        else:
            sentences = para.replace(". ", ".\n").split("\n")
            current: List[str] = []
            current_len = 0
            for sent in sentences:
                sent_len = len(sent.split())
                if current_len + sent_len > max_size and current:
                    chunks.append(" ".join(current))
                    current, current_len = [sent], sent_len
                else:
                    current.append(sent)
                    current_len += sent_len
            if current:
                chunks.append(" ".join(current))

    return [c for c in chunks if len(c.split()) >= min_words]


def chunk_with_headers(text: str, title: str, max_size: int = 200) -> List[str]:
    """Structure-aware chunking: attach the document title and section header to each chunk."""
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    if not blocks:
        return []

    chunks: List[str] = []
    current_section = "Overview"

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue

        first_line = lines[0]
        if len(lines) == 1 and len(first_line.split()) <= 6 and not first_line.endswith("."):
            current_section = first_line
            continue

        if len(lines) > 1 and len(first_line.split()) <= 6 and not first_line.endswith("."):
            current_section = first_line
            body = "\n".join(lines[1:])
        else:
            body = block

        for sub_chunk in chunk_recursive(body, max_size=max_size, min_words=5):
            chunks.append(f"[{title} > {current_section}]\n{sub_chunk}")

    return chunks


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer suitable for BM25 keyword indexing."""
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(
    semantic: List[Tuple[int, float]],
    keyword: List[Tuple[int, float]],
    k: int = 60,
) -> List[Tuple[int, float]]:
    """Combine two ranked lists of (doc_index, raw_score) using Reciprocal Rank Fusion."""
    scores: Dict[int, float] = {}
    for rank, (idx, _) in enumerate(semantic):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, (idx, _) in enumerate(keyword):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def build_grounded_prompt(question: str, chunks_with_meta: List[Tuple[str, Dict]]) -> str:
    """Build a strictly grounded RAG prompt with source labeling and an escape hatch."""
    context = "\n\n".join(
        f"[Source: {meta['title']}]\n{chunk}" for chunk, meta in chunks_with_meta
    )
    return f"""Answer based ONLY on the context below.
If the context doesn't have the answer, say "I don't have enough information."
Cite your sources.

Context:
{context}

Question: {question}

Answer:"""


class LocalHybridRetriever:
    """In-memory hybrid retriever combining dense embeddings, BM25, RRF, and metadata filters."""

    def __init__(self, chunks: List[str], metadatas: List[Dict], model_name: str = "all-MiniLM-L6-v2"):
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.metadatas = metadatas
        self.embedder = SentenceTransformer(model_name)
        self.embeddings = self.embedder.encode(chunks, normalize_embeddings=True)
        self.bm25 = BM25Okapi([tokenize(c) for c in chunks])

    def _matching_indices(self, metadata_filter: Optional[Dict]) -> List[int]:
        if not metadata_filter:
            return list(range(len(self.chunks)))
        return [
            idx
            for idx, meta in enumerate(self.metadatas)
            if all(meta.get(k) == v for k, v in metadata_filter.items())
        ]

    def semantic_search(
        self, query: str, top_k: int = 5, metadata_filter: Optional[Dict] = None
    ) -> List[Tuple[int, float]]:
        import numpy as np

        allowed = self._matching_indices(metadata_filter)
        if not allowed:
            return []
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        all_scores = np.dot(self.embeddings, q_emb.T).flatten()
        ranked = sorted(((idx, float(all_scores[idx])) for idx in allowed), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def bm25_search(
        self, query: str, top_k: int = 5, metadata_filter: Optional[Dict] = None
    ) -> List[Tuple[int, float]]:
        allowed = self._matching_indices(metadata_filter)
        if not allowed:
            return []
        all_scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(((idx, float(all_scores[idx])) for idx in allowed), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        candidate_pool: int = 20,
        rrf_k: int = 60,
        metadata_filter: Optional[Dict] = None,
    ) -> List[Dict]:
        sem_ranked = self.semantic_search(query, top_k=candidate_pool, metadata_filter=metadata_filter)
        bm25_ranked = self.bm25_search(query, top_k=candidate_pool, metadata_filter=metadata_filter)
        fused = reciprocal_rank_fusion(sem_ranked, bm25_ranked, k=rrf_k)
        return [
            {
                "index": idx,
                "chunk": self.chunks[idx],
                "meta": self.metadatas[idx],
                "rrf_score": score,
            }
            for idx, score in fused[:top_k]
        ]


def build_contextualization_prompt(chunk: str, full_doc: str, title: str) -> str:
    """Prompt template for Anthropic Contextual Retrieval chunk enrichment."""
    return f"""<document title="{title}">
{full_doc}
</document>

Here is a chunk from that document:
<chunk>
{chunk}
</chunk>

Write a SHORT (2-3 sentence) context that situates this chunk within the document.
Include: which document, what section/topic, key entities or time periods.
This will be prepended to the chunk for search.

Context:"""


def contextualize_chunk_openai_compat(client, model: str, chunk: str, full_doc: str, title: str) -> str:
    """Prepend OpenAI/OpenRouter-generated situating context to a chunk."""
    ctx = chat_completion(
        client,
        messages=[{"role": "user", "content": build_contextualization_prompt(chunk, full_doc, title)}],
        model=model,
        temperature=0.0,
        max_tokens=150,
    ).strip()
    return f"{ctx}\n\n{chunk}"


def cross_encoder_rerank(
    question: str,
    candidates: List[Dict],
    reranker,
    top_k: int = 3,
) -> List[Dict]:
    """Score (question, chunk) pairs jointly using a Cross-Encoder model."""
    pairs = [(question, c["chunk"]) for c in candidates]
    scores = reranker.predict(pairs)
    reranked = []
    for c, score in zip(candidates, scores):
        item = dict(c)
        item["rerank_score"] = float(score)
        reranked.append(item)
    return sorted(reranked, key=lambda x: x["rerank_score"], reverse=True)[:top_k]


def hyde_search_docs(
    query: str,
    client,
    model: str,
    embedder,
    doc_embeddings: Any,
    docs: List[Dict],
    top_k: int = 3,
) -> Tuple[str, List[Tuple[Dict, float]]]:
    """Generate a hypothetical answer and embed it to search answer-to-answer."""
    import numpy as np

    prompt = (
        "Write a short, factual paragraph that would answer this question. "
        "Do not say you don't know.\n\n"
        f"Question: {query}\n\nHypothetical answer:"
    )
    hypo_answer = chat_completion(
        client, [{"role": "user", "content": prompt}], model=model, temperature=0.3, max_tokens=200
    ).strip()
    hypo_emb = embedder.encode([hypo_answer], normalize_embeddings=True)
    scores = np.dot(doc_embeddings, hypo_emb.T).flatten()
    top_idx = np.argsort(scores)[::-1][:top_k]
    return hypo_answer, [(docs[i], float(scores[i])) for i in top_idx]

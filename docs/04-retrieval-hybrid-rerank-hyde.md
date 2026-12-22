# 04. Advanced Retrieval: Hybrid Search, Contextual Retrieval, Reranking & HyDE

> **"RAG isn't dead — but naive RAG is."**  
> **"RAG without citations is just a fancier hallucination machine."**

When Naive RAG fails in production, it is almost always because of one of four gaps:
1. Semantic embeddings miss exact keywords, dates, IDs, or commands.
2. Isolated chunks lose document context.
3. Top-$k$ bi-encoder results contain distracting near-misses.
4. Short user queries don't resemble full answer paragraphs.

This guide covers the **exact four upgrades** that solve all four problems, plus prompt design rules for grounded generation.

---

## Table of Contents

- [1. Hybrid Search and Metadata Filtering](#1-hybrid-search-and-metadata-filtering)
- [2. Contextual Retrieval (Anthropic's Approach)](#2-contextual-retrieval-anthropics-approach)
- [3. Two-Pass Retrieval: Cross-Encoder Reranking and Compression](#3-two-pass-retrieval-cross-encoder-reranking-and-compression)
- [4. Query Transformation: Rewriting, Multi-Query, HyDE, Step-Back](#4-query-transformation-rewriting-multi-query-hyde-step-back)
- [5. RAG Prompt Design and Grounded Citations](#5-rag-prompt-design-and-grounded-citations)
- [6. Side-by-Side Pipeline Upgrade Results](#6-side-by-side-pipeline-upgrade-results)

---

## 1. Hybrid Search and Metadata Filtering

### Why Semantic Search Alone Fails

Dense embeddings capture *concepts* (`"car"` $\approx$ `"automobile"` $\approx$ `"vehicle"`), which makes them great for paraphrased natural language. However, embeddings treat exact symbols poorly:
- Dates (`2024-09-15`)
- Error codes (`HTTP 429`, `Error 404`)
- Ticket IDs (`AUTH-2847`, `JIRA-2847`)
- Exact CLI / Slack commands (`/deploy rollback [service] [version]`)
- Cryptographic acronyms (`RS256` vs `HS256`)

**BM25 (Sparse Keyword Search)** does the exact opposite: it scores literal term frequency and inverse document frequency. It immediately catches `2024-09-15`, `AUTH-2847`, and `/deploy rollback`.

### Reciprocal Rank Fusion (RRF): Combining Both Worlds

Instead of trying to normalize incompatible raw scores (cosine similarity `[0, 1]` vs. unbounded BM25 scores `[0, 25+]`), **Reciprocal Rank Fusion (RRF)** combines the **rank positions** from both searches:

$$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{semantic}}(d)} + \frac{1}{k + \text{rank}_{\text{BM25}}(d)}$$

where $k = 60$ is a standard smoothing constant so top-ranked items get boosted without a single noisy rank-1 outlier dominating everything.

```mermaid
flowchart LR
    Q["User Query\n'Error 404 in user auth module'"] --> S["Semantic Search (Dense)\nMatches 'authentication'"]
    Q --> K["Keyword Search (BM25)\nMatches exact 'Error 404'"]
    S --> RRF["Reciprocal Rank Fusion\n1/(60 + sem_rank) + 1/(60 + bm25_rank)"]
    K --> RRF
    RRF --> OUT["Merged Top-K Candidates\nHigh Precision + High Recall"]
```

### Code Snippet: Hybrid Search with RRF

From [`src/03_hybrid_search.py`](../src/03_hybrid_search.py):

```python
import re
from typing import List, Tuple


def tokenize(text: str) -> List[str]:
    """Simple lowercase alphanumeric tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(
    semantic: List[Tuple[int, float]],
    keyword: List[Tuple[int, float]],
    k: int = 60,
) -> List[Tuple[int, float]]:
    """Merge two ranked lists using Reciprocal Rank Fusion (RRF)."""
    scores = {}
    for rank, (idx, _) in enumerate(semantic):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, (idx, _) in enumerate(keyword):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
```

### Metadata Filtering: The `"WHERE"` Clause

Before running vector similarity across your entire database, filter out impossible documents using metadata:

```python
# Filter by date, source, or category BEFORE vector search
query = "Revenue docs FROM 2024"
results = vector_db.search(query, filter={"year": 2024})
```

> *"If you know the user is asking about Q3, why search Q1 and Q2? Filter first, then search."*

---

## 2. Contextual Retrieval (Anthropic's Approach)

### The Problem: Lost Context Inside Chunks

Even well-split chunks often look ambiguous out of context:

```text
// BEFORE (Lost context: which company? which filing? which quarter?)
"The company's revenue grew by 3%..."

// AFTER (Contextualized at ingestion time)
"[ACME Corp SEC filing, Q2 2023. Previous quarter: $314M.]
The company's revenue grew by 3%..."
```

Anthropic's Contextual Retrieval research showed **67% fewer retrieval failures** when combining **Contextual Embeddings + Contextual BM25 + Reranking**—at a **one-time ingestion cost**.

### Why It Works on Cross-Document Questions

In our ACME dataset, suppose you ask: *"What is ACME's AI strategy and how does it connect to current products?"*
- A chunk from `Board Meeting Notes — AI Strategy` talks about `"Point solutions"` and `"$500M investment"`.
- A chunk from `Company Q3 2024 Report` mentions `"CloudSync Pro"` and `"DataFlow 2.0"`.

Prepending a 2–3 sentence LLM summary of the parent document before embedding ensures **both** the vector embedding and BM25 index carry the document identity, entities, and time period.

### Code Snippet: Contextualizing Chunks

From [`src/04_contextual_retrieval.py`](../src/04_contextual_retrieval.py):

```python
from anthropic import Anthropic

ant = Anthropic()


def contextualize_chunk(chunk: str, full_doc: str, title: str) -> str:
    """Prepend a short LLM-generated situating context to a chunk before embedding."""
    resp = ant.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=150,
        messages=[
            {
                "role": "user",
                "content": f"""<document title="{title}">
{full_doc}
</document>

Here is a chunk from that document:
<chunk>
{chunk}
</chunk>

Write a SHORT (2-3 sentence) context that situates this chunk within the document.
Include: which document, what section/topic, key entities or time periods.
This will be prepended to the chunk for search.

Context:""",
            }
        ],
    )
    ctx = resp.content[0].text.strip()
    return f"{ctx}\n\n{chunk}"
```

---

## 3. Two-Pass Retrieval: Cross-Encoder Reranking and Compression

> *"The highest-ROI upgrade after chunking. More important as your data grows."*

### Why Two Passes Are Needed

| Stage | Architecture | Speed | How It Works | Goal |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1: First Pass** | **Bi-Encoder + BM25** | Milliseconds across millions of docs | Encodes query and chunks **separately** into static vectors | **High Recall** (grab top 50–100 candidates without missing the answer) |
| **Stage 2: Second Pass** | **Cross-Encoder Reranker** | ~100–500ms over 10–100 candidates | Feeds **query + chunk together** through transformer self-attention | **Surgical Precision** (promote true answer to Top-1, drop distractors) |

```mermaid
flowchart LR
    DB["1M+ Chunks"] --> S1["Stage 1: Bi-Encoder + BM25\n(Fast & Rough)"]
    S1 -- "Top 50-100 Candidates\n(High Recall)" --> S2["Stage 2: Cross-Encoder Reranker\n(Slow & Precise)"]
    S2 -- "Final Top 3-5\n(Top-1 Precision)" --> COMP["Optional: Contextual Compression\nExtract only relevant sentences"]
    COMP --> LLM["LLM Generator"]
```

### Code Snippet: Local Cross-Encoder Reranking

From [`src/05_reranking_and_compression.py`](../src/05_reranking_and_compression.py) (runs locally with no API key):

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(question: str, results: list[dict], top_k: int = 3) -> list[dict]:
    """Score each (question, chunk) pair jointly and return the top_k highest."""
    pairs = [(question, r["chunk"]) for r in results]
    scores = reranker.predict(pairs)
    for r, score in zip(results, scores):
        r["rerank_score"] = float(score)
    return sorted(results, key=lambda x: x["rerank_score"], reverse=True)[:top_k]
```

*(Alternatively, when you do not want to load a local model, you can prompt an LLM to rank candidates as a JSON index list—implemented in `llm_rerank` in `src/05_reranking_and_compression.py`.)*

### Contextual Compression

Retrieved chunks are often **90% noise and 10% gold**. Even after reranking, a 300-word chunk might contain only two relevant sentences. **Contextual Compression** uses a small/fast LLM to strip unrelated sentences from retrieved chunks *before* building the final generation prompt—protecting the LLM from [Context Rot](05-why-rag-breaks-context-rot.md).

---

## 4. Query Transformation: Rewriting, Multi-Query, HyDE, Step-Back

User questions are notoriously messy: short, vague, conversational, and phrased very differently from the formal prose stored in documentation.

| Technique | How It Works | Best Used When |
| :--- | :--- | :--- |
| **1. Query Rewriting** | Rewrite a messy/ambiguous chat question into a clean, standalone search query | Multi-turn chatbots (*"What about its rate limit?"* -> *"What is the API rate limit for ACME's Pro tier?"*) |
| **2. Multi-Query** | Ask an LLM to generate 3–5 variations of the question, search all, and deduplicate | Complex or ambiguous questions where one phrasing misses synonyms |
| **3. HyDE (Hypothetical Document Embeddings)** | Ask an LLM to generate a **fake hypothetical answer**, embed *that answer*, and search | User query is short/vague (*"Our users can't log in, what could be wrong?"*) |
| **4. Step-Back Prompting** | Ask a broader conceptual background question first before answering the specific question | Queries requiring foundational principles or overarching context first |

### Why HyDE Works ("Answer-to-Answer" Matching)

> *"The hypothetical answer is often closer to matching documents than the original question."*

```mermaid
flowchart LR
    Q["Short Question:\n'Our users can't log in,\nwhat could be wrong?'"] --> LLM1["LLM Generates\nHypothetical Answer\n(mentions tokens, expiry, rate limits)"]
    LLM1 --> EMB["Embed Fake Answer"]
    EMB --> VDB["Search Vector DB\n(Answer-to-Answer Match)"]
    VDB --> REAL["Retrieve Real Docs\n(Auth, Error Handling, Token Refresh)"]
    REAL --> LLM2["Final Grounded Answer"]
```

### Code Snippet: HyDE Search

From [`src/06_query_transformation.py`](../src/06_query_transformation.py):

```python
def hyde_search(query: str, embedder, doc_embeddings, documents, chat_fn, top_k: int = 3):
    """Generate a hypothetical answer and embed it instead of the raw question."""
    hypo_answer = chat_fn(
        [
            {
                "role": "user",
                "content": (
                    "Write a short, factual paragraph that would answer this question. "
                    "Do not say you don't know.\n\n"
                    f"Question: {query}\n\nHypothetical answer:"
                ),
            }
        ],
        max_tokens=200,
    )
    hypo_emb = embedder.encode([hypo_answer], normalize_embeddings=True)
    scores = np.dot(doc_embeddings, hypo_emb.T).flatten()
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(documents[i], float(scores[i])) for i in top_idx]
```

---

## 5. RAG Prompt Design and Grounded Citations

Even perfect retrieval fails if the final prompt invites the model to improvise. Follow four mandatory prompt rules:

1. **Grounding:** `"Answer ONLY from the provided context."`
2. **Escape Hatch:** `"If the context doesn't contain the answer, say 'I don't have enough information.'"`
3. **Citations:** `"Cite your sources with metadata (document title, page, or section)."`
4. **Structure:** Label every retrieved chunk clearly (e.g., `[Source: Engineering Wiki — Deployment Process]`) so the model never confuses chunks with instructions or mixes up sources.

```python
context = "\n\n".join(f"[Source: {r['meta']['title']}]\n{r['chunk']}" for r in top_chunks)

prompt = f"""Answer based ONLY on the context below.
If the context doesn't have the answer, say "I don't have enough information."
Cite your sources.

Context:
{context}

Question: {question}

Answer:"""
```

---

## 6. Side-by-Side Pipeline Upgrade Results

Compare all three levels on a hybrid query from [`src/07_full_advanced_rag_pipeline.py`](../src/07_full_advanced_rag_pipeline.py):

> **Query:** *"What is the Slack rollback command and what are the security requirements for remote workers?"*

This single query deliberately tests **two** hard failure modes at once:
1. An **exact command string** (`/deploy rollback [service] [version]`) — where semantic-only search struggles.
2. A **semantic policy question** (VPN, 2FA, private wifi rules for remote employees) — across a different document.

| Pipeline Level | What Gets Retrieved | Behavior |
| :--- | :--- | :--- |
| **1. Naive RAG** (Semantic only) | Often pulls general deployment or security distractors; may miss the exact `/deploy rollback` chunk | Unreliable / incomplete |
| **2. Hybrid RAG** (Semantic + BM25 + RRF) | BM25 locks onto `"Slack"` + `"rollback"` while vector locks onto `"remote workers"` + `"security"` | Both docs retrieved cleanly |
| **3. Full Advanced Pipeline** (Contextual + Hybrid + Cross-Encoder Rerank) | Contextualized chunks identify exact source docs; Hybrid captures top 10; Cross-Encoder promotes the exact 2–3 gold chunks to the top | Highest precision, lowest prompt noise, accurate citations |

---

**Previous:** [← 03. Embeddings & Vector DBs](03-embeddings-and-vector-dbs.md)  
**Next:** [05. Why RAG Breaks: Context Rot, Distractors & Production Reality →](05-why-rag-breaks-context-rot.md)

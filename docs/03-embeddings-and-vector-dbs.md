# 03. Embeddings and Vector Databases

> **"Always store `source`, `page`, and `date` alongside vectors for filtering and citations."**

Once documents are parsed and chunked, we need a way to convert text into searchable numbers and store them for fast retrieval. That is the job of **Embedding Models** (the brain) and **Vector Databases** (the memory).

---

## Table of Contents

- [1. Embeddings: Turning Meaning Into Geometry](#1-embeddings-turning-meaning-into-geometry)
- [2. Vector Databases: Fast Memory via ANN](#2-vector-databases-fast-memory-via-ann)
- [3. Distance Metrics Explained Simply](#3-distance-metrics-explained-simply)
- [4. The Vector DB Ecosystem](#4-the-vector-db-ecosystem)
- [5. Why Metadata Is Crucial](#5-why-metadata-is-crucial)
- [6. Code Example: Local Embeddings vs. OpenAI and ChromaDB](#6-code-example-local-embeddings-vs-openai-and-chromadb)

---

## 1. Embeddings: Turning Meaning Into Geometry

An **embedding model** converts any piece of text (a word, sentence, or chunk) into a fixed-length list of floating-point numbers—a **high-dimensional vector** (for example, 384 dimensions in `all-MiniLM-L6-v2` or 1,536 dimensions in OpenAI `text-embedding-3-small`).

The magic property of embeddings:
- **Similar meanings land at nearby points in vector space.**
- `"How do I handle an expired auth token?"` lands close to `"TokenService issues JWTs with a 15-minute access token lifetime..."`, even if they don't share the exact same words.

### Popular Embedding Models

| Provider / Model | Type | Notes |
| :--- | :--- | :--- |
| **OpenAI** (`text-embedding-3-small` / `large`) | Cloud API | Easy to start, strong general quality, low API cost |
| **Cohere** (`embed-v3` / `embed-v4`) | Cloud API | Strong multilingual and retrieval performance |
| **Jina** (`jina-embeddings`) | Cloud / Open-weights | Long-context and multimodal support |
| **SentenceTransformers** (`all-MiniLM-L6-v2`) | **100% Local / Free** | Runs locally on CPU/GPU with zero API key needed (used in `src/03_hybrid_search.py`) |

---

## 2. Vector Databases: Fast Memory via ANN

If you have 50 chunks, you can compute similarity with NumPy in microseconds.
If you have **10 million chunks**, comparing the query against every single vector (brute-force exact search) becomes too slow.

**Vector Databases** solve this using **ANN (Approximate Nearest Neighbor)** indexes (such as HNSW — Hierarchical Navigable Small World graphs). Instead of checking all 10 million vectors, ANN navigates a graph index to find the top-$k$ closest matches in **milliseconds**.

```mermaid
flowchart TB
    AI["Application / AI Service"] --> QP["Query Planner"]
    AI --> API["HTTP Proxy / gRPC"]
    QP --> IDX["Vector Indexes\n(HNSW / ANN)"]
    QP --> META["Metadata Filter Index\n(source, date, tenant)"]
    IDX --> STOR["Points Storage\n(ID + Vector + Payload)"]
    META --> STOR
```

Each stored item ("point") typically holds three things:
1. **`id`**: Unique identifier (e.g., `chunk_42`)
2. **`vector`**: Dense float array (e.g., `[0.021, -0.14, ...]`)
3. **`payload` / `metadata` + `document`**: The original text plus structured fields (`title`, `source`, `page`, `date`, `year`)

---

## 3. Distance Metrics Explained Simply

Vector DBs measure closeness between query vector $\mathbf{q}$ and document vector $\mathbf{d}$ using one of three common metrics:

| Metric | Intuition | Best When |
| :--- | :--- | :--- |
| **Cosine Similarity** | Measures the **angle** between two vectors (ignores length) | Default for text embeddings (`hnsw:space = cosine`) |
| **Dot Product** | Measures angle $\times$ magnitude; **identical to cosine** if vectors are unit-normalized (`normalize_embeddings=True`) | Fast matrix multiplication (`np.dot`) on normalized embeddings |
| **Euclidean Distance ($L_2$)** | Straight-line distance between vector tips | Spatial/geometric features or unnormalized embeddings |

> **Note:** In ChromaDB with `"hnsw:space": "cosine"`, Chroma returns **cosine distance** (`1 - cosine_similarity`), so **smaller distance = closer match** (`dist = 0.0` is an exact match). With `np.dot` on normalized embeddings, **larger score = closer match** (`score = 1.0` is an exact match).

---

## 4. The Vector DB Ecosystem

Choose your database based on where you are in the project lifecycle:

| Tier | Tools | When to Pick |
| :--- | :--- | :--- |
| **Prototyping & Local** | **Chroma**, **FAISS** | Zero-ops local development, Jupyter notebooks, datasets under a few hundred thousand chunks |
| **Production Managed / Distributed** | **Pinecone**, **Weaviate**, **Qdrant** | Multi-million vector scale, hybrid dense+sparse native search, high availability, strict SLAs |
| **SQL-Native** | **pgvector** (PostgreSQL) | Your app already runs on Postgres and you want vectors, metadata joins, and transactions in one DB |

---

## 5. Why Metadata Is Crucial

Never store bare text + vectors alone. Always attach structured metadata alongside every chunk:

- `source`: File name or URL (needed for clickable citations)
- `title`: Human-readable document title
- `page` / `section`: Exact page or section header
- `date` / `year` / `quarter`: Enables pre-filtering stale data
- `department` / `access_role`: Enforces permissions so unauthorized users never retrieve restricted HR or board documents

Remember the rule from **Slide 8**:
> *"If you know the user is asking about Q3, why search Q1 and Q2? Filter first, then search."*

---

## 6. Code Example: Local Embeddings vs. OpenAI and ChromaDB

### Option A: 100% Local Semantic Search (No API Key Required)

From [`class-7b.ipynb`](../notebooks/02_why_rag_breaks_and_pageindex.ipynb) and [`src/03_hybrid_search.py`](../src/03_hybrid_search.py):

```python
import numpy as np
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")

doc_texts = [f"{d['title']}. {d['content']}" for d in DOCUMENTS]
# Normalizing embeddings lets us compute cosine similarity with a fast dot product
doc_embeddings = embedder.encode(doc_texts, normalize_embeddings=True)


def semantic_search(query: str, top_k: int = 3):
    q_emb = embedder.encode([query], normalize_embeddings=True)
    scores = np.dot(doc_embeddings, q_emb.T).flatten()
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(DOCUMENTS[i], float(scores[i])) for i in top_idx]
```

### Option B: OpenAI Embeddings + ChromaDB Storage

From [`class7.ipynb`](../notebooks/01_rag_from_first_principles.ipynb) and [`src/02_naive_rag.py`](../src/02_naive_rag.py):

```python
import chromadb
from openai import OpenAI

oai = OpenAI()
chroma = chromadb.Client()
collection = chroma.create_collection("acme_docs", metadata={"hnsw:space": "cosine"})

embs = [d.embedding for d in oai.embeddings.create(input=all_chunks, model="text-embedding-3-small").data]

collection.add(
    ids=[f"chunk_{i}" for i in range(len(all_chunks))],
    embeddings=embs,
    documents=all_chunks,
    metadatas=chunk_meta,  # Always store {"title": ..., "source": ...}
)
```

---

**Previous:** [← 02. Ingestion: Parsing & Chunking](02-ingestion-parsing-chunking.md)  
**Next:** [04. Advanced Retrieval: Hybrid Search, Contextual Retrieval, Reranking & HyDE →](04-retrieval-hybrid-rerank-hyde.md)

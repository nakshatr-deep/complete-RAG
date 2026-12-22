# Complete RAG — From First Principles to Production & Vectorless Retrieval

> **Build it. Break it. Fix it.**  
> An end-to-end, beginner-friendly guide and runnable codebase covering **Naive RAG**, **Advanced RAG** (Chunking, Hybrid Search, Contextual Retrieval, Cross-Encoder Reranking, HyDE), **Context Rot**, and **Vectorless Reasoning-Based RAG (PageIndex)**.

---

## Table of Contents

- [1. Why LLMs Need RAG](#1-why-llms-need-rag)
- [2. How RAG Works (End-to-End Pipeline)](#2-how-rag-works-end-to-end-pipeline)
- [3. Context Window vs. Fine-Tuning vs. RAG](#3-context-window-vs-fine-tuning-vs-rag)
- [4. The 7-Level RAG Upgrade Path](#4-the-7-level-rag-upgrade-path)
- [5. Core Code Patterns at a Glance](#5-core-code-patterns-at-a-glance)
- [6. Why RAG Breaks: Context Rot and What Comes Next](#6-why-rag-breaks-context-rot-and-what-comes-next)
- [7. Repository Map](#7-repository-map)
- [8. Quickstart: Run Everything Locally](#8-quickstart-run-everything-locally)
- [9. Homework Challenges and References](#9-homework-challenges-and-references)

---

## 1. Why LLMs Need RAG

An off-the-shelf LLM only knows patterns baked into its training weights. It fails on real-world knowledge tasks for three reasons:

1. **Frozen in Time:** No awareness of current events, recent product launches, or updated policies.
2. **No Private Knowledge:** It has never seen your company handbook, Slack messages, engineering wikis, or PDFs.
3. **Confident Hallucination:** *"It only knows training data. Your docs don't exist in its world."* When an LLM doesn't know, it often invents plausible-sounding false answers.

**Retrieval-Augmented Generation (RAG)** solves this at query time:

```text
User Question  -->  RETRIEVE relevant facts  -->  AUGMENT prompt  -->  GENERATE grounded answer
```

```mermaid
flowchart LR
    U["User"] -- "1. Query" --> APP["RAG Application"]
    APP -- "2. Retrieval Query" --> DB["Data Sources\n(Vector DB / BM25 / Tree Index)"]
    DB -- "3. Retrieved Context" --> APP
    APP -- "4. Query + Grounded Context" --> LLM["Generator (LLM)"]
    LLM -- "5. Grounded Answer" --> APP
    APP -- "6. Answer + Citations" --> U
```

---

## 2. How RAG Works (End-to-End Pipeline)

A production-grade RAG system has an **Ingestion Pipeline** (run offline when documents arrive) and a **Retrieval + Generation Pipeline** (run online for each user question):

```mermaid
flowchart TB
    subgraph ING["1. Offline Ingestion Pipeline"]
        direction LR
        D["Raw Docs\n(PDF, Word, HTML)"] --> P["Parse\n(Unstructured, LlamaParse, Docling)"]
        P --> C["Chunk\n(Recursive / Structure-Aware)"]
        C --> CTX["Contextualize\n(Prepend Doc Summary)"]
        CTX --> E["Embed\n(OpenAI / MiniLM / Cohere)"]
        E --> V["Store\n(Vector DB + BM25 + Metadata)"]
    end

    subgraph RET["2. Online Retrieval & Generation"]
        direction LR
        Q["User Question"] --> T["Transform\n(Rewrite / Multi-Query / HyDE / Step-Back)"]
        T --> H["Hybrid Search\n(Dense + BM25 + RRF + Filter)"]
        H --> R["Rerank\n(Cross-Encoder Second Pass)"]
        R --> CMP["Compress & Prompt\n(Label Chunks + Cite Rules)"]
        CMP --> ANS["LLM Answer\n(With Citations)"]
    end

    V -. "Queried per request" .-> H
```

---

## 3. Context Window vs. Fine-Tuning vs. RAG

Before building a vector database, verify which strategy fits your problem:

| Strategy | When to Use | Key Trade-off |
| :--- | :--- | :--- |
| **Context Window Stuffing** | Small knowledge base (`< 500 pages`) | Simple, zero infra, **but suffers from [Context Rot](docs/05-why-rag-breaks-context-rot.md) as tokens grow** |
| **Fine-Tuning** | Model needs a **new skill, style, tone, or behavior** | Teaches *how* to respond, not reliable for changing or private facts |
| **RAG** | Model **doesn't KNOW something** (external/private/live data) | Grounded in up-to-date docs, supports access control and verifiable citations |

---

## 4. The 7-Level RAG Upgrade Path

Do not over-engineer on day one. Start simple, find the exact query that breaks your system, and apply the targeted upgrade:

| Level | Technique | What It Fixes | Deep Dive | Code |
| :---: | :--- | :--- | :--- | :--- |
| **0** | **Context Window** | Small knowledge bases (`< 500 pages`) | [01 Foundations](docs/01-why-rag-and-foundations.md) | — |
| **1** | **Naive Semantic Search** | Scaling beyond prompt window limits | [01 Foundations](docs/01-why-rag-and-foundations.md) | [`02_naive_rag.py`](src/02_naive_rag.py) |
| **2** | **Better Chunking (Recursive / Structure-Aware)** | Fixed cuts destroying sentences (`~0.47` -> `~0.80` faithfulness) | [02 Parsing & Chunking](docs/02-ingestion-parsing-chunking.md) | [`01_chunking_strategies.py`](src/01_chunking_strategies.py) |
| **3** | **Contextual Retrieval (Anthropic)** | Isolated chunks losing entity/date identity (`67%` fewer failures with BM25+rerank) | [04 Advanced Retrieval](docs/04-retrieval-hybrid-rerank-hyde.md) | [`04_contextual_retrieval.py`](src/04_contextual_retrieval.py) |
| **4** | **Hybrid Search (Dense + BM25 + RRF) & Filtering** | Exact dates (`2024-09-15`), IDs (`AUTH-2847`), commands (`/deploy rollback`), codes (`HTTP 429`) | [04 Advanced Retrieval](docs/04-retrieval-hybrid-rerank-hyde.md) | [`03_hybrid_search.py`](src/03_hybrid_search.py) |
| **5** | **Cross-Encoder Reranking & Compression** | Bi-encoder distractors pushing the true answer down the Top-K list | [04 Advanced Retrieval](docs/04-retrieval-hybrid-rerank-hyde.md) | [`05_reranking_and_compression.py`](src/05_reranking_and_compression.py) |
| **6** | **Query Transformation (Rewrite, Multi-Query, HyDE, Step-Back)** | Short/vague user questions not matching detailed answer prose | [04 Advanced Retrieval](docs/04-retrieval-hybrid-rerank-hyde.md) | [`06_query_transformation.py`](src/06_query_transformation.py) |
| **7** | **Reasoning & Agentic Retrieval (PageIndex / RLM)** | Arbitrary chunking destroying structure on long PDFs and multi-hop docs | [06 Vectorless RAG](docs/06-vectorless-rag-pageindex-and-future.md) | [`09_pageindex_vectorless_rag.py`](src/09_pageindex_vectorless_rag.py) |

---

## 5. Core Code Patterns at a Glance

### A. Recursive Chunking (Respect Natural Boundaries)

```python
def chunk_recursive(text: str, max_size: int = 200) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    for para in paragraphs:
        if len(para.split()) <= max_size:
            chunks.append(para)
        else:
            # Fall back to sentence boundaries when a paragraph is too long
            sentences = para.replace(". ", ".\n").split("\n")
            current, current_len = [], 0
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
    return [c for c in chunks if len(c.split()) > 10]
```

### B. Hybrid Search via Reciprocal Rank Fusion (RRF)

```python
def reciprocal_rank_fusion(semantic: list[tuple[int, float]], keyword: list[tuple[int, float]], k: int = 60):
    scores = {}
    for rank, (idx, _) in enumerate(semantic):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, (idx, _) in enumerate(keyword):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
```

### C. Two-Pass Retrieval with Cross-Encoder Reranking

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(question: str, candidates: list[dict], top_k: int = 3) -> list[dict]:
    pairs = [(question, c["chunk"]) for c in candidates]
    scores = reranker.predict(pairs)
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_k]
```

### D. Grounded Prompt Design (Prevent Hallucinations)

```text
1. Grounding:    "Answer ONLY from the provided context."
2. Escape Hatch: "If you don't know, say 'I don't have enough information.'"
3. Citations:    "Cite your sources with metadata (document title / page)."
4. Structure:    Label every retrieved chunk clearly: [Source: Title]
```

> *"RAG without citations is just a fancier hallucination machine."*

---

## 6. Why RAG Breaks: Context Rot and What Comes Next

### Context Rot (Chroma Research, 2025)
- *"The 10,000th token is NOT treated as reliably as the 100th."*
- Self-attention is a **finite budget**: stuffing 32K–1M tokens or Top-20 noisy chunks dilutes attention and tanks multi-hop reasoning—especially when coherent **distractor documents** look similar to the target answer.
- **Goal: Be surgical. Every token added is a bet against accuracy.**
- Real-world proof: **ChatGPT Memory** doesn't use vector RAG over past chats—it injects 4 surgical context layers (Session Metadata, Explicit Facts, ~15 user-only Conversation Summaries, and Current Session window).

### The RAG Evolution Spectrum

```mermaid
flowchart LR
    P1["Phase 1: Naive RAG\nPassive Retrieval\nEmbed -> Search -> Stuff"] --> P2["Phase 2: Advanced RAG\nSmarter Retrieval\nHybrid + Rerank + HyDE"]
    P2 --> P3["Phase 3: PageIndex\nReasoning Retrieval\nVectorless Tree Navigation"]
    P3 --> P4["Phase 4: RLM\nActive Exploration\nModel writes code to explore context"]
```

For structured PDFs (financial filings, technical manuals, research papers), **PageIndex** replaces arbitrary chunking + cosine similarity with an **LLM navigating a hierarchical table-of-contents tree**, lifting FinanceBench accuracy from **`54%` (Naive RAG)** to **`98.7%` (PageIndex)**.

---

## 7. Repository Map

```text
complete-RAG/
├── README.md                                  # You are here — complete end-to-end overview
├── requirements.txt                           # Python dependencies
├── .env.example                               # Template for API keys (OpenAI, Anthropic, OpenRouter, PageIndex)
├── .gitignore
├── LICENSE
│
├── docs/                                      # Step-by-step illustrated textbook guides
│   ├── 01-why-rag-and-foundations.md          # Core problem, 6-step loop, decision matrix, 7-level upgrade path
│   ├── 02-ingestion-parsing-chunking.md       # Garbage in/out, Unstructured/LlamaParse/Docling, chunking comparison
│   ├── 03-embeddings-and-vector-dbs.md        # Embeddings, ANN, distance metrics, Vector DB ecosystem, metadata
│   ├── 04-retrieval-hybrid-rerank-hyde.md     # Hybrid RRF, Metadata filter, Contextual Retrieval, Reranking, HyDE, Prompts
│   ├── 05-why-rag-breaks-context-rot.md       # Context Rot, Attention Budget, Distractors, ChatGPT Memory case study
│   ├── 06-vectorless-rag-pageindex-and-future.md # Similarity != Relevance, PageIndex tree reasoning, RAG Evolution
│   └── 07-homework-and-evaluation.md          # Diagnostic debugging table, 5 hands-on challenges, references
│
├── src/                                       # Modular, runnable Python scripts (no Colab lock-in)
│   ├── config.py                              # .env loader & unified OpenAI / OpenRouter / Anthropic helpers
│   ├── datasets.py                            # 17 ACME Corp docs, 10 Ops docs, and Context Rot haystack data
│   ├── rag_utils.py                           # Chunking, tokenizer, RRF, and grounded prompt builders
│   ├── 01_chunking_strategies.py              # [No API Key] Fixed vs. Recursive vs. Structure-Aware chunking
│   ├── 02_naive_rag.py                        # Level 1-2 Naive RAG (ChromaDB + OpenAI) — watch where it breaks
│   ├── 03_hybrid_search.py                    # [No API Key] Local Dense + BM25 + RRF + Metadata Filtering
│   ├── 04_contextual_retrieval.py             # Level 3 Anthropic Contextual Retrieval
│   ├── 05_reranking_and_compression.py        # [No API Key] Local Cross-Encoder Reranking (+ optional LLM compress)
│   ├── 06_query_transformation.py             # Level 6 Rewriting, Multi-Query, HyDE & Step-Back
│   ├── 07_full_advanced_rag_pipeline.py       # Side-by-side Shootout: Naive vs. Hybrid vs. Full Advanced RAG
│   ├── 08_context_rot_experiment.py           # Multi-hop Context Rot experiment across 5 context scales
│   └── 09_pageindex_vectorless_rag.py         # Phase 3 PageIndex PDF tree indexing & reasoning retrieval
│
└── notebooks/                                 # Interactive notebooks (Colab & Jupyter compatible)
    ├── 01_rag_from_first_principles.ipynb     # Part A: Build it, Break it, Fix it (ACME Corp corpus)
    └── 02_why_rag_breaks_and_pageindex.ipynb  # Part B: Context Rot, Advanced RAG & PageIndex
```

---

## 8. Quickstart: Run Everything Locally

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/<your-username>/complete-RAG.git
cd complete-RAG

python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Free Offline Lessons First (No API Keys Needed!)

Three core lessons run **100% locally** using Python, `rank_bm25`, and open-weights `sentence-transformers` models:

```bash
# Compare Fixed-Size vs. Recursive vs. Structure-Aware chunking
python src/01_chunking_strategies.py

# Compare Semantic vs. BM25 vs. Hybrid (RRF) + Metadata Filtering
python src/03_hybrid_search.py

# Run Two-Pass Retrieval with Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)
python src/05_reranking_and_compression.py
```

### 3. Configure API Keys for LLM & PageIndex Lessons

```bash
cp .env.example .env
# Edit .env with the key(s) you want to use:
#   OPENAI_API_KEY=...       (for 02, 06, 07, 08)
#   ANTHROPIC_API_KEY=...    (for 04 Contextual Retrieval, or pass --openai)
#   OPENROUTER_API_KEY=...   (optional OpenAI-compatible alternative for 06, 07, 08, 09)
#   PAGEINDEX_API_KEY=...    (free tier at https://docs.pageindex.ai for 09)
```

Then run the rest of the progression in order:

```bash
python src/02_naive_rag.py                     # See Naive RAG succeed, then fail on exact terms
python src/04_contextual_retrieval.py          # Anthropic-style chunk contextualization (or --openai)
python src/06_query_transformation.py          # Rewriting, Multi-Query, HyDE, Step-Back
python src/07_full_advanced_rag_pipeline.py    # Side-by-side Naive vs. Hybrid vs. Full Advanced RAG
python src/08_context_rot_experiment.py        # Multi-hop Context Rot experiment (Tiny -> XL)
python src/09_pageindex_vectorless_rag.py      # Vectorless tree-reasoning RAG on a real arXiv PDF
```

### 4. Or Explore via Notebooks

Open either notebook in Jupyter Lab / VS Code / Google Colab:
- [`notebooks/01_rag_from_first_principles.ipynb`](notebooks/01_rag_from_first_principles.ipynb)
- [`notebooks/02_why_rag_breaks_and_pageindex.ipynb`](notebooks/02_why_rag_breaks_and_pageindex.ipynb)

---

## 9. Homework Challenges and References

Ready to test yourself on your own documents? Check out [`docs/07-homework-and-evaluation.md`](docs/07-homework-and-evaluation.md) for:
- A complete **Failure-to-Fix Diagnostic Table**
- **5 Hands-On Challenges** (Cross-Encoder vs. LLM Reranker, Multi-Query vs. HyDE, PageIndex on your PDF, Vector RAG vs. PageIndex 10-question shootout, Context Engineering sensitivity tests)

### Primary References
- **Anthropic — Contextual Retrieval:** [anthropic.com/news/contextual-retrieval](https://www.anthropic.com/news/contextual-retrieval)
- **Chroma Research — Context Rot:** [research.trychroma.com/context-rot](https://research.trychroma.com/context-rot)
- **ChatGPT Memory Architecture:** [manthanguptaa.in/posts/chatgpt_memory/](https://manthanguptaa.in/posts/chatgpt_memory/)
- **PageIndex (Vectorless RAG):** [pageindex.ai/blog/pageindex-intro](https://pageindex.ai/blog/pageindex-intro) | [github.com/VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex)

---

**Start Reading:** [01. Why RAG? Core Problems, Workflow, and Foundations →](docs/01-why-rag-and-foundations.md)

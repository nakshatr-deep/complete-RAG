# 01. Why RAG? Core Problems, Workflow, and Foundations

> **"It only knows training data. Your docs don't exist in its world."**

Large Language Models (LLMs) are remarkably capable, yet out of the box they fail on private, live, or organization-specific questions. **Retrieval-Augmented Generation (RAG)** bridges that gap by retrieving relevant facts at query time and placing them directly into the model's prompt.

---

## Table of Contents

- [1. The Core Problem: Why LLMs Need RAG](#1-the-core-problem-why-llms-need-rag)
- [2. How the RAG Loop Works](#2-how-the-rag-loop-works)
- [3. Decision Matrix: Context Window vs. Fine-Tuning vs. RAG](#3-decision-matrix-context-window-vs-fine-tuning-vs-rag)
- [4. The End-to-End RAG Pipeline](#4-the-end-to-end-rag-pipeline)
- [5. Build It, Break It, Fix It: The RAG Upgrade Path](#5-build-it-break-it-fix-it-the-rag-upgrade-path)
- [6. Minimal Naive RAG Code Example](#6-minimal-naive-rag-code-example)

---

## 1. The Core Problem: Why LLMs Need RAG

An off-the-shelf LLM suffers from three fundamental limitations:

1. **Frozen in Time**
   LLMs only know what existed in their training data before their knowledge cutoff. They have zero awareness of current events, newly released products, or recent policy updates.
2. **No Private Knowledge**
   They have never seen your company handbook, internal engineering wikis, Slack threads, customer tickets, or database records.
3. **Confident Hallucination**
   When an LLM does not know an answer, it often does not say *"I don't know."* Instead, it predicts plausible-sounding words and confidently invents false facts.

RAG solves all three without retraining the model: instead of asking the LLM to recall facts from memory, you look up the relevant documents first and ask the LLM to answer **strictly from those retrieved documents**.

---

## 2. How the RAG Loop Works

At a high level, RAG follows a three-verb formula:

```text
User Question  -->  RETRIEVE  -->  AUGMENT prompt  -->  GENERATE answer
```

Here is the 6-step runtime flow between your **User**, your **Application**, your **Data Sources** (Vector DB, Keyword Index, APIs), and the **LLM**:

```mermaid
flowchart LR
    U["User"] -- "1. Query" --> A["Application"]
    A -- "2. Retrieval Query" --> D["Data Sources\n(Vector DB / BM25 / API)"]
    D -- "3. Retrieved Chunks" --> A
    A -- "4. Query + Retrieved Chunks" --> L["Generator (LLM)"]
    L -- "5. Grounded Answer" --> A
    A -- "6. Answer + Citations" --> U
```

### Step-by-Step Breakdown

1. **User asks a question** (e.g., *"What is the home office stipend for remote workers?"*).
2. **Application searches your knowledge base** using semantic embeddings, keyword search (BM25), or tree navigation.
3. **Data store returns the top matching snippets (chunks)** along with metadata (source file, title, page, date).
4. **Application augments the prompt** by combining system grounding rules, the retrieved chunks, and the user's question.
5. **LLM generates a response** grounded in those exact chunks and cites the sources.
6. **Application returns the answer** (and citations) to the user.

---

## 3. Decision Matrix: Context Window vs. Fine-Tuning vs. RAG

RAG is not always the right tool. Before building a vector pipeline, choose the simplest strategy that solves your actual problem:

| Strategy | When to Use | Why / Trade-offs |
| :--- | :--- | :--- |
| **Context Window (Stuffing)** | Small knowledge base (`< 500 pages`) that fits comfortably in the prompt | Zero retrieval infrastructure needed. Fast to prototype, though performance degrades on very long contexts due to [Context Rot](05-why-rag-breaks-context-rot.md). |
| **Fine-Tuning** | Model needs a **new skill, style, tone, or output format** | Teaches *how* to behave or speak in a domain dialect—**not** reliable for injecting fast-changing facts or private records. |
| **RAG** | Model **doesn't KNOW something** (external, private, or frequently updated data) | Keeps knowledge up-to-date, supports access control/filtering, and enables verifiable source citations. |

> **Rule of Thumb:** Fine-tuning changes *how* the model speaks; RAG changes *what* the model knows. Many production systems combine both—fine-tuned behavior paired with RAG for factual grounding.

---

## 4. The End-to-End RAG Pipeline

A complete production RAG system has two distinct phases: an **offline Ingestion pipeline** (preparing your documents) and an **online Retrieval + Generation pipeline** (answering user queries).

```mermaid
flowchart TB
    subgraph ING["Offline Ingestion Pipeline"]
        direction LR
        I1["Raw Docs\n(PDF, Word, HTML)"] --> I2["Parse\n(Structure-Aware)"]
        I2 --> I3["Chunk\n(Natural Boundaries)"]
        I3 --> I4["Contextualize\n(Prepend Summary)"]
        I4 --> I5["Embed\n(Vectors)"]
        I5 --> I6["Store\n(Vector DB + Metadata)"]
    end

    subgraph RET["Online Retrieval & Generation Pipeline"]
        direction LR
        R1["User Question"] --> R2["Transform Query\n(Rewrite / HyDE)"]
        R2 --> R3["Hybrid Search\n(Dense + BM25 + Filter)"]
        R3 --> R4["Rerank\n(Cross-Encoder)"]
        R4 --> R5["Compress & Prompt\n(Cite Sources)"]
        R5 --> R6["LLM Answer\n(With Citations)"]
    end

    I6 -. "Queried at Runtime" .-> R3
```

---

## 5. Build It, Break It, Fix It: The RAG Upgrade Path

The best way to learn RAG is iteratively—**build the simplest version, discover exactly where it breaks, and apply the specific upgrade that fixes that failure mode**:

| Level | Technique | What It Fixes |
| :--- | :--- | :--- |
| **Level 0** | **Context Window Stuffing** | Works for small docs (`< 500 pages`) without any search layer. |
| **Level 1** | **Naive Semantic Search** | Handles larger doc sets by retrieving only top-k embedding matches. |
| **Level 2** | **Better Chunking (Recursive / Structure-Aware)** | Fixes broken sentences and split ideas caused by naive fixed-size cuts. |
| **Level 3** | **Contextual Retrieval (Anthropic's Approach)** | Fixes chunks that lose identity (e.g., *"revenue grew 3%"* without company/quarter). |
| **Level 4** | **Hybrid Search (Semantic + BM25 + RRF)** | Fixes exact dates (`2024-09-15`), error codes (`HTTP 429`), IDs (`AUTH-2847`), and commands (`/deploy rollback`). |
| **Level 5** | **Reranking (Cross-Encoder / LLM)** | Fixes noisy top-k lists by deeply scoring `(query, candidate)` pairs and moving true answers to `#1`. |
| **Level 6** | **Query Transformation (Rewriting, Multi-Query, HyDE, Step-Back)** | Bridges the vocabulary gap between short user questions and detailed document answers. |
| **Level 7** | **Reasoning / Agentic Retrieval (PageIndex, Self-RAG, RLM)** | Eliminates destructive chunking on complex structured documents via tree navigation or code exploration. |

---

## 6. Minimal Naive RAG Code Example

Here is the core loop of **Naive RAG** (see full runnable code in [`src/02_naive_rag.py`](../src/02_naive_rag.py)):

```python
import chromadb
from openai import OpenAI

oai = OpenAI()
chroma = chromadb.Client()
collection = chroma.create_collection("naive_rag", metadata={"hnsw:space": "cosine"})


def get_embedding(text: str) -> list[float]:
    return oai.embeddings.create(input=[text], model="text-embedding-3-small").data[0].embedding


def naive_rag(question: str, k: int = 5) -> str:
    # 1. RETRIEVE: Find top-k chunks semantically closest to the question
    results = collection.query(query_embeddings=[get_embedding(question)], n_results=k)
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    # 2. AUGMENT: Format chunks with explicit source labels
    context = "\n".join(f"[Source: {m['title']}]\n{d}" for d, m in zip(docs, metas))

    # 3. GENERATE: Constrain the LLM strictly to the retrieved context
    resp = oai.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": f"""Answer based ONLY on the context below.
If the context doesn't have the answer, say "I don't have enough information."
Cite your sources.

Context:
{context}

Question: {question}

Answer:""",
            }
        ],
    )
    return resp.choices[0].message.content
```

### Where Naive RAG Works vs. Where It Breaks

On clean, conceptual questions like *"What was ACME's total revenue in Q3 2024?"*, Naive RAG passes easily.
But as soon as you query:
- **Specific dates:** *"What changed on `2024-09-15`?"*
- **Exact commands or identifiers:** *"What is the Slack command to trigger a rollback?"* or *"What was the `RS256` migration?"*
- **Cross-document synthesis:** *"What is ACME's overall AI strategy and how does it connect to their current products?"*

Naive semantic search frequently retrieves the wrong chunks—even if the LLM tries to guess around them. To fix that, we start at the beginning of the pipeline: **Ingestion & Chunking**.

---

**Next:** [02. Ingestion: Document Loading, Parsing, and Chunking Strategies →](02-ingestion-parsing-chunking.md)

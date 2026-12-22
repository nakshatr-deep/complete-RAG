# 06. The Vectorless Frontier: PageIndex & The Evolution of RAG

> **"Similarity != Relevance."**  
> **"Key: PageIndex preserves document structure that chunking destroys."**

Even Advanced RAG (Hybrid Search + Reranking + HyDE) still starts by **chopping documents into chunks** and guessing relevance via **embedding similarity**. For long, structured documents like SEC filings, legal contracts, textbooks, or research papers, there is a fundamentally different paradigm: **reasoning-based, vectorless retrieval**.

---

## Table of Contents

- [1. Why Similarity Is Not Relevance](#1-why-similarity-is-not-relevance)
- [2. What Is PageIndex? (Vectorless, Tree-Based RAG)](#2-what-is-pageindex-vectorless-tree-based-rag)
- [3. Vector RAG vs. PageIndex Comparison](#3-vector-rag-vs-pageindex-comparison)
- [4. How PageIndex Works Under the Hood](#4-how-pageindex-works-under-the-hood)
- [5. Code Example: Indexing and Querying a Research Paper PDF](#5-code-example-indexing-and-querying-a-research-paper-pdf)
- [6. The RAG Evolution Spectrum (Phases 1 to 4)](#6-the-rag-evolution-spectrum-phases-1-to-4)

---

## 1. Why Similarity Is Not Relevance

Vector similarity measures **surface topic closeness**, not **whether a passage actually answers a reasoning question**:

- A table of contents entry or executive summary might have high cosine similarity to your question while containing zero actual numbers.
- Multi-hop financial or technical questions (e.g., *"Look up Note 14 on debt covenants and cross-check it with Q3 cash flow"*) break across arbitrary 500-token chunks.
- **Chunking destroys hierarchy**—once you shred a 200-page PDF into flat chunks, the retriever forgets which chapter, section, or table a paragraph belongs to.

---

## 2. What Is PageIndex? (Vectorless, Tree-Based RAG)

**PageIndex** skips vector databases, embeddings, and arbitrary chunking altogether:

1. **Builds a Hierarchical Tree Index** from the document's natural structure (chapters, sections, subsections, page ranges, and node summaries)—just like an intelligent Table of Contents.
2. **Active Tree Reasoning:** At query time, the LLM reads the compact tree structure and **reasons step-by-step** about which section node IDs (`[0004]`, `[0012]`, etc.) contain the answer.
3. **Targeted Page Retrieval:** Only those exact pages/sections are retrieved and sent to the LLM for the final answer.

```mermaid
flowchart LR
    PDF["Long Structured PDF\n(Research Paper / 10-K Filing)"] --> TREE["1. Build Tree Index\nChapters -> Sections -> Page Ranges + Summaries"]
    Q["User Question"] --> REASON["2. LLM Tree Navigation\nReads tree & selects exact node IDs"]
    TREE --> REASON
    REASON -- "Selected Pages Only" --> GEN["3. Answer Generation\nHigh signal, zero chunking loss"]
```

---

## 3. Vector RAG vs. PageIndex Comparison

| Feature | Traditional Vector RAG | PageIndex (Vectorless RAG) |
| :--- | :--- | :--- |
| **Retrieval Mechanism** | Similarity (Embeddings + ANN) | **Reasoning** (Tree Index navigation) |
| **Chunking** | Arbitrary splits (fixed/recursive) | **Natural sections & pages** |
| **Document Structure** | Destroyed by chunking | **Preserved** (hierarchy intact) |
| **Navigation Style** | Passive (`Top-K` dump) | **Active** (LLM walks the tree) |
| **Multi-Hop Reasoning** | Hard / Unreliable | **Natural / Native** |
| **FinanceBench Accuracy** | **`54%`** (Naive RAG) | **`98.7%`** (PageIndex) |

---

## 4. How PageIndex Works Under the Hood

You don't have to treat PageIndex like a black box. In Section 3.3 ("Peek Behind the Curtain") of [`src/09_pageindex_vectorless_rag.py`](../src/09_pageindex_vectorless_rag.py), we print the tree generated from a PDF and hand it directly to an LLM with:

```text
You are navigating a research paper to answer a question.

Here is the document's tree structure:
[0001] Introduction (pages 1-3)
  Summary: ...
[0002] Approach (pages 4-10)
  [0003] Reinforcement Learning (pages 5-8)
    Summary: ...
...

Question: What reward signals did they use during RL training?

Which sections (node IDs) would you look at? Explain your reasoning step by step.
```

The LLM navigates the tree just like a human expert skimming a Table of Contents—**no vectors, no embeddings, and no blind Top-K guessing**.

---

## 5. Code Example: Indexing and Querying a Research Paper PDF

Full runnable script: [`src/09_pageindex_vectorless_rag.py`](../src/09_pageindex_vectorless_rag.py).

```python
import time
import requests
from pageindex import PageIndexClient

pi_client = PageIndexClient(api_key=os.environ["PAGEINDEX_API_KEY"])

# 1. Download a sample research paper (DeepSeek-R1)
pdf_path = "./sample_paper.pdf"
resp = requests.get("https://arxiv.org/pdf/2501.12948.pdf")
with open(pdf_path, "wb") as f:
    f.write(resp.content)

# 2. Submit PDF to build the hierarchical tree index
doc_id = pi_client.submit_document(pdf_path)["doc_id"]

while True:
    status = pi_client.get_document(doc_id)["status"]
    if status == "completed":
        break
    if status == "failed":
        raise RuntimeError("PageIndex processing failed")
    time.sleep(10)

# 3. Inspect tree & query using reasoning-based retrieval
tree = pi_client.get_tree(doc_id)
response = pi_client.chat_completions(
    messages=[{"role": "user", "content": "What training methodology did they use for the reasoning model?"}],
    doc_id=doc_id,
)
print(response["choices"][0]["message"]["content"])
```

---

## 6. The RAG Evolution Spectrum (Phases 1 to 4)

Zooming out across the entire field, retrieval systems are evolving from **passive dumping** toward **active model agency**:

```mermaid
flowchart LR
    P1["Phase 1: Naive RAG\nPassive Retrieval\nEmbed -> Search -> Stuff"] --> P2["Phase 2: Advanced RAG\nSmarter Retrieval\nHybrid + Reranking + HyDE"]
    P2 --> P3["Phase 3: PageIndex\nReasoning Retrieval\nVectorless Tree Navigation"]
    P3 --> P4["Phase 4: RLM / Agentic RAG\nActive Exploration\nModel writes code & tools to inspect context"]
```

| Phase | Paradigm | Core Idea |
| :--- | :--- | :--- |
| **Phase 1: Naive RAG** | Passive Retrieval | Embed, search Top-K, stuff into prompt. Model passively accepts whatever came back. |
| **Phase 2: Advanced RAG** | Smarter Retrieval | Hybrid Search (BM25 + Dense + RRF), Contextual Retrieval, Cross-Encoder Reranking, HyDE. |
| **Phase 3: PageIndex** | Reasoning Retrieval | Vectorless, tree-based navigation. Model reasons over document structure instead of guessing with cosine distance. |
| **Phase 4: RLM (Recursive Language Models) & Agentic RAG** | Active Exploration | Context treated as an environment: the model writes code, runs grep/search tools, verifies answers (Self-RAG), or traverses knowledge graphs (GraphRAG / RAPTOR). |

> **The Unifying Trend:** *Giving the model more control over its own context.*

---

**Previous:** [← 05. Why RAG Breaks: Context Rot & Distractors](05-why-rag-breaks-context-rot.md)  
**Next:** [07. Hands-On Homework, Failure Checklist & References →](07-homework-and-evaluation.md)

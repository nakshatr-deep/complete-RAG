# 07. Hands-On Homework, Failure Checklist & References

Learning RAG ends in mastery only when you **break your own pipeline on your own data** and diagnose which specific upgrade fixes each failure. Use this guide as your lab manual and debugging playbook.

---

## Table of Contents

- [1. Diagnostic Checklist: Which Upgrade Fixes Which Failure?](#1-diagnostic-checklist-which-upgrade-fixes-which-failure)
- [2. Part A Homework: First-Principles RAG (ACME / Your Own Docs)](#2-part-a-homework-first-principles-rag)
- [3. Part B Homework: Advanced RAG and PageIndex Challenges](#3-part-b-homework-advanced-rag-and-pageindex-challenges)
- [4. Curated References and Further Reading](#4-curated-references-and-further-reading)

---

## 1. Diagnostic Checklist: Which Upgrade Fixes Which Failure?

Always inspect **retrieved chunks first**, not just the final LLM answer. An LLM can sound persuasive while hallucinating around bad chunks.

| Observed Failure | Root Cause | Recommended Fix |
| :--- | :--- | :--- |
| Answers miss half a rule or cut off mid-sentence | Naive fixed-size splitting broke paragraphs | **Recursive / Structure-aware chunking** (Level 2) |
| Queries for dates (`2024-09-15`), IDs (`AUTH-2847`), or commands (`/deploy rollback`) return wrong docs | Dense embeddings blur exact literals | **Hybrid Search: Dense + BM25 + RRF** (Level 4) |
| Retrieved chunk says *"revenue grew 3%"* without naming the company or year | Chunk lost surrounding document identity | **Contextual Retrieval** (Level 3) or **Parent-Child chunks** |
| Right chunk is ranked #7, pushed out by 4 similar distractor docs | Bi-encoder cosine similarity lacks deep query-doc attention | **Cross-Encoder Reranking** (`ms-marco-MiniLM-L-6-v2`) (Level 5) |
| Wrong year/department docs clutter search results | Searching the entire DB instead of scoping first | **Metadata Filtering** (`filter={"year": 2024}`) |
| Short/vague user questions miss verbose technical docs | Vocabulary mismatch (`"can't log in"` vs `"HTTP 429"`) | **Query Transformation: Rewriting, Multi-Query, HyDE, Step-Back** (Level 6) |
| LLM forgets details in huge prompts or loses multi-hop links | **Context Rot** / diluted attention budget | **Contextual Compression**, smaller Top-K, or **PageIndex** |
| Complex tables, multi-page financial/legal reasoning fails across chunk splits | Chunking destroys document structure | **Structure-aware parsing** (`Docling` / `LlamaParse`) or **PageIndex** (Phase 3) |

---

## 2. Part A Homework: First-Principles RAG

From [`notebooks/01_rag_from_first_principles.ipynb`](../notebooks/01_rag_from_first_principles.ipynb):

1. **Swap in Your Own Documents:** Replace the ACME sample docs in `src/datasets.py` with your own lecture notes, textbook chapters, or project READMEs.
2. **Compare Two Chunking Strategies:** Run `chunk_fixed` vs. `chunk_recursive` (or header-based chunking) on your data. Which preserves complete ideas better?
3. **Collect Your Failure Cases:** Log 5–10 queries that break Naive RAG on your docs—separate them into *exact term failures*, *date/ID failures*, and *cross-document synthesis failures*.
4. **Apply Upgrades One by One:** Verify whether Hybrid Search fixes the exact term queries, Contextual Retrieval fixes cross-document context, and Cross-Encoder Reranking lifts the gold chunks to Rank #1.

---

## 3. Part B Homework: Advanced RAG and PageIndex Challenges

From [`notebooks/02_why_rag_breaks_and_pageindex.ipynb`](../notebooks/02_why_rag_breaks_and_pageindex.ipynb):

### Challenge 1: Cross-Encoder vs. LLM Reranker
Replace the LLM prompt reranker in `src/05_reranking_and_compression.py` with `cross-encoder/ms-marco-MiniLM-L-6-v2`. Measure latency, token cost, and Top-3 ranking quality side by side.

### Challenge 2: Multi-Query Retrieval vs. HyDE
Generate 3 variations of a vague query (*"Our users can't log in, what could be wrong?"*), search with each, union/deduplicate results, and compare recall against HyDE (`src/06_query_transformation.py`).

### Challenge 3: PageIndex on Your Own PDF
Upload your own multi-page PDF to `src/09_pageindex_vectorless_rag.py`. Print the generated tree and compare its sections/summaries against the actual PDF Table of Contents.

### Challenge 4: Vector RAG vs. PageIndex Shootout
Write 10 challenging questions (including multi-hop and table/section references) about `sample_paper.pdf`. Run both your Advanced Vector RAG pipeline and PageIndex, and manually score **Correctness**, **Completeness**, and **Citation Accuracy**.

### Challenge 5: Context Engineering Sensitivity
Systematically vary chunk size (`50`, `100`, `250`, `500` words), `top_k` (`2`, `5`, `10`, `15`), and chunk ordering (best-first vs. best-last). Observe how strongly small context edits shift LLM accuracy.

---

## 4. Curated References and Further Reading

- **Anthropic — Contextual Retrieval:** [anthropic.com/news/contextual-retrieval](https://www.anthropic.com/news/contextual-retrieval)
- **Chroma Research — Context Rot:** [research.trychroma.com/context-rot](https://research.trychroma.com/context-rot)
- **ChatGPT Memory Architecture Analysis:** [manthanguptaa.in/posts/chatgpt_memory/](https://manthanguptaa.in/posts/chatgpt_memory/)
- **PageIndex — Vectorless, Reasoning-Based RAG:** [pageindex.ai/blog/pageindex-intro](https://pageindex.ai/blog/pageindex-intro) | [github.com/VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex) | [docs.pageindex.ai](https://docs.pageindex.ai)

---

**Previous:** [← 06. The Vectorless Frontier: PageIndex & Future](06-vectorless-rag-pageindex-and-future.md)  
**Back to:** [Repository Home (`README.md`)](../README.md)

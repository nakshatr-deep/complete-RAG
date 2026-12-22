# 02. Ingestion: Document Loading, Parsing, and Chunking Strategies

> **"If your parser can't handle structure, your RAG is broken before it starts."**  
> **"This is where 80% of RAG systems fail. Every cut destroys context."**

Before you ever pick a vector database or prompt an LLM, your documents must be extracted and split into searchable units. Poor parsing and arbitrary chunking are the #1 silent killers of RAG accuracy.

---

## Table of Contents

- [1. Ingestion Part 1: Document Loading and Parsing](#1-ingestion-part-1-document-loading-and-parsing)
- [2. Ingestion Part 2: Why Chunking Matters](#2-ingestion-part-2-why-chunking-matters)
- [3. Chunking Strategies Compared](#3-chunking-strategies-compared)
- [4. Code Comparison: Fixed-Size vs. Recursive Chunking](#4-code-comparison-fixed-size-vs-recursive-chunking)
- [5. Advanced Chunking Patterns](#5-advanced-chunking-patterns)

---

## 1. Ingestion Part 1: Document Loading and Parsing

### Garbage In, Garbage Out

Real-world enterprise documents are almost never clean `.txt` files. Extracting raw text naively introduces silent corruption:

| File Format | Common Failure When Naively Parsed | Impact on RAG |
| :--- | :--- | :--- |
| **PDFs** | Multi-column text scrambled; tables destroyed or misaligned across lines | Financial numbers decouple from column headers (`$2.1B` loses what it measures) |
| **Word (`.docx`)** | Structural headers, hierarchy, and document metadata stripped away | Subsections merge into unrelated paragraphs; losing section titles hurts relevance |
| **HTML / Web Pages** | Navigation bars, sidebars, cookie banners, and footers included in text | Every chunk gets polluted with repeated site-wide menu keywords |

### Recommended Document Parsing Tools

Instead of basic text extraction (`pdftotext` or raw `pypdf` alone for complex layouts), prefer structure-aware parsers:

| Tool | Best For |
| :--- | :--- |
| **Unstructured.io** | General-purpose, multi-format ingestion (PDF, HTML, Word, Markdown, emails) |
| **LlamaParse** | Complex PDFs with dense tables, charts, and multi-column layouts |
| **Docling** | High-speed, open-source, structure-aware parsing preserving headings and tables |

### Preserve Hierarchy Whenever Possible

Documents have an explicit logical tree:

```mermaid
flowchart TD
    T["Document Title\n(e.g., ACME Q3 2024 Report)"] --> C1["Chapter / Section 1\nRevenue and Growth"]
    T --> C2["Chapter / Section 2\nProduct Launches"]
    C1 --> S1["Subsection 1.1\nCloud Services"]
    C1 --> S2["Subsection 1.2\nHardware Sales"]
    C2 --> S3["Subsection 2.1\nACME Shield"]
    S1 --> P1["Paragraph 1.1.1"]
    S1 --> P2["Paragraph 1.1.2"]
    S2 --> P3["Paragraph 1.2.1"]
    S3 --> P4["Paragraph 2.1.1"]
```

When your parser keeps headings and metadata intact, downstream chunkers and retrievers know *where* every sentence lives.

---

## 2. Ingestion Part 2: Why Chunking Matters

Once you have clean text, you cannot embed an entire 200-page manual as a single vector—one vector averages all meanings together and loses fine-grained facts. Nor can you fit everything in the prompt without triggering **Context Rot**.

So we split documents into **chunks**. The tension is fundamental:
- **Too small:** A chunk lacks surrounding context (e.g., `"It requires VP approval."` — *what* requires VP approval?).
- **Too large:** The embedding becomes diluted across multiple topics, and retrieved chunks inject noise into the LLM prompt.

---

## 3. Chunking Strategies Compared

| Strategy | How It Works | Measured Faithfulness | Pros & Cons |
| :--- | :--- | :--- | :--- |
| **Fixed-Size Chunking** | Split blindly every `N` tokens/words with fixed overlap | **~0.47** | Fast and simple, **but frequently cuts mid-sentence and mid-thought**. |
| **Recursive Chunking** | Try splitting on natural separators in order: paragraphs (`\n\n`) -> sentences (`. `) -> words/chars | **~0.80** | Respects natural semantic boundaries; keeps related sentences together. |
| **Structure-Aware Chunking** | Split along Markdown headings (`#`, `##`), HTML sections, or PDF layout blocks | High (domain-dependent) | Preserves section titles and logical scope; prevents bleeding across topics. |
| **AST-Based Chunking** | Parse source code into an Abstract Syntax Tree; split by functions/classes | Ideal for codebases | Never cuts a function or class definition in half. |
| **Parent-Child Chunking** | **Embed small** child chunks for sharp retrieval; **retrieve large** parent chunks for LLM context | High precision + rich context | Solves the small-vs-large trade-off directly. |

> **Key Takeaway:** Moving from Fixed-Size (`~0.47` faithfulness) to Recursive Chunking (`~0.80` faithfulness) is one of the highest-impact upgrades in any RAG pipeline.

---

## 4. Code Comparison: Fixed-Size vs. Recursive Chunking

Below is the exact comparison implemented in [`src/01_chunking_strategies.py`](../src/01_chunking_strategies.py) (which runs 100% locally with **no API keys**):

```python
from typing import List


def chunk_fixed(text: str, chunk_size: int = 200, overlap: int = 50) -> List[str]:
    """Naive approach: split text into fixed-size word chunks with overlap."""
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def chunk_recursive(text: str, max_size: int = 200) -> List[str]:
    """Better approach: split on natural boundaries (paragraphs, then sentences)."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []

    for para in paragraphs:
        if len(para.split()) <= max_size:
            chunks.append(para)
        else:
            # Paragraph exceeds max_size -> fall back to sentence boundaries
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

### What Changes When You Run It?

- **`chunk_fixed`:** Arbitrarily stops at word 100—often right in the middle of a sentence about revenue or employee headcount—and repeats 20 words into the next chunk without completing the idea cleanly.
- **`chunk_recursive`:** Keeps `"Revenue and Growth"`, `"Employee Growth"`, and `"Product Launches"` intact as coherent topical units.

Try running it yourself:

```bash
python src/01_chunking_strategies.py
```

---

## 5. Advanced Chunking Patterns

### A. Structure-Aware (Section Headers)

When documents have headings (like Markdown `#` / `##` or section labels), attach the heading to every child chunk so the chunk never loses its topic:

```text
[Section: Authentication System > Known Issues]
- Token blacklist in Redis is not replicated across regions (tracked in JIRA AUTH-2847).
```

### B. Parent-Child Retrieval ("Embed Small, Retrieve Large")

1. Split a section into a **Parent Chunk** (e.g., 500–800 tokens).
2. Split that Parent Chunk into smaller **Child Chunks** (e.g., 100–150 tokens) and embed *only* the children.
3. At query time, match the user's question against the sharp child embeddings, **but hand the entire Parent Chunk to the LLM** so the model has complete surrounding context.

### C. Semantic Chunking

Use an embedding model to compute similarity between adjacent sentences. Whenever semantic similarity drops sharply between sentence $i$ and sentence $i+1$, start a new chunk—splitting by *shift in meaning* rather than character count.

---

**Previous:** [← 01. Why RAG? Foundations](01-why-rag-and-foundations.md)  
**Next:** [03. Embeddings and Vector Databases →](03-embeddings-and-vector-dbs.md)

"""Lesson 09: PageIndex — Vectorless, Reasoning-Based RAG.

Instead of chunking and embeddings, PageIndex parses a PDF into a hierarchical
tree of sections and uses LLM reasoning to navigate directly to relevant pages.

Requires:
  - PAGEINDEX_API_KEY (https://docs.pageindex.ai)
  - Optional: OPENAI_API_KEY or OPENROUTER_API_KEY for Section 3 ("Peek Behind the Curtain")

Usage:
    python src/09_pageindex_vectorless_rag.py
    python src/09_pageindex_vectorless_rag.py --doc-id <existing_doc_id>
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from src.config import chat_completion, get_llm_client_and_model, require_env

DEFAULT_PDF_URL = "https://arxiv.org/pdf/2501.12948.pdf"
DEFAULT_PDF_PATH = Path("sample_paper.pdf")


def print_tree(nodes: List[Dict], indent: int = 0) -> None:
    """Pretty-print a PageIndex hierarchical document tree."""
    for node in nodes:
        prefix = "  " * indent + ("|-- " if indent > 0 else "")
        page_range = f"(pages {node.get('start_index', '?')}-{node.get('end_index', '?')})"
        print(f"{prefix}{node.get('title', 'Untitled')} {page_range}")
        summary = node.get("summary")
        if summary:
            short = summary[:100] + "..." if len(summary) > 100 else summary
            print(f"{'  ' * indent}  Summary: {short}")
        if node.get("nodes"):
            print_tree(node["nodes"], indent + 1)


def tree_to_text(nodes: List[Dict], indent: int = 0) -> List[str]:
    """Serialize tree nodes with node_id and page ranges for explicit LLM reasoning."""
    lines: List[str] = []
    for node in nodes:
        prefix = "  " * indent
        lines.append(
            f"{prefix}[{node.get('node_id', '?')}] {node.get('title', 'Untitled')} "
            f"(pages {node.get('start_index', '?')}-{node.get('end_index', '?')})"
        )
        if node.get("summary"):
            lines.append(f"{prefix}  Summary: {node['summary'][:150]}")
        if node.get("nodes"):
            lines.extend(tree_to_text(node["nodes"], indent + 1))
    return lines


def submit_and_wait(pi_client, pdf_path: Path) -> str:
    """Submit a PDF to PageIndex and wait until tree generation completes."""
    print(f"Submitting '{pdf_path}' to PageIndex for tree generation (1-3 minutes)...")
    result = pi_client.submit_document(str(pdf_path))
    doc_id = result["doc_id"]
    print(f"  Document ID: {doc_id}")

    while True:
        status = pi_client.get_document(doc_id)["status"]
        if status == "completed":
            print("[OK] Tree generation complete!")
            return doc_id
        if status == "failed":
            raise RuntimeError(f"PageIndex failed to process document {doc_id}")
        print(f"  Status: {status}...")
        time.sleep(10)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vectorless, reasoning-based RAG with PageIndex.")
    parser.add_argument("--pdf-url", default=DEFAULT_PDF_URL, help="PDF URL to download if --pdf-path is missing.")
    parser.add_argument("--pdf-path", default=str(DEFAULT_PDF_PATH), help="Local PDF path.")
    parser.add_argument("--doc-id", default=None, help="Reuse an already indexed PageIndex doc_id.")
    args = parser.parse_args()

    from pageindex import PageIndexClient

    api_key = require_env("PAGEINDEX_API_KEY", "Get a free API key at https://docs.pageindex.ai")
    pi_client = PageIndexClient(api_key=api_key)
    print("[OK] PageIndex client initialized")

    if args.doc_id:
        doc_id = args.doc_id
    else:
        pdf_path = Path(args.pdf_path)
        if not pdf_path.exists():
            print(f"Downloading sample PDF from {args.pdf_url}...")
            resp = requests.get(args.pdf_url, timeout=60)
            resp.raise_for_status()
            pdf_path.write_bytes(resp.content)
            print(f"[OK] Downloaded {len(resp.content) // 1024} KB to {pdf_path}")
        doc_id = submit_and_wait(pi_client, pdf_path)

    # 1. Inspect Tree Structure
    tree = pi_client.get_tree(doc_id)
    print("\nDocument Tree Structure:")
    print("=" * 70)
    if isinstance(tree, list):
        print_tree(tree)
        tree_text = "\n".join(tree_to_text(tree))
    elif isinstance(tree, dict) and "nodes" in tree:
        print(f"Document: {tree.get('doc_name', 'Unknown')}")
        print_tree(tree["nodes"])
        tree_text = "\n".join(tree_to_text(tree["nodes"]))
    else:
        tree_text = json.dumps(tree, indent=2)[:3000]
        print(tree_text)

    # 2. Query with Reasoning-Based Retrieval
    questions = [
        "What training methodology did they use for the reasoning model?",
        "What benchmarks did they evaluate on and what were the key results?",
        "How does their approach compare to OpenAI's o1?",
    ]
    print("\nQuerying with PageIndex (Reasoning-Based Retrieval):")
    print("=" * 70)
    for q in questions:
        print(f"\nQuestion: {q}")
        print("-" * 40)
        response = pi_client.chat_completions(
            messages=[{"role": "user", "content": q}],
            doc_id=doc_id,
        )
        answer = response["choices"][0]["message"]["content"]
        print(answer[:600])
        if len(answer) > 600:
            print(f"... ({len(answer)} chars total)")
        time.sleep(2)

    # 3. Peek Behind the Curtain — Explicit Tree Reasoning via LLM
    try:
        client, model = get_llm_client_and_model(prefer_openrouter=True)
    except EnvironmentError:
        print("\n[INFO] Skipping 'Peek Behind the Curtain' (set OPENAI_API_KEY or OPENROUTER_API_KEY to run).")
        return

    peek_query = "What reward signals did they use during RL training?"
    peek_prompt = (
        "You are navigating a research paper to answer a question.\n\n"
        f"Here is the document's tree structure:\n\n{tree_text}\n\n"
        f"Question: {peek_query}\n\n"
        "Which sections (node IDs) would you look at? Explain your reasoning step by step."
    )
    print("\n" + "=" * 70)
    print(f"PEEK BEHIND THE CURTAIN | Question: {peek_query}")
    print("=" * 70)
    print(chat_completion(client, [{"role": "user", "content": peek_prompt}], model=model, max_tokens=500))


if __name__ == "__main__":
    main()

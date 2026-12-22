"""Lesson 01: Chunking Strategies — Fixed-Size vs. Recursive vs. Structure-Aware.

Runs 100% locally with no API keys required.

Usage:
    python src/01_chunking_strategies.py
"""

from pathlib import Path
import sys

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets import ACME_DOCUMENTS
from src.rag_utils import chunk_fixed, chunk_recursive, chunk_with_headers


def main() -> None:
    sample_doc = ACME_DOCUMENTS[0]
    sample_text = sample_doc["content"]

    fixed = chunk_fixed(sample_text, chunk_size=100, overlap=20)
    recursive = chunk_recursive(sample_text, max_size=100)
    structured = chunk_with_headers(sample_text, title=sample_doc["title"], max_size=100)

    print("=" * 70)
    print(f"DOCUMENT: {sample_doc['title']} ({len(sample_text.split())} words)")
    print("=" * 70)

    print("\n1) FIXED-SIZE CHUNKING (naive baseline — faithfulness ~0.47)")
    print("-" * 70)
    for i, c in enumerate(fixed[:3], start=1):
        print(f"\nChunk {i} ({len(c.split())} words):")
        print(c[:180], "...")

    print("\n2) RECURSIVE CHUNKING (natural boundaries — faithfulness ~0.80)")
    print("-" * 70)
    for i, c in enumerate(recursive[:3], start=1):
        print(f"\nChunk {i} ({len(c.split())} words):")
        print(c[:180], "...")

    print("\n3) STRUCTURE-AWARE CHUNKING (preserves title + section heading)")
    print("-" * 70)
    for i, c in enumerate(structured[:3], start=1):
        print(f"\nChunk {i} ({len(c.split())} words):")
        print(c[:200], "...")

    print("\n" + "=" * 70)
    print("Key takeaway: Fixed chunking cuts mid-thought. Recursive respects")
    print("paragraphs/sentences, and header-aware chunking preserves topic scope.")
    print("=" * 70)


if __name__ == "__main__":
    main()

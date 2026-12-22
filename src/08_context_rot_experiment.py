"""Lesson 08: Context Rot Experiment (Multi-Hop Needle-in-a-Haystack).

Demonstrates Chroma Research's Context Rot finding: as prompt length grows
with realistic coherent filler paragraphs, multi-hop reasoning degrades.

The model must connect TWO separated facts:
  Fact A (25% depth): Dr. Elena Vasquez leads AURORA-7
  Fact B (75% depth): Dr. Vasquez's project launches on March 15, 2024

Usage:
    python src/08_context_rot_experiment.py
    python src/08_context_rot_experiment.py --quick   # Runs Tiny, Medium, Large only
"""

import argparse
from pathlib import Path
import sys
import time

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import chat_completion, get_llm_client_and_model
from src.datasets import (
    CONTEXT_ROT_FACT_A,
    CONTEXT_ROT_FACT_B,
    CONTEXT_ROT_QUESTION,
    FILLER_POOL,
)


def build_multihop_haystack(n_filler: int) -> str:
    """Build a coherent haystack placing Fact A and Fact B far apart."""
    fillers = (FILLER_POOL * ((n_filler // len(FILLER_POOL)) + 1))[:n_filler]
    np.random.seed(42)
    np.random.shuffle(fillers)
    pos_a = max(1, len(fillers) // 4)
    pos_b = (3 * len(fillers)) // 4
    fillers.insert(pos_a, CONTEXT_ROT_FACT_A)
    fillers.insert(pos_b, CONTEXT_ROT_FACT_B)
    return "\n\n".join(fillers)


def test_multihop(client, model: str, context: str, question: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "Answer the question based ONLY on the provided context. Be precise and specific.",
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        },
    ]
    return chat_completion(client, messages, model=model, temperature=0.3, max_tokens=200)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-Hop Context Rot experiment.")
    parser.add_argument("--quick", action="store_true", help="Run 3 scales instead of all 5.")
    args = parser.parse_args()

    client, model = get_llm_client_and_model(prefer_openrouter=True)

    experiments = [
        {"name": "Tiny (2 facts + 5 fillers)", "n_filler": 5},
        {"name": "Small (2 facts + 20 fillers)", "n_filler": 20},
        {"name": "Medium (2 facts + 60 fillers)", "n_filler": 60},
        {"name": "Large (2 facts + 120 fillers)", "n_filler": 120},
        {"name": "XL (2 facts + 200 fillers)", "n_filler": 200},
    ]
    if args.quick:
        experiments = [experiments[0], experiments[2], experiments[3]]

    print("CONTEXT ROT EXPERIMENT (Multi-Hop)")
    print("=" * 70)
    print(f"Model:    {model}")
    print(f"Question: {CONTEXT_ROT_QUESTION}")
    print("Expected: March 15, 2024 (connects Vasquez -> AURORA-7 -> March 15)")

    for exp in experiments:
        ctx = build_multihop_haystack(exp["n_filler"])
        n_words = len(ctx.split())
        approx_tokens = n_words * 4 // 3
        print(f"\n>> {exp['name']} (~{n_words} words, ~{approx_tokens} tokens)")
        answer = test_multihop(client, model, ctx, CONTEXT_ROT_QUESTION)
        correct = "march 15" in answer.lower()
        status = "[PASS]" if correct else "[FAIL]"
        print(f"   {status} Answer: {answer[:250].replace(chr(10), ' ')}")
        time.sleep(1)

    print("\n" + "=" * 70)
    print("As context grows, the finite attention budget stretches across distractors.")
    print("This is Context Rot — and why surgical retrieval matters even with 1M+ windows.")
    print("=" * 70)


if __name__ == "__main__":
    main()

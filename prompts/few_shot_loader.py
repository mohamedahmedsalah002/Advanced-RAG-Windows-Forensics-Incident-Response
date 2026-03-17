"""
Few-shot prompt loader for Advanced RAG.

Loads few_shot_examples.json and builds a formatted few-shot block
that is prepended to the LLM prompt at query time.

Usage:
    from prompts.few_shot_loader import build_few_shot_prompt
    prompt = build_few_shot_prompt(user_question, retrieved_context)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

PROMPTS_DIR = Path(__file__).resolve().parent
FEW_SHOT_FILE = PROMPTS_DIR / "few_shot_examples.json"


def load_examples(path: Path = FEW_SHOT_FILE) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def select_examples(
    examples: list[dict],
    *,
    topic_filter: Optional[str] = None,
    n: int = 3,
    seed: Optional[int] = None,
) -> list[dict]:
    """
    Select n examples.
    - If topic_filter is given (e.g. "Windows Forensics"), prefer matching topic.
    - Falls back to random selection if not enough topic matches.
    """
    if topic_filter:
        matched = [e for e in examples if topic_filter.lower() in e.get("topic", "").lower()]
        unmatched = [e for e in examples if e not in matched]
        pool = matched + unmatched
    else:
        pool = examples

    rng = random.Random(seed)
    return pool[:n] if len(pool) <= n else rng.sample(pool, n)


def format_few_shot_block(examples: list[dict]) -> str:
    lines: list[str] = ["### Examples of expert-level answers:\n"]
    for i, ex in enumerate(examples, start=1):
        lines.append(f"Q{i}: {ex['question']}")
        lines.append(f"A{i}: {ex['answer']}\n")
    return "\n".join(lines)


def build_few_shot_prompt(
    user_question: str,
    retrieved_context: str,
    *,
    n_shots: int = 3,
    topic_filter: Optional[str] = None,
    seed: Optional[int] = 42,
) -> str:
    """
    Build the full LLM prompt with few-shot examples + retrieved context + user question.

    Args:
        user_question:      The end-user's question.
        retrieved_context:  Text blocks retrieved from FAISS + SQLite.
        n_shots:            Number of few-shot examples to include (default 3).
        topic_filter:       Optional topic to prefer when selecting examples.
        seed:               Random seed for reproducible example selection.

    Returns:
        A complete prompt string ready to send to the LLM.
    """
    examples = load_examples()
    selected = select_examples(examples, topic_filter=topic_filter, n=n_shots, seed=seed)
    few_shot_block = format_few_shot_block(selected)

    prompt = f"""\
You are an expert in Windows Forensics and Incident Response.
Answer the user's question using the provided context.
Be precise, structured, and include forensic artifacts, tool names, or registry paths where relevant.
If the context does not contain enough information, say so clearly.

{few_shot_block}
---

### Retrieved context from the books:
{retrieved_context}

---

### User Question:
{user_question}

### Answer:"""
    return prompt


if __name__ == "__main__":
    q = "How do you detect lateral movement in Windows event logs?"
    ctx = "[Placeholder context from retriever]"
    print(build_few_shot_prompt(q, ctx, n_shots=3, topic_filter="Windows Forensics"))

"""Small retrieval benchmark: compare dense and hybrid retrieval configurations.

Usage:
    python eval/evaluate_retrieval.py

Requires GEMINI_API_KEY and the generated FAISS index.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from backend import rag


def evaluate(mode: str, cases: list[dict]) -> dict:
    reciprocal_ranks = []
    recall_hits = 0
    absent_refusals = 0
    retrieval_answers = 0

    for case in cases:
        chunks = rag.retrieve_chunks(case["question"], top_k=4, mode=mode)
        expected = case["expected_source"]
        if expected is None:
            top_score = chunks[0]["score"] if chunks else 0.0
            if top_score < rag.MIN_RELEVANCE:
                absent_refusals += 1
            continue

        ranked = [str(chunk["source"]) for chunk in chunks]
        retrieval_answers += 1
        if expected in ranked:
            recall_hits += 1
            reciprocal_ranks.append(1.0 / (ranked.index(expected) + 1))
        else:
            reciprocal_ranks.append(0.0)

    present_count = retrieval_answers
    return {
        "mode": mode,
        "Recall@4": round(recall_hits / present_count, 3) if present_count else 0.0,
        "MRR@4": round(sum(reciprocal_ranks) / present_count, 3) if present_count else 0.0,
        "absent_questions_refused_by_relevance_guard": (
            f"{absent_refusals}/{sum(case['category'] == 'absent' for case in cases)}"
        ),
    }


if __name__ == "__main__":
    with open(os.path.join(os.path.dirname(__file__), "test_cases.json"), encoding="utf-8") as f:
        test_cases = json.load(f)
    print(json.dumps({
        "dense": evaluate("dense", test_cases),
        "hybrid": evaluate("hybrid", test_cases),
        "threshold": rag.MIN_RELEVANCE,
    }, indent=2))

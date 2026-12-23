
from __future__ import annotations

import os
import re
import json
from pathlib import Path

# Require the actual MiniLM model for this evaluation.
os.environ["SWIGGY_EMBEDDING_BACKEND"] = "minilm"

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.embeddings import Embedder, MODEL_NAME
from src.rag import section_chunks, fixed_chunks, cosine_sim


ROOT = Path(__file__).resolve().parents[1]
POLICY_FILE = ROOT / "data/raw/policies.md"
OUTPUT_FILE = ROOT / "docs/rag_evaluation_results.json"

# Twelve questions based on the actual policy handbook.
QUESTIONS = [
    ("When will I receive compensation for a late delivery?", "P01"),
    ("How long does a UPI refund take after approval?", "P02"),
    ("What should I do if an item is missing from my order?", "P03"),
    ("Can I get a refund for cold or stale food?", "P04"),
    ("My payment was deducted but my order was not confirmed. What happens?", "P05"),
    ("What is the maximum order value for cash on delivery?", "P06"),
    ("Can I cancel an order after the restaurant accepts it?", "P07"),
    ("Can I use two promo codes on one order?", "P08"),
    ("How can I change my registered mobile number?", "P09"),
    ("What should I do if the app keeps crashing?", "P10"),
    ("What benefits do Gold members receive?", "P11"),
    ("When is an unresolved ticket escalated?", "P12"),
]

OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "Can you recommend a laptop for gaming?",
    "How should I invest in mutual funds?",
]


def get_policy_ranges(text):
    """Find the character range belonging to each policy section."""
    matches = list(re.finditer(r"(?m)^## (P\d{2})\s+-", text))
    ranges = []

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        ranges.append((match.group(1), start, end))

    return ranges


def label_fixed_chunks(text, chunks, ranges):
    """Associate fixed chunks with policy sections they overlap."""
    labelled = []

    for i, chunk in enumerate(chunks):
        start = i * 200
        end = min(start + 200, len(text))

        relevant = [
            policy_id
            for policy_id, section_start, section_end in ranges
            if start < section_end and end > section_start
        ]

        labelled.append({
            **chunk,
            "relevant_policies": relevant
        })

    return labelled


def rank_semantic(query, chunks, vectors, encoder):
    query_vector = encoder.encode([query])[0]

    scores = [
        cosine_sim(query_vector, vector)
        for vector in vectors
    ]

    order = np.argsort(scores)[::-1]

    return [
        {
            "id": chunks[i]["id"],
            "score": float(scores[i]),
            "relevant_policies": chunks[i].get(
                "relevant_policies", [chunks[i]["id"]]
            )
        }
        for i in order
    ]


def rank_keyword(query, chunks, matrix, vectorizer):
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, matrix).ravel()
    order = np.argsort(scores)[::-1]

    return [
        {
            "id": chunks[i]["id"],
            "score": float(scores[i]),
            "relevant_policies": chunks[i]["relevant_policies"]
        }
        for i in order
    ]


def calculate_metrics(results):
    hit1 = 0
    hit3 = 0

    for result in results:
        expected = result["expected_policy"]
        rankings = result["rankings"]

        if expected in rankings[0]["relevant_policies"]:
            hit1 += 1

        if any(
            expected in item["relevant_policies"]
            for item in rankings[:3]
        ):
            hit3 += 1

    total = len(results)

    return {
        "hit_at_1": hit1,
        "hit_at_1_percent": round(hit1 / total * 100, 2),
        "hit_at_3": hit3,
        "hit_at_3_percent": round(hit3 / total * 100, 2),
        "total_questions": total
    }


def main():
    text = POLICY_FILE.read_text(encoding="utf-8")

    encoder = Embedder()

    if encoder.backend != "minilm":
        raise RuntimeError(
            "MiniLM is required. Evaluation stopped because hashing is active."
        )

    sections = section_chunks(text)
    fixed = fixed_chunks(text, size=200)
    ranges = get_policy_ranges(text)
    fixed_labelled = label_fixed_chunks(text, fixed, ranges)

    if len(sections) != 12:
        raise ValueError(f"Expected 12 policy sections, found {len(sections)}")

    # Generate embeddings for both chunking approaches.
    section_vectors = encoder.encode([c["text"] for c in sections])
    fixed_vectors = encoder.encode([c["text"] for c in fixed_labelled])

    # Keyword baseline.
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2)
    )

    keyword_matrix = vectorizer.fit_transform(
        [c["text"] for c in fixed_labelled]
    )

    results = []

    for question, expected in QUESTIONS:
        section_rank = rank_semantic(
            question, sections, section_vectors, encoder
        )

        fixed_rank = rank_semantic(
            question, fixed_labelled, fixed_vectors, encoder
        )

        keyword_rank = rank_keyword(
            question, fixed_labelled, keyword_matrix, vectorizer
        )

        results.append({
            "question": question,
            "expected_policy": expected,
            "rankings": {
                "section_semantic": section_rank,
                "fixed_semantic": fixed_rank,
                "keyword": keyword_rank
            }
        })

    # Calculate Hit@1 and Hit@3 independently for each method.
    metrics = {}

    for method in ("section_semantic", "fixed_semantic", "keyword"):
        method_results = [
            {
                "expected_policy": item["expected_policy"],
                "rankings": item["rankings"][method]
            }
            for item in results
        ]

        metrics[method] = calculate_metrics(method_results)

    # Validate our cosine implementation against scikit-learn.
    pairs = []

    for i in range(len(section_vectors)):
        for j in range(i + 1, len(section_vectors)):
            pairs.append((section_vectors[i], section_vectors[j]))

    pairs = pairs[:30]
    differences = []

    for a, b in pairs:
        own_score = cosine_sim(a, b)
        sklearn_score = float(
            cosine_similarity(
                np.asarray(a).reshape(1, -1),
                np.asarray(b).reshape(1, -1)
            )[0, 0]
        )
        differences.append(abs(own_score - sklearn_score))

    max_difference = max(differences)

    if max_difference > 1e-6:
        raise AssertionError(
            f"Cosine validation failed: maximum difference {max_difference}"
        )

    # Check out-of-scope questions using the existing threshold.
    threshold = 0.20
    oos_results = []

    for question in OUT_OF_SCOPE:
        rankings = rank_semantic(
            question, sections, section_vectors, encoder
        )

        top_score = rankings[0]["score"]
        rejected = top_score < threshold

        oos_results.append({
            "question": question,
            "top_policy": rankings[0]["id"],
            "top_score": round(top_score, 6),
            "threshold": threshold,
            "rejected": rejected
        })

    # Check whether any in-scope question falls below the threshold.
    in_scope_scores = []

    for question, expected in QUESTIONS:
        rankings = rank_semantic(
            question, sections, section_vectors, encoder
        )

        in_scope_scores.append({
            "question": question,
            "expected_policy": expected,
            "top_policy": rankings[0]["id"],
            "top_score": round(rankings[0]["score"], 6),
            "false_refusal": rankings[0]["score"] < threshold
        })

    # Save actual results.
    output = {
        "embedding_backend": encoder.backend,
        "embedding_model": MODEL_NAME,
        "embedding_dimensions": 384,
        "section_chunks": len(sections),
        "fixed_chunks": len(fixed_labelled),
        "questions": results,
        "retrieval_metrics": metrics,
        "cosine_validation": {
            "pairs_checked": len(pairs),
            "maximum_absolute_difference": max_difference,
            "tolerance": 1e-6,
            "passed": max_difference <= 1e-6
        },
        "out_of_scope_evaluation": oos_results,
        "in_scope_threshold_evaluation": in_scope_scores
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8"
    )

    print("\n========== PART D RAG EVALUATION ==========")
    print(f"Embedding backend: {encoder.backend}")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Section chunks: {len(sections)}")
    print(f"Fixed chunks: {len(fixed_labelled)}")

    print("\nRetrieval metrics:")
    for method, values in metrics.items():
        print(f"\n{method}")
        print(f"Hit@1: {values['hit_at_1']}/{values['total_questions']} "
              f"({values['hit_at_1_percent']}%)")
        print(f"Hit@3: {values['hit_at_3']}/{values['total_questions']} "
              f"({values['hit_at_3_percent']}%)")

    print("\nCosine similarity validation:")
    print(f"Pairs checked: {len(pairs)}")
    print(f"Maximum difference: {max_difference:.10f}")
    print(f"Passed: {max_difference <= 1e-6}")

    print("\nOut-of-scope questions:")
    for item in oos_results:
        print(
            f"{item['question']} | score={item['top_score']} "
            f"| rejected={item['rejected']}"
        )

    print("\nIn-scope threshold checks:")
    false_refusals = sum(
        item["false_refusal"] for item in in_scope_scores
    )
    print(f"False refusals: {false_refusals}/12")

    print(f"\nDetailed results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

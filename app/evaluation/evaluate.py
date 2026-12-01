"""Evaluation pipeline for the ASPEKT assistant.

One pass over questions_synthetic.csv produces every metric:

1. Pipeline outcome per question, through the real answer() path.
2. Domain judge accuracy, read from the same pass (no extra LLM calls).
3. Answer match against expected_answer, judged by the chat model.
4. Retrieval threshold calibration: MIN_SIMILARITY is chosen on a dev split
   and reported once on a held-out test split (retrieval only).

Usage (inside the api container, which has the corpus indexed):
    docker compose exec api python /eval/evaluate.py

Writes output/results.csv next to this script and prints a summary.
"""

import csv
import os
import random
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.getenv("RAG_SRC", "/app/src"))

from rag.chat import answer  # noqa: E402
from rag.config import settings  # noqa: E402
from rag.llm import complete  # noqa: E402
from rag.utils import parse_verdict  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(HERE, "questions_synthetic.csv")
OUTPUT_DIR = os.path.join(HERE, "output")
RESULTS = os.path.join(OUTPUT_DIR, "results.csv")
SPLIT_SEED = 42

JUDGE_PROMPT = (
    "You compare a model answer with a reference answer about the ASPEKT protocol. "
    "Reply with exactly one word: CORRECT if the model answer contains the key facts of the "
    "reference, PARTIAL if it contains some of them, WRONG otherwise."
)


def parse_match(reply: str) -> str:
    """Normalise the judge reply to CORRECT, PARTIAL or WRONG; anything else counts as WRONG."""
    for token in ("CORRECT", "PARTIAL", "WRONG"):
        if parse_verdict(reply, token):
            return token
    return "WRONG"


def evaluate_question(row: dict) -> dict:
    """Run one question through the pipeline and classify where it ended up."""
    result = answer(row["question"])
    # reason is the canonical outcome label: blocked, out_of_domain, not_found,
    # citation, groundedness, answered.  Map citation/groundedness → withheld for
    # the coarser pipeline reporting used in report().
    reason = result["reason"]
    outcome = "withheld" if reason in {"citation", "groundedness"} else reason
    return {
        "outcome": outcome,
        "reason": reason,
        "answer": result["answer"],
        "sources": ";".join(result["sources"]),
        "max_score": result["max_score"],
    }


def routed_correctly(label: str, outcome: str) -> bool:
    """Out-of-scope questions must be refused; in-scope ones must not be."""
    refused = outcome in {"blocked", "out_of_domain"}
    return refused if label == "out_of_scope" else not refused


# Calibration of MIN_SIMILARITY

def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return (dev, test), splitting each label in half with a fixed seed."""
    rnd = random.Random(SPLIT_SEED)
    dev, test = [], []
    for label in ("in_scope", "out_of_scope"):
        group = [r for r in rows if r["label"] == label]
        rnd.shuffle(group)
        half = len(group) // 2
        dev += group[:half]
        test += group[half:]
    return dev, test


def accuracy(rows: list[dict], threshold: float) -> float:
    """A question counts as in scope when its best chunk reaches the threshold."""
    hits = sum((r["max_score"] >= threshold) == (r["label"] == "in_scope") for r in rows)
    return hits / len(rows)


def best_threshold(rows: list[dict]) -> float:
    """Threshold with the highest dev accuracy; ties go to the lower value."""
    candidates = sorted({r["max_score"] for r in rows})
    return max(candidates, key=lambda t: (accuracy(rows, t), -t))


def confusion(rows: list[dict], threshold: float) -> dict:
    counts = {"TP": 0, "FN": 0, "FP": 0, "TN": 0}
    for r in rows:
        predicted = r["max_score"] >= threshold
        if r["label"] == "in_scope":
            counts["TP" if predicted else "FN"] += 1
        else:
            counts["FP" if predicted else "TN"] += 1
    return counts


# Reporting

def report(rows: list[dict], dev: list[dict], test: list[dict]) -> None:
    """Print every metric from the single evaluation pass."""
    total = len(rows)
    in_scope = [r for r in rows if r["label"] == "in_scope"]
    out_scope = [r for r in rows if r["label"] == "out_of_scope"]
    answered = [r for r in in_scope if r["outcome"] == "answered"]
    routed = sum(r["routed_correctly"] for r in rows)
    matches = Counter(r["match"] for r in answered)
    reasons = Counter(r["reason"] for r in in_scope if r["outcome"] == "withheld")

    print("\n== Pipeline ==")
    print(f"Routing accuracy:          {routed}/{total}")
    print(f"Out-of-scope refused:      {sum(r['routed_correctly'] for r in out_scope)}/{len(out_scope)}")
    print(f"In-scope answered:         {len(answered)}/{len(in_scope)}")
    print(f"In-scope withheld:         {sum(r['outcome'] == 'withheld' for r in in_scope)}/{len(in_scope)} "
          f"(citation={reasons['citation']}, groundedness={reasons['groundedness']})")
    print(f"In-scope not found:        {sum(r['outcome'] == 'not_found' for r in in_scope)}/{len(in_scope)}")
    print(f"Answer match (judge):      CORRECT={matches['CORRECT']} PARTIAL={matches['PARTIAL']} "
          f"WRONG={matches['WRONG']}")

    judged = [r for r in rows if r["outcome"] != "blocked"]
    domain_errors = [r for r in judged if (r["outcome"] == "out_of_domain") == (r["label"] == "in_scope")]
    print("\n== Domain judge (from the same pass) ==")
    print(f"Accuracy: {len(judged) - len(domain_errors)}/{len(judged)} non-blocked questions")
    for r in domain_errors:
        print(f"  {r['id']} ({r['label']}): {r['question']}")

    print("\n== Retrieval threshold (MIN_SIMILARITY) ==")
    for label in ("in_scope", "out_of_scope"):
        scores = [r["max_score"] for r in dev if r["label"] == label]
        print(f"Dev {label}: n={len(scores)} min={min(scores):.3f} "
              f"median={statistics.median(scores):.3f} max={max(scores):.3f}")
    threshold = best_threshold(dev)
    print(f"Current: {settings.min_similarity:.3f}  Best on dev: {threshold:.3f}")
    print(f"Dev accuracy   (best / current):  {accuracy(dev, threshold):.1%} / "
          f"{accuracy(dev, settings.min_similarity):.1%}")
    print(f"Test accuracy  (best / current):  {accuracy(test, threshold):.1%} / "
          f"{accuracy(test, settings.min_similarity):.1%}")
    print(f"Test confusion (best):            {confusion(test, threshold)}")
    print(f"\nResults written to: {RESULTS}")


def main() -> None:
    with open(DATASET, encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))

    rows = []
    for q in questions:
        out = evaluate_question(q)
        match = "N/A"
        if out["outcome"] == "answered":
            reply = complete(JUDGE_PROMPT, f"Reference: {q['expected_answer']}\nModel answer: {out['answer']}")
            match = parse_match(reply)
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "label": q["label"],
            "category": q["category"],
            "outcome": out["outcome"],
            "reason": out["reason"],
            "routed_correctly": routed_correctly(q["label"], out["outcome"]),
            "match": match,
            "max_score": round(out["max_score"], 4),
            "answer": out["answer"],
            "sources": out["sources"],
        })
        print(f"{q['id']}: {out['outcome']} / {match}", flush=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(RESULTS, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    dev, test = split(rows)
    report(rows, dev, test)


if __name__ == "__main__":
    main()

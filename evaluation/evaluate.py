"""Run the test questions through the RAG pipeline and report accuracy.

Usage (from the project root):
    python -m evaluation.evaluate
"""
import json
import statistics
import sys
from pathlib import Path

from config.settings import BASE_DIR

QUESTIONS_PATH = BASE_DIR / "evaluation" / "test_questions.json"
QUESTIONS_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else QUESTIONS_PATH
REPORT_PATH = BASE_DIR / "reports" / ("evaluation_report.json" if len(sys.argv) <= 1 else f"evaluation_report_{QUESTIONS_PATH.stem}.json")


def norm(text):
    """Lowercase and collapse whitespace, so formatting differences do not matter."""
    return " ".join(text.lower().split())


def has_all(text, items):
    """True if every item is in the text. An item may be a list of acceptable alternatives."""
    text = norm(text)
    for item in items:
        options = item if isinstance(item, list) else [item]
        if not any(norm(option) in text for option in options):
            return False
    return True


def load_cases():
    # utf-8-sig also handles files saved with a BOM by Windows PowerShell
    with open(QUESTIONS_PATH, encoding="utf-8-sig") as f:
        cases = json.load(f)
    assert len(cases) >= 10, "The assignment needs at least 10 test questions"
    return cases


def run_case(pipeline, case):
    result = pipeline.ask(case["question"])
    refused = result["refused"]
    problems = []
    retrieval_ok = citation_ok = None

    if case["should_refuse"]:
        passed = refused
        if not refused:
            problems.append("should have been refused but produced an answer")
    else:
        retrieved_text = " ".join(c["text"] for c in result["retrieved"])
        cited_text = " ".join(s["text"] for s in result["sources"])
        retrieval_ok = has_all(retrieved_text, case["evidence"])
        citation_ok = (not refused) and has_all(cited_text, case["evidence"])
        passed = (not refused) and has_all(result["answer"], case["must_contain"])

        if refused:
            problems.append(f"wrongly refused ({result['reason']})")
        elif not passed:
            problems.append("answer is missing an expected fact")
        if not retrieval_ok:
            problems.append("the needed passage was not retrieved")
        if not refused and not citation_ok:
            problems.append("cited sources do not contain the supporting text")

    return {
        "id": case["id"],
        "type": case["type"],
        "question": case["question"],
        "expected_answer": case["expected_answer"],
        "answer": result["answer"],
        "refused": refused,
        "refusal_reason": result["reason"],
        "passed": passed,
        "retrieval_ok": retrieval_ok,
        "citation_ok": citation_ok,
        "latency_seconds": round(result["latency"], 2),
        "sources": [
            {"file": s["source"], "page": s["page"], "chunk": s["chunk_number"], "score": round(s["score"], 3)}
            for s in result["sources"]
        ],
        "problems": problems,
    }


def pct(part, total):
    return round(100 * part / total, 1) if total else None


def main():
    from src.llm import generate
    from src.rag_pipeline import RAGPipeline

    cases = load_cases()
    pipeline = RAGPipeline()
    print("Warming up the LLM (so model loading time is not counted)...")
    generate("Reply with the single word OK.")

    results = []
    for case in cases:
        r = run_case(pipeline, case)
        results.append(r)
        print(f"\n{'PASS' if r['passed'] else 'FAIL'} #{r['id']:<2} [{r['type']}] {r['question']}")
        print(f"      expected: {r['expected_answer']}")
        shown = f"(refused: {r['refusal_reason']})" if r["refused"] else r["answer"].replace("\n", " ")
        print(f"      got:      {shown[:220]}")
        for p in r["problems"]:
            print(f"      !! {p}")

    answerable = [r for r in results if r["retrieval_ok"] is not None]
    refusals = [r for r in results if r["retrieval_ok"] is None]
    passed = sum(r["passed"] for r in results)
    retrieval_hits = sum(r["retrieval_ok"] for r in answerable)
    citation_hits = sum(r["citation_ok"] for r in answerable)
    refusal_hits = sum(r["passed"] for r in refusals)
    answered_latencies = [r["latency_seconds"] for r in results if not r["refused"]]
    all_latencies = [r["latency_seconds"] for r in results]

    summary = {
        "total_questions": len(results),
        "passed": passed,
        "pass_rate_percent": pct(passed, len(results)),
        "answer_accuracy": f"{sum(r['passed'] for r in answerable)}/{len(answerable)}",
        "retrieval_accuracy": f"{retrieval_hits}/{len(answerable)}",
        "citation_accuracy": f"{citation_hits}/{len(answerable)}",
        "refusal_accuracy": f"{refusal_hits}/{len(refusals)}",
        "avg_latency_all_seconds": round(statistics.mean(all_latencies), 2),
        "avg_latency_answered_seconds": round(statistics.mean(answered_latencies), 2) if answered_latencies else None,
        "max_latency_seconds": max(all_latencies),
    }

    print("\n" + "=" * 60)
    print(f"RESULT: {passed}/{len(results)} test cases correct ({summary['pass_rate_percent']}%)")
    print("=" * 60)
    print(f"Answer accuracy (answerable questions): {summary['answer_accuracy']}")
    print(f"Retrieval accuracy (needed passage retrieved): {summary['retrieval_accuracy']}")
    print(f"Citation accuracy (cited sources support the answer): {summary['citation_accuracy']}")
    print(f"Refusal accuracy (unsupported questions refused): {summary['refusal_accuracy']}")
    print(f"Latency: avg {summary['avg_latency_all_seconds']}s overall, "
          f"{summary['avg_latency_answered_seconds']}s for answered questions, "
          f"max {summary['max_latency_seconds']}s")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print(f"\nFull report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()

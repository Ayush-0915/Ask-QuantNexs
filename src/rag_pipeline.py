import re
import time

from config.settings import VERIFY_ANSWERS
from src.llm import generate
from src.prompt_templates import REFUSAL_MESSAGE, build_prompt, clean_answer, is_refusal
from src.retriever import Retriever
from src.verifier import is_responsive


def cited_numbers(text):
    """Chunk numbers cited in the answer, e.g. '[1]', '[2, 3]' -> [1, 2, 3]."""
    numbers = set()
    for group in re.findall(r"\[([\d,\s]+)\]", text):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(numbers)


class RAGPipeline:
    def __init__(self):
        self.retriever = Retriever()

    def ask(self, question):
        """Answer a question. Returns a dict with the answer, sources and refusal info.

        'reason' is None for an answer, otherwise one of:
          low_similarity      - nothing in the documents is similar enough to the question
          llm_not_found       - the LLM said the retrieved text does not contain the answer
          failed_verification - the LLM's answer did not actually respond to the question
        """
        start = time.perf_counter()
        question = question.strip()

        retrieved = self.retriever.retrieve(question) if question else []
        evidence = self.retriever.select_evidence(retrieved)

        result = {
            "question": question,
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "reason": "low_similarity",
            "sources": [],
            "evidence": evidence,
            "retrieved": retrieved,
        }

        if evidence:
            raw = clean_answer(generate(build_prompt(question, evidence)))

            if is_refusal(raw):
                result["reason"] = "llm_not_found"
            elif VERIFY_ANSWERS and not is_responsive(question, raw):
                result["reason"] = "failed_verification"
            else:
                cited = [n for n in cited_numbers(raw) if 1 <= n <= len(evidence)]
                cited = cited or list(range(1, len(evidence) + 1))
                result.update({
                    "answer": raw,
                    "refused": False,
                    "reason": None,
                    "sources": [{"ref": n, **evidence[n - 1]} for n in cited],
                })

        result["latency"] = time.perf_counter() - start
        return result


if __name__ == "__main__":
    pipeline = RAGPipeline()
    for q in [
        "What is the office phone number of QuantNexs?",
        "What is artificial intelligence?",
        "Who is the CEO of QuantNexs?",
        "What is the capital of France?",
    ]:
        r = pipeline.ask(q)
        print(f"Q: {q}")
        print(f"A: {r['answer']}")
        print(f"   refused={r['refused']} reason={r['reason']} latency={r['latency']:.1f}s")
        for s in r["sources"]:
            print(f"   source [{s['ref']}] {s['source']} p{s['page']} c{s['chunk_number']}")
        print()

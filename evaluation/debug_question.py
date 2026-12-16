import sys

from config.settings import SIMILARITY_THRESHOLD, TOP_K
from src.retriever import Retriever

if __name__ == "__main__":
    question = " ".join(sys.argv[1:])
    results = Retriever().retrieve(question, k=10)
    best = results[0]["gate_score"]
    verdict = "passes" if best >= SIMILARITY_THRESHOLD else "REFUSED by threshold"
    print(f"Q: {question}")
    print(f"best score {best:.3f}, threshold {SIMILARITY_THRESHOLD}: {verdict}; * = in the top {TOP_K} sent to the LLM\n")
    for rank, c in enumerate(results, start=1):
        sent = "*" if rank <= TOP_K else " "
        print(f"{sent} #{rank:<2} {c['score']:.3f}  {c['source']} p{c['page']} c{c['chunk_number']}")
        print("        " + c["text"].replace("\n", " ")[:140])


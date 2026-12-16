import re

from config.settings import SIMILARITY_THRESHOLD, TOP_K
from src.embeddings import embed_query
from src.vector_store import load_store, search

# Every chunk in this knowledge base is about the company, so its name carries no
# signal for search and only pulls generic chunks to the top. It is removed from the
# text that is embedded for ranking (the LLM still receives the full original question).
BRAND_RE = re.compile(r"\bquantnex(?:s|us)?(?:'s)?\b", re.IGNORECASE)
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "what", "which", "who", "whom", "whose",
    "where", "when", "why", "how", "does", "do", "did", "can", "could", "i", "you", "we", "it",
    "its", "of", "to", "in", "on", "at", "for", "and", "or", "by", "with", "from", "about",
    "has", "have", "had", "there", "this", "that", "me", "my", "your", "our",
}


def search_query(question):
    """Question text used for ranking, with the company name removed.
    Falls back to the original question if fewer than two meaningful words would remain."""
    stripped = " ".join(BRAND_RE.sub(" ", question).split())
    content = [w for w in re.findall(r"[a-z0-9]+", stripped.lower()) if w not in STOPWORDS]
    return stripped if len(content) >= 2 else question


class Retriever:
    def __init__(self):
        self.index, self.chunks = load_store()

    def retrieve(self, question, k=TOP_K):
        """Top-k chunks ranked with the company name removed from the question.

        Each result has 'score' (similarity of that chunk to the cleaned question) and
        'gate_score': the best similarity found for either the cleaned or the original
        question. Only gate_score decides whether to refuse, so cleaning the question
        can never make the refusal check stricter than it was before."""
        cleaned = search_query(question)
        results = search(self.index, self.chunks, embed_query(cleaned), k)
        gate = results[0]["score"] if results else 0.0
        if cleaned != question:
            original = search(self.index, self.chunks, embed_query(question), 1)
            if original:
                gate = max(gate, original[0]["score"])
        for r in results:
            r["gate_score"] = gate
        return results

    @staticmethod
    def select_evidence(results, threshold=SIMILARITY_THRESHOLD):
        """Refuse (return []) if the question is not similar enough to anything in the documents.
        Otherwise return ALL retrieved chunks and let the LLM judge relevance."""
        if not results:
            return []
        if results[0].get("gate_score", results[0]["score"]) < threshold:
            return []
        return results

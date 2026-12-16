import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import EMBEDDING_DIM, EMBEDDING_MODEL

_model = None


def get_model():
    """Load the embedding model once and reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    return _model


def embed_texts(texts, batch_size=32):
    """Embed a list of strings -> float32 array of shape (n, 384).

    Vectors are normalized to length 1, so the inner product of two vectors
    equals their cosine similarity. FAISS will use this in Phase 5.
    """
    vectors = get_model().encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.astype("float32")


def embed_query(question):
    """Embed one question -> array of shape (1, 384)."""
    return embed_texts([question])


def validate_embeddings(vectors, expected_count=None):
    """Raises AssertionError if the vectors are malformed."""
    assert vectors.ndim == 2, "Embeddings must be a 2-D array"
    assert vectors.shape[1] == EMBEDDING_DIM, f"Expected {EMBEDDING_DIM} dimensions, got {vectors.shape[1]}"
    if expected_count is not None:
        assert vectors.shape[0] == expected_count, "Vector count does not match chunk count"
    assert not np.isnan(vectors).any(), "Embeddings contain NaN values"
    norms = np.linalg.norm(vectors, axis=1)
    assert (norms > 0).all(), "Found an all-zero vector"
    assert np.allclose(norms, 1.0, atol=1e-3), "Vectors are not normalized"


if __name__ == "__main__":
    from src.document_loader import load_all_documents
    from src.text_splitter import split_documents

    chunks = split_documents(load_all_documents())
    vectors = embed_texts([c["text"] for c in chunks])
    validate_embeddings(vectors, expected_count=len(chunks))
    print(f"Embedded {len(chunks)} chunks -> array of shape {vectors.shape}, dtype {vectors.dtype}\n")

    # Quick sanity check: which chunk is closest to each question?
    questions = [
        "Who founded Lumora Systems?",
        "How much does the discovery workshop cost?",
        "What is the capital of Japan?",
        "What is the best pizza topping?",
    ]
    for q in questions:
        scores = vectors @ embed_query(q)[0]
        best = int(scores.argmax())
        c = chunks[best]
        preview = c["text"].replace("\n", " ")[:70]
        print(f"Q: {q}")
        print(f"   best score {scores[best]:.3f} -> {c['source']} p{c['page']} chunk {c['chunk_number']}: {preview}...\n")

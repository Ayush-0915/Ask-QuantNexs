import pickle

import faiss

from config.settings import (
    EMBEDDING_DIM,
    INDEX_PATH,
    METADATA_PATH,
    TOP_K,
    VECTORSTORE_DIR,
)


def build_index(vectors):
    """Create a FAISS index. Inner product on normalized vectors = cosine similarity."""
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(vectors)
    return index


def save_store(index, chunks):
    """Save the vectors (index.faiss) and the chunk text/metadata (metadata.pkl)."""
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(chunks, f)


def load_store():
    """Load the saved index and metadata. Row i of the index matches chunks[i]."""
    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Vector store not found. Build it with: python -m src.vector_store")
    index = faiss.read_index(str(INDEX_PATH))
    with open(METADATA_PATH, "rb") as f:
        chunks = pickle.load(f)
    assert index.ntotal == len(chunks), "Index and metadata are out of sync"
    return index, chunks


def search(index, chunks, query_vector, k=TOP_K):
    """Return the top-k chunks (best first), each with a 'score' field."""
    k = min(k, index.ntotal)
    scores, ids = index.search(query_vector, k)
    results = []
    for score, i in zip(scores[0], ids[0]):
        if i == -1:
            continue
        results.append({**chunks[i], "score": float(score)})
    return results


def build_and_save():
    """Run the whole indexing pipeline and save the result."""
    from src.document_loader import load_all_documents
    from src.embeddings import embed_texts, validate_embeddings
    from src.text_splitter import split_documents, validate_chunks

    chunks = split_documents(load_all_documents())
    validate_chunks(chunks)
    vectors = embed_texts([c["text"] for c in chunks])
    validate_embeddings(vectors, expected_count=len(chunks))

    index = build_index(vectors)
    save_store(index, chunks)
    return index, chunks



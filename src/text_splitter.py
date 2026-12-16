from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import CHUNK_OVERLAP, CHUNK_SIZE


def split_documents(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split page dicts into chunk dicts, keeping source and page metadata.

    chunk_id is a global counter (0, 1, 2, ...) that will match each chunk's
    position in the FAISS index. chunk_number counts chunks within a page and
    is used for citations such as "services.pdf - Page 1 - Chunk 02".
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page in pages:
        pieces = splitter.split_text(page["text"])
        for number, piece in enumerate(pieces, start=1):
            chunks.append({
                "chunk_id": len(chunks),
                "text": piece,
                "source": page["source"],
                "page": page["page"],
                "chunk_number": number,
            })
    return chunks


def validate_chunks(chunks):
    """Basic sanity checks. Raises AssertionError if something is wrong."""
    assert chunks, "No chunks were created"
    ids = [c["chunk_id"] for c in chunks]
    assert ids == list(range(len(chunks))), "chunk_ids are not sequential"
    for c in chunks:
        assert c["text"].strip(), f"Empty chunk: {c['chunk_id']}"
        assert c["source"] and c["page"] >= 1, f"Missing metadata: {c['chunk_id']}"


if __name__ == "__main__":
    from collections import Counter

    from src.document_loader import load_all_documents

    pages = load_all_documents()
    chunks = split_documents(pages)
    validate_chunks(chunks)

    lengths = [len(c["text"]) for c in chunks]
    print(f"{len(pages)} pages -> {len(chunks)} chunks")
    print(f"Chunk length: min {min(lengths)}, avg {sum(lengths) // len(lengths)}, max {max(lengths)}\n")

    for name, count in Counter(c["source"] for c in chunks).items():
        print(f"  {name}: {count} chunks")

    print("\n--- First 3 chunks ---")
    for c in chunks[:3]:
        print(f"\n[id {c['chunk_id']}] {c['source']} | page {c['page']} | chunk {c['chunk_number']} | {len(c['text'])} chars")
        print(c["text"])

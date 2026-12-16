import re
from collections import Counter
from math import ceil
from pathlib import Path

from pypdf import PdfReader

from config.settings import DOCUMENTS_DIR


def _normalize(line):
    """Lowercase and replace digits, so 'Page 1' and 'Page 2' count as the same line."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_lines(pages_text):
    """Find short lines (headers/footers) that repeat on most pages of one document."""
    n = len(pages_text)
    if n < 2:
        return set()

    counts = Counter()
    for text in pages_text:
        keys = {
            _normalize(line)
            for line in text.splitlines()
            if line.strip() and len(line.strip()) < 100
        }
        counts.update(keys)

    min_pages = max(2, ceil(0.6 * n))
    return {key for key, count in counts.items() if count >= min_pages}


def _merge_wrapped_lines(text):
    """Join lines that were wrapped mid-sentence by the PDF layout."""
    merged = []
    for line in text.split("\n"):
        prev = merged[-1] if merged else ""
        if prev and line and len(prev) >= 70 and prev[-1] not in ".!?:":
            merged[-1] = prev + " " + line
        else:
            merged.append(line)
    return "\n".join(merged)


def clean_text(text, repeated=frozenset()):
    """Remove repeated headers/footers, extra whitespace and control characters."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = text.replace("\u00a0", " ")

    lines = []
    for line in text.splitlines():
        if _normalize(line) in repeated:
            continue
        lines.append(re.sub(r"[ \t]+", " ", line).strip())

    text = _merge_wrapped_lines("\n".join(lines))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(file_path):
    """Return one dict per page: {"text", "source", "page"}."""
    file_path = Path(file_path)
    reader = PdfReader(str(file_path))

    raw_pages = [(page.extract_text() or "") for page in reader.pages]
    repeated = find_repeated_lines(raw_pages)

    documents = []
    for page_number, raw in enumerate(raw_pages, start=1):
        cleaned = clean_text(raw, repeated)
        if not cleaned:
            print(f"Warning: no text found on {file_path.name}, page {page_number}")
            continue
        documents.append({
            "text": cleaned,
            "source": file_path.name,
            "page": page_number,
        })
    return documents


def load_all_documents(folder=DOCUMENTS_DIR):
    """Load every PDF in the folder."""
    folder = Path(folder)
    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {folder}")

    all_pages = []
    for pdf in pdf_files:
        all_pages.extend(load_pdf(pdf))
    return all_pages


if __name__ == "__main__":
    pages = load_all_documents()

    per_file = Counter(p["source"] for p in pages)
    print(f"Loaded {len(pages)} pages from {len(per_file)} files\n")
    for name, count in per_file.items():
        chars = sum(len(p["text"]) for p in pages if p["source"] == name)
        print(f"  {name}: {count} pages, {chars} characters")

    print("\n--- Sample: first page of first file ---")
    print(pages[0]["text"])

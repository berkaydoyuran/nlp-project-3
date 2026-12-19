"""Prepare the complete article body and a shorter live-test input."""
import re
import pandas as pd
from tokenizers import Tokenizer

from model_config import (
    BASE_DIR, RAW_DIR, PROCESSED_DIR, NUM_CTX, MAIN_SIZES, PRELIMINARY_SIZES
)

TOKENIZER = Tokenizer.from_file(str(BASE_DIR / "data/tokenizer/tokenizer.json"))


def count_tokens(text):
    return len(TOKENIZER.encode(text, add_special_tokens=False).ids)


def load_data():
    document = (RAW_DIR / "document.txt").read_text(encoding="utf-8").strip()
    reference = (RAW_DIR / "reference.txt").read_text(encoding="utf-8").strip()
    if not document or not reference or reference in document:
        raise ValueError("Check the document and the separate reference.")
    return document, reference


def get_introduction(document):
    start = document.index("\n\n2 Multi-Document Question Answering")
    return document[:start]


def split_document(document, chunk_size):
    """Pack paragraphs in order. Keep headings with the next paragraph."""
    units = []
    heading = ""
    for paragraph in document.split("\n\n"):
        if re.match(r"^\d+(?:\.\d+)? [A-Z]", paragraph):
            heading += paragraph + "\n\n"
            continue
        units.append(heading + paragraph)
        heading = ""

    if heading:
        raise ValueError("Section without text.")

    chunks = []
    current = ""
    for unit in units:
        if count_tokens(unit) > chunk_size:
            raise ValueError("Paragraph exceeds the limit. Increase chunk_size.")
        candidate = current + "\n\n" + unit if current else unit
        if count_tokens(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            current = unit

    if current:
        chunks.append(current)
    return chunks


def prepare(document, sizes, filename):
    """Save one row per chunk, in reading order, for each size."""
    rows = []
    for size in sizes:
        chunks = split_document(document, size)
        if len(chunks) < 3 or "\n\n".join(chunks) != document:
            raise ValueError("Check the chunk count and document coverage.")

        print(filename, size, "tokens per chunk:", [count_tokens(c) for c in chunks])
        for index, chunk in enumerate(chunks, start=1):
            rows.append({"chunk_size": size, "chunk_id": index, "text": chunk})

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PROCESSED_DIR / filename, index=False)


def load_chunks(filename, document, sizes):
    """Check that the prepared CSV still matches the current experiment."""
    path = PROCESSED_DIR / filename
    if not path.exists():
        raise FileNotFoundError("Run python src/data_preparation.py first.")
    data = pd.read_csv(path, keep_default_na=False)
    if data.chunk_size.unique().tolist() != sizes:
        raise ValueError("Settings changed. Rerun data_preparation.py.")

    groups = {}
    for size in sizes:
        rows = data[data.chunk_size == size]
        chunks = rows.text.tolist()
        if rows.chunk_id.tolist() != list(range(1, len(chunks) + 1)):
            raise ValueError("Check chunk order in " + filename)
        if len(chunks) < 3 or "\n\n".join(chunks) != document:
            raise ValueError("Missing or changed text. Rerun data_preparation.py.")
        if any(not chunk.strip() or count_tokens(chunk) > size for chunk in chunks):
            raise ValueError("Empty or oversized chunk in " + filename)
        groups[size] = chunks
    return groups


if __name__ == "__main__":
    document, reference = load_data()
    if count_tokens(document) <= NUM_CTX:
        raise ValueError("This document fits in the selected context window.")
    print("Full document:", count_tokens(document), "| num_ctx:", NUM_CTX)
    print("Reference:", count_tokens(reference), "tokens")
    prepare(get_introduction(document), PRELIMINARY_SIZES, "preliminary.csv")
    prepare(document, MAIN_SIZES, "main.csv")

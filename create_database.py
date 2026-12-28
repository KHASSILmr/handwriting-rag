"""Embed the extracted text (output/text/*.txt) and store it in a Chroma vector database.

Each .txt file holds one document, with a "=== Page N ===" line before each page.
Every chunk keeps its source document and page number in its metadata, so the
chatbot can show where an answer comes from.

Usage:
  python extract.py           # first, to create output/text
  python create_database.py   # rebuilds the database from scratch
"""

import re
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_PATH = Path("output/text")
CHROMA_PATH = "chroma"
COLLECTION_NAME = "garden_documents"
EMBEDDING_MODEL = "qwen3-embedding:4b"  # must also be used by the query script

CHUNK_SIZE = 500     # a page is ~400-600 characters, so a table usually stays in one chunk
CHUNK_OVERLAP = 100
BATCH_SIZE = 8

PAGE_MARKER = re.compile(r"^=== Page (\d+) ===$", re.MULTILINE)


def main():
    documents = load_documents()
    chunks = split_text(documents)
    save_to_chroma(chunks)
    check_search()


def load_documents() -> list[Document]:
    """One Document per page, with the source file name and page number as metadata."""
    files = sorted(DATA_PATH.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files in {DATA_PATH.resolve()}. Run `python extract.py` first.")

    documents = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        # re.split with a capture group gives: [before, page_no, page_text, page_no, page_text, ...]
        parts = PAGE_MARKER.split(text)
        for page_no, page_text in zip(parts[1::2], parts[2::2]):
            page_text = page_text.strip()
            if not page_text:
                continue
            documents.append(Document(
                page_content=page_text,
                metadata={"source": f"{path.stem}.pdf", "page": int(page_no)},
            ))
    print(f"Loaded {len(documents)} pages from {len(files)} documents.")
    return documents


def split_text(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],  # split on paragraphs first, then lines
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    # Put the document name in front of each chunk: a chunk like "A 6.5 31% good"
    # means nothing alone, but "soil lab notes" helps the search find it.
    for i, chunk in enumerate(chunks):
        title = re.sub(r"^\d+_", "", Path(chunk.metadata["source"]).stem).replace("_", " ")
        chunk.page_content = f"[{title}, page {chunk.metadata['page']}]\n{chunk.page_content}"
        chunk.metadata["chunk_id"] = i

    print(f"Split {len(documents)} pages into {len(chunks)} chunks.")
    if chunks:
        print("\nExample chunk:\n" + chunks[0].page_content + f"\n{chunks[0].metadata}\n")
    return chunks


def save_to_chroma(chunks: list[Document]) -> None:
    # Start from an empty database, otherwise every run adds the same chunks again.
    if Path(CHROMA_PATH).exists():
        shutil.rmtree(CHROMA_PATH)

    db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=CHROMA_PATH,
    )
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        db.add_documents(batch, ids=[f"chunk-{c.metadata['chunk_id']}" for c in batch])
        print(f"Saved {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks")
    print(f"Database saved to {CHROMA_PATH}/")


def check_search(query: str = "What is the pH of bed B?") -> None:
    """Reopen the database from disk and run one search, to prove it works."""
    db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=CHROMA_PATH,
    )
    print(f"\nTest search: {query!r}")
    for doc, score in db.similarity_search_with_score(query, k=3):
        print(f"  {score:.3f}  {doc.metadata['source']} p.{doc.metadata['page']}: "
              f"{doc.page_content.splitlines()[1][:60]}")


if __name__ == "__main__":
    main()

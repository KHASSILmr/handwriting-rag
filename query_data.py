from __future__ import annotations

import argparse
import re
from functools import cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

# Same settings as the script that built the database, so the two always match.
from create_database import CHROMA_PATH, COLLECTION_NAME, EMBEDDING_MODEL

DEFAULT_MODEL = "mistral:7b"
DEFAULT_K = 3

# One fixed sentence for "not in the documents", so the interface (and the evaluation)
# can recognise a refusal reliably instead of guessing from free text.
REFUSAL = "I don't know: the documents do not say."

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about the handwritten records of a community garden. "
            "Use only the provided context. Cite every fact you use as [Source N]. "
            "If the context does not contain the answer, reply exactly: "
            f'"{REFUSAL}" and nothing else. Never guess.',
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}",
        ),
    ]
)

CITATION = re.compile(r"Source\s+(\d+)", re.IGNORECASE)
REFUSAL_HINTS = ("don't know", "do not know", "documents do not say")


@cache
def load_vector_store() -> Chroma:
    """Open the database once and reuse it (the web app calls this on every question)."""
    if not Path(CHROMA_PATH).exists():
        raise FileNotFoundError(
            f"Vector database not found at {CHROMA_PATH}. Run create_database.py first."
        )

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings,
    )


def search(query: str, k: int = DEFAULT_K, source: str | None = None):
    """Return the k closest chunks as (document, distance) pairs.

    `source` limits the search to one document, e.g. "02_soil_lab_notes" or "02_soil_lab_notes.pdf".
    """
    db = load_vector_store()
    where = None
    if source:
        where = {"source": source if source.endswith(".pdf") else f"{source}.pdf"}
    return db.similarity_search_with_score(query, k=k, filter=where)


def format_context(results) -> str:
    blocks = []
    for index, (document, _score) in enumerate(results, start=1):
        metadata = document.metadata
        blocks.append(
            f"[Source {index}] {metadata.get('source', 'unknown')}, page {metadata.get('page', '?')}\n"
            f"{document.page_content}"
        )
    return "\n\n".join(blocks)


@cache
def build_chain(model: str):
    llm = ChatOllama(
        model=model,
    )
    return PROMPT | llm | StrOutputParser()


def is_refusal(answer: str) -> bool:
    text = answer.lower().replace("’", "'")
    return any(hint in text for hint in REFUSAL_HINTS)


def cited_numbers(answer: str) -> set[int]:
    """Source numbers the answer refers to, e.g. "[Source 2]" or "[Source 1, Source 3]"."""
    return {int(n) for n in CITATION.findall(answer)}


def passage_text(document: Document) -> str:
    """Chunk text without the "[title, page N]" line that create_database.py adds."""
    lines = document.page_content.splitlines()
    if lines and lines[0].startswith("[") and lines[0].endswith("]"):
        lines = lines[1:]
    return "\n".join(lines).strip()


def select_sources(answer: str, results) -> list[dict]:
    """The passages to show under an answer.

    - A refusal shows no sources: nothing in the documents supports it.
    - Otherwise show the passages the answer cites. If it cites none (the model
      forgot), show every retrieved passage rather than hide where it came from.
    Each source keeps its original number, so [Source 3] in the answer matches "Source 3".
    """
    if is_refusal(answer):
        return []
    cited = cited_numbers(answer)
    sources = []
    for number, (document, score) in enumerate(results, start=1):
        if cited and number not in cited:
            continue
        sources.append(
            {
                "number": number,
                "document": document.metadata.get("source", "unknown"),
                "page": document.metadata.get("page"),
                "distance": round(float(score), 4),
                "text": passage_text(document),
            }
        )
    return sources


def answer_question(
    question: str,
    k: int = DEFAULT_K,
    model: str = DEFAULT_MODEL,
    source: str | None = None,
) -> dict:
    """Retrieve, generate, and return {"answer": str, "sources": [...]}."""
    results = search(question, k=k, source=source)
    if not results:
        return {"answer": REFUSAL, "sources": []}

    answer = build_chain(model).invoke(
        {
            "context": format_context(results),
            "question": question,
        }
    ).strip()
    return {"answer": answer, "sources": select_sources(answer, results)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search and answer generation.")
    parser.add_argument("query", nargs="?", help="Question to ask")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Number of chunks to retrieve")
    parser.add_argument("--source", default=None, help="Filter by source file")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama chat model")
    args = parser.parse_args()

    query = args.query or input("Query: ").strip()
    if not query:
        raise SystemExit("Query cannot be empty.")

    result = answer_question(query, k=args.k, model=args.model, source=args.source)

    print(f"\nQuery: {query}")
    print("Answer:\n")
    print(result["answer"])
    print("\nSources:\n")
    if not result["sources"]:
        print("(none)")
    for src in result["sources"]:
        print(
            f"[Source {src['number']}] {src['document']}, page {src['page']} "
            f"(distance={src['distance']:.4f})"
        )


if __name__ == "__main__":
    main()

"""Evaluate the RAG pipeline on data/questions.json: retrieval, then generation.

1. Retrieval (LlamaIndex metrics). For each answerable question, the chunk IDs returned by
query_data.search() are compared with the expected chunk IDs ("sources" in questions.json).

- MRR: 1 / rank of the first correct chunk, averaged over the questions.
- MAP: average precision, which rewards finding *all* the correct chunks early, averaged
  over the questions.

Unanswerable questions have no correct chunk, so neither metric is defined for them: they
are skipped here and must be checked on the generated answers instead.

2. Generation (Ragas metrics, skipped with --retrieval-only). The chatbot answers every question and a
local LLM judges the answers. Neither metric looks at the expected answer.

- Faithfulness: share of the statements in the answer that the retrieved chunks support.
- Response relevancy: the judge writes questions that the answer would fit; the score is
  their similarity to the real question. An answer judged evasive ("I don't know") gets 0.

Usage (Ollama must be running):
  python evaluate_retrieval.py                              # both, same k as the chatbot (a few minutes)
  python evaluate_retrieval.py --retrieval-only             # MRR and MAP only (seconds)
  python evaluate_retrieval.py --retrieval-only --k 2 3 5   # compare several values of k
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import warnings
from pathlib import Path

from langchain_core.exceptions import OutputParserException
from llama_index.core.evaluation.retrieval.metrics import MRR, AveragePrecision
from ollama import ResponseError

import query_data

QUESTIONS_PATH = Path("data/questions.json")
JUDGE_MODEL = "mistral:7b"
CITATION_TAG = re.compile(r"\s*\[[^\]]*Source\s+\d+[^\]]*\]", re.IGNORECASE)

# Ragas sends usage statistics to its authors unless told otherwise. Keep everything local.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")


# ---------------------------------------------------------------------------
# Retrieval: MRR and MAP
# ---------------------------------------------------------------------------


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    """The questions that have at least one expected chunk."""
    questions = json.loads(path.read_text(encoding="utf-8"))
    return [q for q in questions if q["answerable"]]


def check_expected_ids(questions: list[dict], known_ids: set[str]) -> None:
    """Stop if questions.json names a chunk that is not in the database."""
    missing = {source for q in questions for source in q["sources"]} - known_ids
    if missing:
        raise SystemExit(
            f"Chunks not in the database: {sorted(missing)}. "
            f"Was it rebuilt? Update the sources in {QUESTIONS_PATH}."
        )


def score(expected: list[str], retrieved: list[str]) -> dict[str, float]:
    """Reciprocal rank and average precision of one question."""
    ids = {"expected_ids": expected, "retrieved_ids": retrieved}
    return {
        "rr": MRR().compute(**ids).score,
        "ap": AveragePrecision().compute(**ids).score,
    }


def evaluate(questions: list[dict], retrieved: dict[int, list[str]], k: int) -> dict:
    """Score every question on its first k chunks and average the results."""
    rows = []
    for q in questions:
        top = retrieved[q["id"]][:k]
        rows.append({"id": q["id"], "expected": q["sources"], "retrieved": top,
                     **score(q["sources"], top)})
    return {
        "k": k,
        "mrr": sum(r["rr"] for r in rows) / len(rows),
        "map": sum(r["ap"] for r in rows) / len(rows),
        "rows": rows,
    }


def print_report(report: dict) -> None:
    print(f"\nk = {report['k']}")
    print(f"{'Q':>3}  {'RR':>5}  {'AP':>5}  {'expected':<18}  retrieved")
    for r in report["rows"]:
        print(f"{r['id']:>3}  {r['rr']:>5.2f}  {r['ap']:>5.2f}  "
              f"{', '.join(r['expected']):<18}  {', '.join(r['retrieved'])}")
    print(f"MRR@{report['k']} = {report['mrr']:.3f}   MAP@{report['k']} = {report['map']:.3f}   "
          f"({len(report['rows'])} questions)")


# ---------------------------------------------------------------------------
# Generation: faithfulness and response relevancy
# ---------------------------------------------------------------------------

def generate_answers(questions: list[dict], results: dict[int, list], k: int) -> list[dict]:
    """Answer every question with the chatbot's own prompt and model, on its first k chunks."""
    chain = query_data.build_chain(query_data.DEFAULT_MODEL)
    rows = []
    for q in questions:
        context = query_data.format_context(results[q["id"]][:k])
        answer = chain.invoke({"context": context, "question": q["question"]}).strip()
        rows.append({"id": q["id"], "question": q["question"], "context": context, "answer": answer})
    return rows


def strip_citations(answer: str) -> str:
    """Remove tags like "[Source 1, page 2]": the judge would score them as if they were facts."""
    return CITATION_TAG.sub("", answer).strip()


async def score_or_none(judgement):
    """Result of one judgement, or None if the judge's output is unusable.

    A small judge can write broken JSON, or repeat one token until Ollama stops it. That loses
    one score, not the whole run. Any other Ollama error (server, missing model) is raised.
    """
    from ragas.exceptions import RagasOutputParserException  # slow to load, see judge_answers

    try:
        return await judgement
    except (OutputParserException, RagasOutputParserException):
        return None
    except ResponseError as error:
        if "repeat limit" not in str(error):
            raise
        return None


async def judge_answers(rows: list[dict], judge_model: str) -> None:
    """Add the two Ragas scores to each row (NaN when the judge's output is unusable).

    The judge LLM and the embedding model may not fit on the GPU together, and swapping them
    takes about 10 seconds. So all the LLM work is done first, then all the embeddings, instead
    of calling ResponseRelevancy question by question. The prompts and formulas are Ragas' own.
    """
    # Imported here because Ragas is slow to load and only this part needs it.
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas import RunConfig, SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy
    from ragas.metrics._answer_relevance import ResponseRelevanceInput

    # Ragas retries 10 times by default, with pauses of up to a minute: too slow for a local model.
    llm = LangchainLLMWrapper(ChatOllama(model=judge_model, format="json"),
                              run_config=RunConfig(max_retries=3, max_wait=2))
    embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=query_data.EMBEDDING_MODEL))
    faithfulness = Faithfulness(llm=llm)
    relevancy = ResponseRelevancy(llm=llm, embeddings=embeddings)

    guesses = []  # for each answer, the questions the judge thinks it replies to
    for row in rows:
        response = strip_citations(row["answer"])
        sample = SingleTurnSample(user_input=row["question"], response=response,
                                  retrieved_contexts=[row["context"]])
        faithful = await score_or_none(faithfulness.single_turn_ascore(sample))
        row["faithfulness"] = math.nan if faithful is None else float(faithful)
        guesses.append(await score_or_none(relevancy.question_generation.generate_multiple(
            llm=llm, data=ResponseRelevanceInput(response=response), n=relevancy.strictness)))

    for row, guess in zip(rows, guesses, strict=True):
        row["relevancy"] = math.nan if guess is None else float(
            relevancy._calculate_score(guess, {"user_input": row["question"]}))


def average(values: list[float]) -> tuple[float, int]:
    """Mean of the valid scores, and how many there are (NaN = the judge failed)."""
    valid = [v for v in values if not math.isnan(v)]
    return (sum(valid) / len(valid) if valid else math.nan), len(valid)


def print_generation_report(rows: list[dict], k: int, judge_model: str) -> None:
    print(f"\nGeneration, k = {k}, judge = {judge_model}")
    print(f"{'Q':>3}  {'faithful':>8}  {'relevancy':>9}  answer")
    for r in rows:
        print(f"{r['id']:>3}  {r['faithfulness']:>8.2f}  {r['relevancy']:>9.2f}  "
              f"{' '.join(r['answer'].split())}")
    for name in ("faithfulness", "relevancy"):
        mean, count = average([r[name] for r in rows])
        print(f"{name} = {mean:.3f}   ({count} of {len(rows)} answers scored)")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG evaluation: retrieval and generation.")
    parser.add_argument("--k", type=int, nargs="+", default=[query_data.DEFAULT_K],
                        help="Number(s) of retrieved chunks to evaluate")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="Skip the generated answers, which are slow to produce and judge")
    parser.add_argument("--judge", default=JUDGE_MODEL, help="Ollama model that judges the answers")
    args = parser.parse_args()
    if min(args.k) < 1:
        parser.error("--k must be at least 1")

    questions = load_questions()
    check_expected_ids(questions, set(query_data.load_vector_store().get(include=[])["ids"]))

    # LLM answers can contain characters that a Windows console cannot print.
    sys.stdout.reconfigure(errors="replace")

    try:
        # Search once with the largest k: the results for a smaller k are the start of that list.
        results = {q["id"]: query_data.search(q["question"], k=max(args.k)) for q in questions}
        retrieved = {qid: [document.id for document, _distance in found]
                     for qid, found in results.items()}
        for k in args.k:
            print_report(evaluate(questions, retrieved, k))
        if not args.retrieval_only:
            print("\nGenerating and judging the answers, this takes a few minutes...", flush=True)
            for k in args.k:
                rows = generate_answers(questions, results, k)
                asyncio.run(judge_answers(rows, args.judge))
                print_generation_report(rows, k, args.judge)
    except ConnectionError as error:
        raise SystemExit(f"Ollama is not reachable, start it first. ({error})") from error
    except ResponseError as error:
        raise SystemExit(f"Ollama could not run a model: {error}") from error


if __name__ == "__main__":
    main()

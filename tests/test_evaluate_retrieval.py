"""Tests for the evaluation script. They do not need Ollama or the database."""

import asyncio
import math

import pytest
from langchain_core.documents import Document
from langchain_core.language_models import SimpleChatModel
from ollama import ResponseError

import evaluate_retrieval as ev


def test_one_expected_chunk_scores_by_its_rank():
    assert ev.score(["a"], ["a", "b"]) == {"rr": 1.0, "ap": 1.0}
    assert ev.score(["a"], ["b", "a"]) == {"rr": 0.5, "ap": 0.5}
    assert ev.score(["a"], ["b", "c"]) == {"rr": 0.0, "ap": 0.0}


def test_missing_second_chunk_lowers_ap_but_not_rr():
    assert ev.score(["a", "b"], ["a", "c"]) == {"rr": 1.0, "ap": 0.5}


def test_evaluate_averages_over_questions_and_cuts_at_k():
    questions = [{"id": 1, "sources": ["a"]}, {"id": 2, "sources": ["b"]}]
    retrieved = {1: ["a", "x", "y"], 2: ["x", "y", "b"]}
    assert ev.evaluate(questions, retrieved, k=2)["mrr"] == 0.5
    assert ev.evaluate(questions, retrieved, k=3)["mrr"] == pytest.approx(2 / 3)


def test_unanswerable_questions_are_skipped():
    questions = ev.load_questions()
    assert questions
    assert all(q["sources"] for q in questions)


def test_unknown_chunk_stops_the_evaluation():
    with pytest.raises(SystemExit, match="chunk-99"):
        ev.check_expected_ids([{"sources": ["chunk-99"]}], {"chunk-0"})


def test_answers_are_generated_from_the_first_k_chunks(monkeypatch):
    class FakeChain:
        def invoke(self, inputs):
            return f" {inputs['question']} | {inputs['context']} "

    monkeypatch.setattr(ev.query_data, "build_chain", lambda model: FakeChain())
    results = {1: [(Document("first"), 0.1), (Document("second"), 0.2)]}

    rows = ev.generate_answers([{"id": 1, "question": "Why?"}], results, k=1)

    assert rows[0]["answer"].startswith("Why?")
    assert "first" in rows[0]["context"]
    assert "second" not in rows[0]["context"]


def test_average_leaves_out_failed_judgements_and_counts_the_rest():
    assert ev.average([1.0, math.nan, 0.5]) == (0.75, 2)
    mean, count = ev.average([math.nan])
    assert math.isnan(mean) and count == 0


def test_strip_citations_keeps_the_text():
    assert ev.strip_citations("It costs $65 [Source 2, page 1].") == "It costs $65."
    assert ev.strip_citations("Away from [Source 1], 4 May [maybe].") == "Away from, 4 May [maybe]."


class FakeJudge(SimpleChatModel):
    """Finds two statements, supports only the first, and guesses the same question every time."""

    model: str = "fake"
    format: str = ""
    temperature: float = 0.0

    @property
    def _llm_type(self):
        return "fake"

    def _call(self, messages, stop=None, run_manager=None, **kwargs):
        prompt = messages[0].content
        if "noncommittal" in prompt:
            evasive = int("I don't know" in prompt.rsplit("input:", 1)[-1])
            return f'{{"question": "guess", "noncommittal": {evasive}}}'
        if "verdict" in prompt:
            return ('{"statements": [{"statement": "a", "reason": "r", "verdict": 1},'
                    ' {"statement": "b", "reason": "r", "verdict": 0}]}')
        return '{"statements": ["a", "b"]}'


class FakeEmbeddings:
    def __init__(self, model):
        pass

    def embed_query(self, text):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [[0.6, 0.8] for _ in texts]


def test_judge_answers_uses_the_ragas_scores(monkeypatch):
    monkeypatch.setattr("langchain_ollama.ChatOllama", FakeJudge)
    monkeypatch.setattr("langchain_ollama.OllamaEmbeddings", FakeEmbeddings)
    rows = [{"id": i, "question": "Q?", "context": "c", "answer": answer}
            for i, answer in enumerate(["It is 6.8 [Source 1].", "I don't know."])]

    asyncio.run(ev.judge_answers(rows, "fake"))

    assert [r["faithfulness"] for r in rows] == [0.5, 0.5]
    assert rows[0]["relevancy"] == pytest.approx(0.6)  # similarity of the two questions
    assert rows[1]["relevancy"] == 0  # evasive answer


@pytest.mark.parametrize("options, judged", [([], True), (["--retrieval-only"], False)])
def test_generation_runs_by_default(monkeypatch, capsys, options, judged):
    class FakeStore:
        def get(self, include):
            return {"ids": ["chunk-0"]}

    async def fake_judge(rows, judge_model):
        for row in rows:
            row.update(faithfulness=1.0, relevancy=0.5)

    question = {"id": 1, "question": "Q?", "answerable": True, "sources": ["chunk-0"]}
    monkeypatch.setattr(ev, "load_questions", lambda: [question])
    monkeypatch.setattr(ev.query_data, "load_vector_store", FakeStore)
    monkeypatch.setattr(ev.query_data, "search", lambda q, k: [(Document("text", id="chunk-0"), 0.1)])
    monkeypatch.setattr(ev, "generate_answers",
                        lambda questions, results, k: [{"id": 1, "answer": "An answer."}])
    monkeypatch.setattr(ev, "judge_answers", fake_judge)
    monkeypatch.setattr("sys.argv", ["evaluate_retrieval.py", *options])
    ev.main()

    output = capsys.readouterr().out
    assert f"MRR@{ev.query_data.DEFAULT_K} = 1.000" in output
    assert ("faithfulness = 1.000" in output) == judged
    assert ("relevancy = 0.500" in output) == judged


def test_a_stuck_judge_loses_one_score_but_real_errors_stop_the_run():
    async def fail(message, status):
        raise ResponseError(message, status)

    stuck = fail("prediction aborted, token repeat limit reached", -1)
    assert asyncio.run(ev.score_or_none(stuck)) is None
    with pytest.raises(ResponseError):
        asyncio.run(ev.score_or_none(fail("model not found", 404)))


def test_unreadable_judge_output_gives_nan(monkeypatch):
    class BrokenJudge(FakeJudge):
        def _call(self, messages, stop=None, run_manager=None, **kwargs):
            return "not JSON"

    monkeypatch.setattr("langchain_ollama.ChatOllama", BrokenJudge)
    monkeypatch.setattr("langchain_ollama.OllamaEmbeddings", FakeEmbeddings)
    rows = [{"id": 1, "question": "Q?", "context": "c", "answer": "It is 6.8."}]

    asyncio.run(ev.judge_answers(rows, "fake"))

    assert math.isnan(rows[0]["faithfulness"]) and math.isnan(rows[0]["relevancy"])

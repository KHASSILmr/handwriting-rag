"""Local chat page for the garden records RAG.

Usage:
  python app.py        # then open http://127.0.0.1:8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import query_data

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Riverbend garden records chat")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    number: int
    document: str
    page: int | None
    distance: float
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> dict:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="The question is empty.")
    try:
        return query_data.answer_question(question)
    except FileNotFoundError as error:
        # No vector database yet.
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ConnectionError as error:
        # The ollama client raises ConnectionError when the Ollama server is not running.
        raise HTTPException(
            status_code=503, detail="Cannot reach Ollama. Start it with `ollama serve`."
        ) from error


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)

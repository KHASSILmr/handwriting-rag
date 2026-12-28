# Chat with handwritten documents

A question-answering system for the handwritten records of the (fictional) Riverbend Community Garden. It reads scanned pages with OCR, indexes the text in a vector database, and answers questions in a chat page that shows the document and page behind each answer.

Everything runs locally with open-source models. No paid API is used and no document leaves the machine.

**Results at a glance** (11 questions, 3 retrieved chunks per question)

| Step | Result |
|---|---|
| Extraction | 0.2% to 2.0% character error on four documents, 34% on the letter in joined handwriting |
| Tables | 49 of 52 table cells read correctly |
| Retrieval | MRR 0.909, MAP 0.917 (averages over the questions); every expected chunk is found |
| Answers | 6 of 11 correct; the 5 others all concern facts misread by the OCR |
| LLM as a judge | Average faithfulness 0.700 (7 of 11 answers score 1.00), average response relevancy 0.912 |

## Contents

1. [How it works](#how-it-works)
2. [Installation](#installation)
3. [Running the project](#running-the-project)
4. [Project structure](#project-structure)
5. [Technical choices](#technical-choices)
6. [Evaluation and results](#evaluation-and-results)
7. [Known limits and next steps](#known-limits-and-next-steps)
8. [Troubleshooting](#troubleshooting)

## How it works

```mermaid
flowchart LR
    A[Scanned PDFs] -->|extract.py + cleanup.py| B[Text files]
    B -->|create_database.py| C[(Chroma database)]
    Q[Question] -->|query_data.py| D[3 closest chunks]
    C --> D
    D --> E[Mistral 7B]
    E --> F[Answer with sources]
```

1. **Extraction.** Each PDF page is rendered as an image, cleaned, and read by Tesseract. The position of each word is used to rebuild lines, paragraphs and table columns. A cleanup step then corrects common OCR confusions.
2. **Indexing.** Each page is split into chunks of about 500 characters. Every chunk keeps its document name and page number, and is stored with its embedding in Chroma. The 6 pages give 9 chunks.
3. **Answering.** The question is embedded with the same model, the closest chunks are retrieved, and the LLM must answer from those chunks only, citing them as `[Source N]`.
4. **Display.** The chat page shows the answer with its sources: document, page and the exact passage.

## Installation

### Requirements

| Tool | Purpose | Notes |
|---|---|---|
| Python | Runs the project | Developed and tested with 3.12 |
| [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) | Reads the scanned pages | Tested with 5.5, English language data |
| [Ollama](https://ollama.com/download) | Runs the models locally | Needs `mistral:7b` and `qwen3-embedding:4b` |

A GPU is strongly recommended. The project was developed on an NVIDIA RTX 4060 Laptop (8 GB). Once loaded, Mistral uses about 5 GB of GPU memory and the embedding model about 3.5 GB.

### Steps

**1. Get the code** and open a terminal in the project folder.

**2. Create a virtual environment and install the Python packages.**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Install Tesseract.**

- Windows: use the installer linked above. The default folder, `C:\Program Files\Tesseract-OCR`, is detected automatically.
- macOS: `brew install tesseract`
- Debian or Ubuntu: `sudo apt install tesseract-ocr`

On any system, Tesseract also works from another folder if it is on the `PATH`.

**4. Download the two models.**

```bash
ollama pull mistral:7b
ollama pull qwen3-embedding:4b
```

## Running the project

Run every command from the project folder, with the virtual environment activated. From step 2 on, Ollama must be running: open the Ollama application, or run `ollama serve` in a separate terminal.

### 1. Extract the text

```bash
python extract.py
```

This reads `data/pdfs/` and writes the text to `output/text/`, a readable PDF version to `output/pdf/`, and the list of corrections made to `output/corrections.log`.

| Option | Default | Effect |
|---|---|---|
| `--dpi` | `300` | Resolution used to render the pages |
| `--psm` | `4` | Tesseract page segmentation mode |
| `--lang` | `eng` | Tesseract language |
| `--no-clean` | off | Keeps the raw OCR text, without corrections |

### 2. Build the vector database

```bash
python create_database.py
```

This deletes and rebuilds the `chroma/` folder, then runs one test search. Run it again whenever the extracted text or the chunk settings change.

### 3. Start the chat page

```bash
python app.py
```

Open <http://127.0.0.1:8000> and ask a question. Click a source to read the passage it refers to.

### 4. Ask from the terminal (optional)

```bash
python query_data.py "Which bed is too acidic, and what should be added to it?"
```

| Option | Default | Effect |
|---|---|---|
| `--k` | `3` | Number of chunks to retrieve |
| `--source` | all documents | Searches one document only, for example `02_soil_lab_notes` |
| `--model` | `mistral:7b` | Ollama model that writes the answer |

### 5. Run the evaluation

```bash
python evaluate_retrieval.py                              # retrieval and answers, a few minutes
python evaluate_retrieval.py --retrieval-only             # MRR and MAP only
python evaluate_retrieval.py --retrieval-only --k 2 3 5   # compare several values of k
```

`--judge <model>` selects another Ollama model to judge the answers.

### 6. Run the tests

```bash
python -m pytest
```

The 20 tests use neither Ollama nor the database, so they run on any machine.

## Project structure

```text
handwriting-rag/
├── data/
│   ├── pdfs/                   # input: the 5 scanned PDFs
│   └── questions.json          # evaluation questions
├── output/                     # generated by extract.py
│   ├── text/                   # extracted text, used to build the database
│   └── pdf/                    # the same text as readable PDFs
├── chroma/                     # generated by create_database.py, not versioned
├── static/
│   └── index.html              # chat page
├── tests/
│   ├── test_app.py
│   └── test_evaluate_retrieval.py
├── extract.py
├── cleanup.py
├── create_database.py
├── query_data.py
├── app.py
├── evaluate_retrieval.py
├── .gitignore
├── pytest.ini
├── requirements.txt
├── TECHNICAL_TEST.md
└── README.md
```

### Files

| File | Role |
|---|---|
| `extract.py` | Renders each PDF page, runs Tesseract, rebuilds the reading order and the tables, and writes the text and PDF outputs. |
| `cleanup.py` | Corrects OCR errors in numbers, symbols and spelling. Called by `extract.py`. |
| `create_database.py` | Splits the text into chunks, computes the embeddings and stores them in Chroma. |
| `query_data.py` | Core of the RAG: search, prompt, answer generation and choice of the sources to show. Also usable from the terminal. |
| `app.py` | FastAPI server. Serves the chat page and the `POST /api/chat` endpoint. |
| `evaluate_retrieval.py` | Measures retrieval (MRR, MAP) and generated answers (faithfulness, response relevancy). |
| `pytest.ini` | Test configuration. |
| `requirements.txt` | Python dependencies, grouped by use. |
| `TECHNICAL_TEST.md` | The original assignment. |

### Folders

| Folder | Content |
|---|---|
| `data/pdfs/` | The source documents: meeting minutes (2 pages), soil lab notes, tool maintenance log, volunteer letter and harvest report. |
| `data/questions.json` | 11 questions with the expected answer, accepted keywords and the chunks that contain the answer. Used by the evaluation only, never by the pipeline. |
| `output/text/` | One `.txt` file per document, with a `=== Page N ===` line before each page. |
| `output/pdf/` | The extracted text laid out in a fixed-width font, to compare with the scans by eye. |
| `chroma/` | The vector database. Rebuilt by `create_database.py`. |
| `static/` | The chat page: HTML, CSS and JavaScript in one file, with no build step. |
| `tests/` | API behaviour, choice of sources, metric calculations, and the evaluation script with fake models. |

### API

`POST /api/chat` takes `{"question": "..."}` and returns:

| Field | Content |
|---|---|
| `answer` | The generated answer, with `[Source N]` citations |
| `sources` | List of passages used, each with `number`, `document`, `page`, `distance` and `text` |

An empty question returns status 422. A missing database, or Ollama not running, returns 503 with an explanation.

## Technical choices

| Choice | Reason | Trade-off |
|---|---|---|
| **Tesseract** for OCR | Open source, runs on a CPU, and gives the position and confidence of every word, which is what makes it possible to rebuild tables | Weak on joined handwriting |
| **Tables rebuilt from word positions** | Columns stay aligned, so a row such as `B  5.2  44%  low` keeps its meaning for the LLM | Relies on clear gaps between columns |
| **Rule-based cleanup** | Predictable and logged. The vocabulary comes from the OCR output and an English dictionary, never from the evaluation data | Cannot detect a wrong but plausible number, such as 14 instead of 11 |
| **500-character chunks, 100 overlap** | A page has about 400 to 560 characters, so a table normally stays in one piece | Three pages are still split in two |
| **Title line in each chunk** | `[soil lab notes, page 1]` gives context to a chunk that would mean little alone | Slightly longer chunks |
| **`qwen3-embedding:4b`** | Open source and runs locally through Ollama | Does not fit on an 8 GB GPU together with Mistral |
| **Chroma** | Stored in a local folder, no server to install | Would need review for a much larger collection |
| **`mistral:7b`** | Open source and fits on an 8 GB GPU | A small model: it sometimes guesses despite the instructions |
| **3 chunks per question** | The smallest value that finds every expected chunk in the evaluation; see the comparison below | A third of this small database is retrieved each time, so finding the right chunk is fairly easy |
| **FastAPI and one HTML file** | Small, easy to test, nothing to compile | No conversation memory: each question is independent |

### Keeping answers honest

- The prompt allows only the retrieved context and requires a citation for each fact.
- When the answer is missing, the model must reply with one fixed sentence: *"I don't know: the documents do not say."*
- The page shows the cited passages. If the model forgets to cite, all retrieved passages are shown rather than none.
- A refusal shows no source and is displayed in a different colour.

## Evaluation and results

### Extraction

The OCR output was compared with a reference transcription made from the page images. Case and spacing are ignored.

| Document | Character error rate | Word error rate |
|---|---|---|
| Meeting minutes | 0.3% | 1.8% |
| Soil lab notes | 0.7% | 3.2% |
| Tool maintenance log | 0.2% | 1.1% |
| Volunteer letter | **34.0%** | **50.0%** |
| Harvest report | 2.0% | 8.5% |

The three tables contain 52 data cells, and 49 are correct. The errors are the pH and moisture of bed C (6.3 instead of 6.8, 23% instead of 28%) and the weight of the lettuce (1 kg instead of 17 kg).

This comparison was a one-off measurement. Neither the script nor the reference transcription is included in the repository.

### Retrieval

Measured with the LlamaIndex metrics on the 11 questions:

| Chunks retrieved (k) | MRR | MAP |
|---|---|---|
| 2 | 0.909 | 0.886 |
| **3 (current setting)** | 0.909 | 0.917 |
| 5 | 0.909 | 0.917 |

- **MRR** (mean reciprocal rank) shows how high the first correct chunk is ranked.
- **MAP** (mean average precision) also checks that all the correct chunks are found.

The first retrieved chunk is correct for 9 of the 11 questions. With k = 2, the harvest table needed for question 11 is missed. With k = 3, every expected chunk is retrieved, and k = 5 brings no further gain.

### Answers

The chatbot answered the 11 questions with its current settings. Each answer was evaluated in two ways:

1. **Against the expected answer**, by hand: **6 of 11 are correct**.
2. **With an LLM as a judge**, using two Ragas metrics and `mistral:7b` as the judge:

| Metric | Score | What it measures |
|---|---|---|
| **Faithfulness** | **0.700** | Share of the statements in the answer that the retrieved chunks support |
| **Response relevancy** | **0.912** | The judge writes questions that the answer would fit; the score is their similarity to the real question |

Both metrics are calculated separately for each question; the scores above are the averages over the 11 questions. An average of 0.700 therefore does not mean that every answer is 70% faithful: seven answers score 1.00 and three score close to 0.

Scores for each question, from the same run:

| # | Question topic | Correct | Faithfulness | Relevancy | Comment |
|---|---|---|---|---|---|
| 1 | Cost of the pump and who orders it | Yes | 1.00 | 0.99 | |
| 2 | Closing time | Yes | 0.00 | 0.78 | The OCR reads `t pm`; the model guessed 7 pm |
| 3 | Families on the waiting list | No | 1.00 | 0.80 | OCR: 14 instead of 11 |
| 4 | Next meeting | Yes | 1.00 | 0.99 | |
| 5 | pH of bed C | No | 1.00 | 1.00 | OCR: 6.3 instead of 6.8 |
| 6 | Bed that is too acidic | Yes | 1.00 | 0.86 | |
| 7 | Cost of the seal repair | Yes | 1.00 | 0.99 | |
| 8 | Who has the spare key | Yes | 0.67 | 0.91 | Judge error: the answer is fully supported |
| 9 | Dates when Emma Wilson is away | No | 0.03 | 0.82 | OCR: dates garbled; the model answered 4 April to 5 May instead of 4 to 18 May |
| 10 | Total harvest | No | 1.00 | 0.94 | OCR: 80 kg instead of 180 kg |
| 11 | Crop in the bed with the lowest pH | No | 0.00 | 0.95 | Right crop (lettuce), but OCR: 1 kg instead of 17 kg. Judge error: the answer matches the retrieved text |

The model does not write exactly the same answers on each run, so these scores vary slightly.

### What the results show

- **OCR quality limits the system more than retrieval or generation.** All five wrong answers concern a fact that the OCR misread.
- **A low error rate can hide a wrong fact.** The meeting minutes have 0.3% character error, yet the size of the waiting list is wrong.
- **Faithful does not mean correct.** Questions 3, 5 and 10 score 1.00 with a wrong answer, because they repeat the OCR error exactly.
- **Relevant does not mean correct either.** Relevancy only checks that the answer addresses the question: the wrong pH in question 5 scores 1.00.
- **The judge makes mistakes.** It underrates questions 8 and 11, so the true faithfulness is probably higher than 0.700.

## Known limits and next steps  

| Limit | Possible improvement |
|---|---|
| Joined handwriting is poorly read | Use a vision model or a handwriting model for pages with low OCR confidence |
| Misread numbers go unnoticed | Flag low-confidence numbers and check totals: the harvest weights should add up to the stated total |
| Refusals are not evaluated: all 11 questions have an answer | Add questions whose answer is not in the documents |
| An answer containing "I don't know" shows no source, even if part of it is supported | Detect the exact refusal sentence instead of a phrase |
| Mistral judges its own answers, and makes visible mistakes | Use a different, stronger model as judge |
| Small test set: 11 questions, 9 chunks | One question changes a score by up to 0.09; add questions and documents |
| Extraction and `extract.py` have no automated tests or evaluation script | Add the reference transcription and an extraction score to the evaluation |
| About 20 seconds per question on an 8 GB GPU, mostly spent swapping the two models | Use a smaller embedding model |
| Chunk IDs in `questions.json` depend on the chunk settings | Check them after each database rebuild that changes the text or the chunk size |

## Troubleshooting

| Message or symptom | Solution |
|---|---|
| `Cannot reach Ollama` or `Ollama is not reachable` | Start the Ollama application or run `ollama serve` |
| `model ... not found` | Run the two `ollama pull` commands from the installation |
| `Vector database not found` | Run `python create_database.py` from the project folder |
| `No .txt files in ...` | Run `python extract.py` first |
| `tesseract is not installed or it's not in your PATH` | Install Tesseract, or add its folder to the `PATH` |
| `Chunks not in the database` | The database has changed: update `sources` in `data/questions.json` |
| `No module named ...` | Activate the virtual environment, then run `pip install -r requirements.txt` |
| PowerShell refuses to run `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| Very slow answers | Run `ollama ps` to check that the model is running on the GPU |

# Enterprise AI Insight Copilot

A local-first portfolio project combining business analytics, machine-learning anomaly detection, document retrieval (RAG), and Generative AI.

## Features

### CSV analytics and anomaly detection
- Upload a CSV or use the included synthetic sample.
- Select numeric business metrics.
- Detect unusual rows with an Isolation Forest model.
- Review anomaly scores, ask a local LLM to explain the evidence, and download results.

### PDF question answering with RAG
- Upload one or more text-based PDF documents.
- Extract text with PyMuPDF while retaining page numbers.
- Split pages into overlapping text chunks.
- Generate local embeddings through Ollama (`nomic-embed-text`).
- Store vectors and metadata in a persistent local ChromaDB collection.
- Retrieve the most relevant passages for a question.
- Ask a local Ollama chat model (default: `qwen3.5:2b`) to answer with passage citations such as `[1]`.
- Inspect the exact retrieved text and its source document/page.

> The PDF index is stored locally in `storage/chroma/`. The RAG feature does not send document text to a hosted API. The current version extracts selectable PDF text only; scanned/image-only PDFs need OCR, which is not included. The sample CSV is synthetic. Anomaly flags are review signals, not proof of fraud, waste, or root cause.

## Requirements

- Windows 10/11
- Python 3.11 or 3.12 recommended (the app can also run on supported newer Python versions if all dependencies install correctly)
- 16 GB RAM recommended
- Ollama installed and running
- A local chat model (default: `qwen3.5:2b`)
- A separate embedding model (default: `nomic-embed-text`)

## Setup on Windows 11

Open PowerShell in this project folder.

```powershell
# Create the environment only if it does not already exist
py -3.11 -m venv .venv

# If PowerShell blocks activation, run this once in the current terminal
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force

.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you already have a working `.venv`, do not recreate it. Activate it and run the dependency installation command.

## Install the local Ollama models

Start Ollama from the Windows Start menu, then run these commands in PowerShell:

```powershell
ollama pull qwen3.5:2b
ollama pull nomic-embed-text
ollama list
```

The chat model generates answers. The embedding model converts PDF chunks and user questions into vectors for semantic retrieval. They are separate jobs and separate model downloads. This project calls Ollama's `/api/embeddings` endpoint for compatibility with older Ollama versions such as 0.40.x.

## Run the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## How to use the RAG section

1. Keep Ollama running in the background.
2. In the app sidebar, set the embedding model to `nomic-embed-text` and the answer model to `qwen3.5:2b`.
3. Upload one or more text-based PDFs in **RAG Document Intelligence**.
4. Select **Index PDFs**. The first time, Ollama loads the embedding model; indexing may take a little time for large PDFs.
5. Ask a question about the uploaded documents.
6. Read the answer and expand **Retrieved evidence** to inspect the source passages, document names, and page numbers.

For a first test, use a short PDF with selectable text (for example, a public user guide or a document you wrote yourself). Avoid uploading confidential company documents unless you have permission to store them on your device.

## Project structure

```text
enterprise_ai_insight_copilot/
├── app.py
├── data/
│   └── sample_business_metrics.csv
├── src/
│   ├── __init__.py
│   ├── anomaly.py
│   ├── llm.py
│   └── rag.py
├── tests/
│   ├── test_anomaly.py
│   └── test_rag.py
├── storage/                 # Created locally; excluded from Git
│   └── chroma/               # Persistent ChromaDB vector database
├── .env.example
├── .gitignore
└── requirements.txt
```

## RAG pipeline

```text
PDF upload
   ↓
PyMuPDF text extraction (with page numbers)
   ↓
Chunking with overlap
   ↓
Ollama nomic-embed-text embeddings
   ↓
ChromaDB persistent vector collection
   ↓
Question embedding and similarity retrieval
   ↓
Qwen chat model with retrieved passages
   ↓
Answer with [1], [2] passage citations
```

## Troubleshooting

- **`ollama` not recognized:** close and reopen PowerShell after installing Ollama. Confirm with `ollama --version`.
- **Embedding model missing:** run `ollama pull nomic-embed-text` and check `ollama list`.
- **Chat model missing:** run `ollama pull qwen3.5:2b` and check `ollama list`.
- **Could not connect to Ollama:** start the Ollama desktop app and confirm the address is `http://localhost:11434`.
- **No selectable text found:** the PDF may be a scan. This version does not include OCR; use a text-based PDF.
- **Chroma SQLite version error:** Chroma requires a sufficiently recent SQLite build. Use a current official Python 3.11/3.12 installer, recreate the virtual environment only if necessary, and reinstall requirements.
- **Long indexing time:** begin with a short PDF (a few pages) and add larger documents after the first test works.

## Important limitations

- Retrieval returns the closest passages it can find; semantic similarity is not proof that a passage fully answers a question.
- The answer model can still make mistakes. Always inspect the retrieved evidence and original PDF.
- If a document does not contain the answer, the prompt instructs the model to say so, but this is not a mathematical guarantee.
- Local Chroma persistence is suitable for development and a portfolio demonstration. A production deployment would need access controls, monitoring, backups, document lifecycle handling, and a server-backed vector database configuration.
- Do not use anomaly flags or generated explanations as the sole basis for financial or operational decisions.

## AI anomaly investigation agent

The app includes a bounded, read-only investigation workflow that combines:

1. `inspect_anomaly` — captures the selected flagged CSV record and the configured model features.
2. `calculate_cost_variance` — calculates actual minus expected cost when recognized actual/expected cost columns are available.
3. `search_policy_documents` — runs targeted semantic searches against the locally indexed ChromaDB PDF collection.
4. `synthesize_investigation_report` — asks the local Ollama chat model to prepare a cited analyst report from the record and retrieved passages.

To use it, upload a CSV, run anomaly detection, index at least one policy PDF in **RAG Document Intelligence**, then select a flagged record under **AI Anomaly Investigation Agent** and click **Investigate selected anomaly**. Review the retrieved policy evidence beside the report. The agent does not execute cloud actions, delete resources, alter credentials, or establish root cause from an anomaly score alone.

The investigation module is in `src/agent.py`. The LLM report function is in `src/llm.py`. Deterministic arithmetic tests are in `tests/test_agent.py`.

Install the test runner and run tests with:

```powershell
python -m pip install pytest
python -m pytest -q
```


## FastAPI + PostgreSQL backend (Milestone 5)

The project now includes an optional FastAPI service and SQLAlchemy persistence layer. It stores analysis-run summaries, up to 200 flagged records per run, and AI investigation reports. Streamlit can send these records to the API using the **Save analysis run** and **Save investigation report to backend** actions.

### 1. Install the backend dependencies

Activate the existing virtual environment, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Start the API (SQLite, easiest first run)

The default database is a local SQLite file at `storage/enterprise_ai.db`. The API creates its tables at startup.

Open a **second** PowerShell terminal in the project folder and run:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to inspect and test the API. Check `http://127.0.0.1:8000/health` for API/database status. Keep the host at `127.0.0.1` for local development.

### 3. Connect Streamlit to the API

In the original terminal, start Streamlit:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

In the Streamlit sidebar, keep **FastAPI address** as `http://127.0.0.1:8000`, click **Check backend connection**, and then use **Save analysis run** after anomaly detection. After generating an agent report, use **Save investigation report to backend**. Saved records can be viewed in the API docs through the GET endpoints.

### 4. Switch to PostgreSQL (optional, recommended for the database milestone)

For the easiest local PostgreSQL option, install Docker Desktop, then from the project folder run:

```powershell
docker compose -f docker-compose.postgres.yml up -d
```

In the project `.env` file, set:

```dotenv
DATABASE_URL=postgresql+psycopg://copilot:copilot_dev_password@localhost:5432/enterprise_ai
```

The compose file binds PostgreSQL to localhost only and uses development credentials. Do not reuse these credentials outside a local demo. Restart the FastAPI process after changing `.env`; it will create the tables in PostgreSQL on startup. To stop the database container:

```powershell
docker compose -f docker-compose.postgres.yml down
```

Keep the named volume if you want to keep your local development data. `down -v` deletes that database volume.

### API endpoints

- `GET /health` — API and database health check.
- `POST /api/v1/analysis-runs` — save an ML analysis run and its flagged records.
- `GET /api/v1/analysis-runs` — list recent analysis runs.
- `GET /api/v1/analysis-runs/{run_id}` — get one run and its anomaly details.
- `GET /api/v1/analysis-runs/{run_id}/anomalies` — list its flagged records.
- `POST /api/v1/investigations` — save an AI investigation report and evidence.
- `GET /api/v1/investigations` — list recent investigation reports.
- `GET /api/v1/investigations/{investigation_id}` — retrieve one report.

Interactive API documentation: `/docs`.

### Data and security notes

This is a local portfolio prototype, not a production-ready service. It has no user authentication, authorization, tenant separation, or encryption-at-rest configuration. Do not expose it to the internet or upload confidential company/customer records. It stores only the analysis metadata, top 200 anomaly details per saved run, and the investigation report/evidence submitted by the UI. Review stored fields before using non-synthetic data. For a production system, add authentication, role-based access, request-size limits, migrations, backups, audit controls, secrets management, and privacy review.

### Backend tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

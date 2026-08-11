# RAG_BASE

A minimal Retrieval-Augmented Generation (RAG) starter project — ingest documents, build embeddings, and query with an LLM.

## Features
- Document ingestion and PDF loading
- Embedding generation and vector store (Chroma)
- RAG chain wiring and example `app.py`

## Requirements
- Python 3.9+
- pip

## Setup
1. Create and activate a virtual environment:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1   # PowerShell
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Add any required environment variables in `.env` (API keys, etc.).

## Usage
- Build or update the vector DB (example):

```powershell
python ingest.py
```

- Run the example app:

```powershell
python app.py
```

## Tests
Run the included tests:

```powershell
python -m pytest test_embedding.py test_vector_db.py
```

## Project layout
- `app.py` — example runner
- `ingest.py` — ingestion pipeline
- `services/` — LLM, embeddings, and vector DB helpers
- `vector_store/` — local vector store wrapper
- `chroma_db/` — local Chroma DB files (committed for convenience)

## Notes
- The repo currently includes local Chroma DB files under `chroma_db/`. Remove them from the repo and add to `.gitignore` if you prefer not to commit binary DB files.
- Add a `LICENSE` file if you want to publish under a specific license.

## Contributing
PRs welcome — please open an issue first for larger changes.

---
Generated README by GitHub Copilot assistant.

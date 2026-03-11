# RAGAgent — LangGraph + FastAPI + Chainlit

A production-style Retrieval-Augmented Generation (RAG) agent built with **LangGraph** and **LangChain**, exposed via **FastAPI**, and optionally interacted with through a **Chainlit** chat UI.

## Features

- ✅ LangGraph agent with:
  - Query analysis + optional clarification loop
  - Tool-based retrieval (Chroma)
  - Answer evaluation + optional query rewrite loop
  - SQLite checkpointing (thread/session persistence)
- ✅ FastAPI backend:
  - `/query` for chat turns
  - `/state/{session_id}` for debugging state
- ✅ Chainlit UI:
  - Debugger Mode toggle
  - “Show State” action button
  - `/state` command to dump full state

---

## Repository Structure (suggested)

```text
.
├── rag_agent.py            # LangGraph agent + tools + build_agent()
├── app.py                  # FastAPI server (exposes endpoints)
├── chainlit_app.py         # Chainlit UI client for FastAPI
├── prompts.py              # Prompt templates (analyzer/generator/reviewer/rewriter)
├── chroma_langchain_db/    # Chroma persisted store (local)
├── rag_agent.db            # SQLite checkpoint DB (created at runtime)
├── .env                    # Environment variables (DO NOT COMMIT)
└── README.md
```

---

## Prerequisites

- Python 3.11+ recommended (works with newer versions too, depending on deps)
- A Chroma persisted directory at `./chroma_langchain_db` (or update env vars)
- API keys for your LLM provider (OpenAI / Google Gemini etc.)

---

## Setup

### 1) Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

If you use `uv`:

```bash
pip install uv
uv pip install -r requirements.txt
```

Or with pip:

```bash
pip install -r requirements.txt
```

#### Using `pyproject.toml` (recommended)

If you have a `pyproject.toml` (and ideally `uv.lock`) in the project root, prefer:

```bash
uv sync
```

This will install exactly what’s declared in `pyproject.toml` (and pinned in `uv.lock` if present) into your virtual environment.

Common variants:

```bash
# fresh environment
rm -rf .venv
uv sync

# install optional extras (if defined)
uv sync --all-extras

# install a dependency group (if you use groups, e.g., dev)
uv sync --group dev
```

Quick sanity check:

```bash
uv run python -c "import fastapi, uvicorn, chainlit; print('ok')"
```

> If you don’t have a `requirements.txt`, install the essentials:

```bash
pip install fastapi uvicorn chainlit httpx aiosqlite langgraph langchain langchain-chroma langchain-google-genai chromadb pydantic
```

---

## Environment Variables

### ⚠️ Security Warning

**Never commit real keys**. Add `.env` to `.gitignore`.

Create a `.env` file (example below) using placeholders:

```env
# Optional: for research agents with external search
# TAVILY_API_KEY=tvly-...

# Model provider keys (use only the ones you need)
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=AIza...

# LangSmith tracing (optional)
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=Langgraph_Tutorials

# Gemini configuration
GOOGLE_GENAI_USE_VERTEXAI=FALSE

# App configuration (optional)
LOG_LEVEL=INFO
API_BASE_URL=http://localhost:8000
RAG_AGENT_DB=rag_agent.db
CHROMA_COLLECTION=whitepapers_multimodal_new
CHROMA_PERSIST_DIR=./chroma_langchain_db
RAG_TOP_K=5
```

Load `.env` into your shell (optional):

```bash
set -a
source .env
set +a
```

---

## Run the FastAPI Server

### Option A: Run via Python

```bash
python app.py
```

### Option B: Run via Uvicorn

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Server will be available at:

- http://localhost:8000

---

## API Endpoints

### 1) POST `/query`

**Request**

```json
{
  "session_id": "demo1",
  "user_query": "What is observability?"
}
```

**Response**

```json
{
  "session_id": "demo1",
  "response": "..."
}
```

Example:

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo1","user_query":"What is observability?"}'
```

### 2) GET `/state/{session_id}`

Example:

```bash
curl "http://localhost:8000/state/demo1"
```

---

## Run the Chainlit UI

Chainlit defaults to port `8000`, so run it on a different port (e.g., `8001`):

```bash
export API_BASE_URL="http://localhost:8000"
chainlit run chainlit_app.py -w --port 8001
```

UI will be available at:

- http://localhost:8001

### Chainlit Debug Features

- Toggle **Debugger Mode**
- Click **Show State**
- Type `/state` to dump raw JSON state

---

## Notes on Session / State

- State is persisted per `session_id` using LangGraph checkpointing.
- Multiple users are supported by using different `session_id`s.
- The agent is compiled once per server process and reused.

---

## Logging

- All node-level logs use Python `logging` (no `print`)
- Node timing is logged via a `@timeit("node_name")` decorator
- Set log level:

```bash
export LOG_LEVEL=DEBUG
```

---

## Troubleshooting

### 1) Chainlit errors about widgets (`Switch`, `Action payload`)

This usually happens due to Chainlit version differences. The provided `chainlit_app.py` uses:

- `from chainlit.input_widget import Switch`
- `cl.Action(..., payload={...})` (some versions require payload)

### 2) “Attribute app not found in module”

Ensure:

- Your FastAPI instance is named `app = FastAPI(...)`
- You’re running in the correct folder
- No import-time errors prevent module import

### 3) API keys / auth failures

Verify required env vars:

- `OPENAI_API_KEY` or `GOOGLE_API_KEY`
- Optional `LANGSMITH_API_KEY` if tracing enabled

### 4) Chroma issues (empty retrieval)

Check:

- `CHROMA_PERSIST_DIR` exists
- `CHROMA_COLLECTION` name matches the stored collection
- Embeddings model is consistent with how vectors were created

---

## Roadmap (optional)

- Streaming responses (SSE/WebSocket)
- Better debug panel: timings per node returned via API
- Auth layer (API key / OAuth)
- Deployment (Docker / Kubernetes)

---
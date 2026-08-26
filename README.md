# Jain RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about Jainism. The backend retrieves relevant passages from a vector store and uses a large language model to generate grounded answers.

## Architecture

```mermaid
flowchart LR
  UserQuery --> FastAPI
  FastAPI --> retrieve_chunks
  retrieve_chunks --> VectorStore
  VectorStore --> query_llm
  query_llm --> DeepSeekV3
  DeepSeekV3 --> Response
```

| Component | Technology |
|-----------|------------|
| API | FastAPI + Uvicorn |
| Retrieval (production) | Pinecone index `jain-chatbot` |
| Retrieval (offline eval) | Bundled Chroma store (`chroma/`, 1194 chunks) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| LLM | `deepseek-ai/DeepSeek-V3-0324` via HuggingFace Inference API |
| Frontend | Static HTML chat UI (`index.html`) |

## Prerequisites

- Python 3.12+
- `PINECONE_API_KEY` — Pinecone API key for production retrieval
- `HUGGINGFACETOKEN` — HuggingFace token for embeddings and LLM inference

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt

export PINECONE_API_KEY="your-pinecone-key"
export HUGGINGFACETOKEN="your-huggingface-token"

python main.py
```

The API starts on `http://localhost:8000`.

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/query` | POST | Ask a question (`{"query": "..."}`) |
| `/docs` | GET | Swagger UI |

Example:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the five great vows (Mahavrata) in Jainism?"}'
```

## Frontend

`index.html` is a standalone chat UI. By default it calls the deployed Render backend (`https://jain-rag-chatbot.onrender.com/query`). Open the file in a browser or serve it locally while pointing `API_URL` at your local server.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `PINECONE_API_KEY` | — | Required for Pinecone retrieval |
| `HUGGINGFACETOKEN` | — | Required for HuggingFace embeddings and LLM |
| `RETRIEVAL_BACKEND` | `pinecone` | Set to `chroma` for offline/local retrieval |
| `CHROMA_PATH` | `chroma` | Path to the bundled Chroma database |
| `CHROMA_COLLECTION` | `my_collection` | Chroma collection name |
| `RETRIEVAL_TOP_K` | `5` | Number of chunks to retrieve |
| `PORT` | `8000` | Uvicorn listen port |

## Evaluation

The project includes a pytest evaluation suite under `tests/` with a curated dataset at `tests/fixtures/eval_dataset.json`.

### Metrics

| Metric | What it measures |
|--------|------------------|
| **Precision@K** | Fraction of top-K retrieved chunks that are relevant |
| **Recall@K** | Fraction of all relevant corpus chunks found in top-K |
| **First relevant chunk** | 1-based rank of the first relevant hit (lower is better) |
| **MRR** | Mean reciprocal rank across cases |
| **Semantic similarity** | Cosine similarity between expected and actual LLM answers |
| **LLM-as-judge** | DeepSeek-V3 scores answer quality (1–5) against a rubric |

A retrieved chunk is considered **relevant** when its text contains any of the `relevant_substrings` defined for that eval case.

### Running tests

**Offline retrieval + API smoke tests** (no API keys needed):

```bash
RETRIEVAL_BACKEND=chroma pytest tests/test_retrieval_metrics.py tests/test_api.py -v
```

**Integration tests** (requires `HUGGINGFACETOKEN`; Pinecone tests also need `PINECONE_API_KEY`):

```bash
pytest -m integration -v
```

**All tests except integration:**

```bash
pytest -m "not integration" -v
```

### Test layout

```
tests/
├── conftest.py                          # Shared fixtures
├── fixtures/eval_dataset.json           # Curated eval cases
├── metrics/
│   ├── retrieval.py                     # recall@K, precision@K, MRR
│   ├── similarity.py                    # Semantic similarity
│   └── llm_judge.py                     # LLM-as-judge scorer
├── test_retrieval_metrics.py            # Offline Chroma retrieval eval
├── test_generation_similarity.py        # Generation vs expected (integration)
├── test_e2e_llm_judge.py                # Full pipeline + LLM judge (integration)
├── test_retrieval_pinecone_integration.py  # Pinecone smoke (integration)
└── test_api.py                          # FastAPI smoke tests (mocked)
```

## Cloud Agent

This repository includes [`.cursor/environment.json`](.cursor/environment.json) for Cursor Cloud Agents. It installs dependencies and starts the API server automatically.

## Project layout

```
.
├── main.py              # FastAPI application
├── rag.py               # Retrieval and generation logic
├── index.html           # Chat frontend
├── chroma/              # Local vector store (offline eval / dev)
├── requirements.txt     # Runtime dependencies
├── requirements-dev.txt # Test dependencies
└── tests/               # Evaluation suite
```

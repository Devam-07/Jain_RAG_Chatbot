import json
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
EVAL_DATASET_PATH = FIXTURES_DIR / "eval_dataset.json"


@pytest.fixture(scope="session")
def eval_dataset() -> dict:
    with EVAL_DATASET_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="session")
def chroma_corpus_documents() -> list[str]:
    import chromadb

    client = chromadb.PersistentClient(path="chroma")
    collection = client.get_collection("my_collection")
    payload = collection.get(include=["documents"])
    return [doc for doc in payload["documents"] if doc]


@pytest.fixture(scope="session")
def total_relevant_by_case(eval_dataset, chroma_corpus_documents):
    counts = {}
    for case in eval_dataset["retrieval"]:
        substrings = case["relevant_substrings"]
        total = 0
        for document in chroma_corpus_documents:
            lowered = document.lower()
            if any(substring.lower() in lowered for substring in substrings):
                total += 1
        counts[case["id"]] = total
    return counts


@pytest.fixture(scope="session")
def semantic_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: tests requiring live API credentials")


def requires_hf_token():
    import os

    if not os.getenv("HUGGINGFACETOKEN"):
        pytest.skip("HUGGINGFACETOKEN is not set")


def requires_pinecone():
    import os

    if not os.getenv("PINECONE_API_KEY"):
        pytest.skip("PINECONE_API_KEY is not set")

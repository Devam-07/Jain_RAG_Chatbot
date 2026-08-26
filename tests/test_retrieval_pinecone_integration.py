import json
from pathlib import Path

import pytest

from rag import retrieve_chunks
from tests.conftest import requires_hf_token, requires_pinecone
from tests.metrics.retrieval import first_relevant_rank, precision_at_k, recall_at_k

DATASET_PATH = Path(__file__).parent / "fixtures" / "eval_dataset.json"
RETRIEVAL_CASES = json.loads(DATASET_PATH.read_text(encoding="utf-8"))["retrieval"]


@pytest.fixture(autouse=True)
def pinecone_backend(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_BACKEND", "pinecone")


@pytest.mark.integration
@pytest.mark.parametrize("case", RETRIEVAL_CASES[:3], ids=[case["id"] for case in RETRIEVAL_CASES[:3]])
def test_pinecone_retrieval_smoke(case, total_relevant_by_case):
    requires_pinecone()
    requires_hf_token()

    k = case["k"]
    retrieved = retrieve_chunks(case["query"], top_k=k)
    assert retrieved, f"{case['id']}: Pinecone returned no chunks"

    precision = precision_at_k(retrieved, case["relevant_substrings"], k)
    recall = recall_at_k(
        retrieved,
        case["relevant_substrings"],
        k,
        total_relevant_by_case[case["id"]],
    )
    rank = first_relevant_rank(retrieved, case["relevant_substrings"])

    assert precision > 0, f"{case['id']}: precision@{k} is zero"
    assert recall > 0, f"{case['id']}: recall@{k} is zero"
    assert rank is not None, f"{case['id']}: no relevant chunk found in top {k}"

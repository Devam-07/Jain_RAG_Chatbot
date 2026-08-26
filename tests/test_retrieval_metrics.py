import json
from pathlib import Path

import pytest

from rag import retrieve_chunks
from tests.metrics.retrieval import (
    first_relevant_rank,
    macro_average,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

DATASET_PATH = Path(__file__).parent / "fixtures" / "eval_dataset.json"
RETRIEVAL_CASES = json.loads(DATASET_PATH.read_text(encoding="utf-8"))["retrieval"]

RECALL_AT_K_THRESHOLD = 0.01
PRECISION_AT_K_THRESHOLD = 0.2
FIRST_RELEVANT_RANK_MAX = 3
MRR_THRESHOLD = 0.33


@pytest.fixture(autouse=True)
def chroma_backend(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_BACKEND", "chroma")


@pytest.mark.parametrize("case", RETRIEVAL_CASES, ids=[case["id"] for case in RETRIEVAL_CASES])
def test_retrieval_case_metrics(case, total_relevant_by_case):
    k = case["k"]
    retrieved = retrieve_chunks(case["query"], top_k=k)
    substrings = case["relevant_substrings"]
    total_relevant = total_relevant_by_case[case["id"]]

    precision = precision_at_k(retrieved, substrings, k)
    recall = recall_at_k(retrieved, substrings, k, total_relevant)
    rank = first_relevant_rank(retrieved, substrings)
    mrr = reciprocal_rank(retrieved, substrings)

    assert precision >= PRECISION_AT_K_THRESHOLD, (
        f"{case['id']}: precision@{k}={precision:.3f} < {PRECISION_AT_K_THRESHOLD}"
    )
    assert recall >= RECALL_AT_K_THRESHOLD, (
        f"{case['id']}: recall@{k}={recall:.3f} < {RECALL_AT_K_THRESHOLD}"
    )
    assert rank is not None and rank <= FIRST_RELEVANT_RANK_MAX, (
        f"{case['id']}: first relevant rank={rank}, expected <= {FIRST_RELEVANT_RANK_MAX}"
    )
    assert mrr >= MRR_THRESHOLD, f"{case['id']}: MRR={mrr:.3f} < {MRR_THRESHOLD}"


def test_retrieval_macro_averages(eval_dataset, total_relevant_by_case):
    precisions = []
    recalls = []
    reciprocal_ranks = []

    for case in eval_dataset["retrieval"]:
        k = case["k"]
        retrieved = retrieve_chunks(case["query"], top_k=k)
        substrings = case["relevant_substrings"]
        total_relevant = total_relevant_by_case[case["id"]]

        precisions.append(precision_at_k(retrieved, substrings, k))
        recalls.append(recall_at_k(retrieved, substrings, k, total_relevant))
        reciprocal_ranks.append(reciprocal_rank(retrieved, substrings))

    assert macro_average(precisions) >= PRECISION_AT_K_THRESHOLD
    assert macro_average(recalls) >= RECALL_AT_K_THRESHOLD
    assert macro_average(reciprocal_ranks) >= MRR_THRESHOLD

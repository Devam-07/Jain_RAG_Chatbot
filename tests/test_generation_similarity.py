import json
from pathlib import Path

import pytest

from rag import get_relevant_context, query_llm
from tests.conftest import requires_hf_token
from tests.metrics.similarity import semantic_similarity

DATASET_PATH = Path(__file__).parent / "fixtures" / "eval_dataset.json"
GENERATION_CASES = json.loads(DATASET_PATH.read_text(encoding="utf-8"))["generation"]


@pytest.fixture(autouse=True)
def chroma_backend(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_BACKEND", "chroma")


@pytest.mark.integration
@pytest.mark.parametrize("case", GENERATION_CASES, ids=[case["id"] for case in GENERATION_CASES])
def test_generation_semantic_similarity(case):
    requires_hf_token()

    context = get_relevant_context(case["query"])
    assert context, f"{case['id']}: retrieval returned no context"

    actual = query_llm(context, case["query"])
    assert actual, f"{case['id']}: generation returned empty response"

    score = semantic_similarity(case["expected_answer"], actual)
    assert score >= case["min_semantic_similarity"], (
        f"{case['id']}: similarity={score:.3f} < {case['min_semantic_similarity']}"
    )

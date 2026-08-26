import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from main import app
from rag import get_relevant_context, query_llm
from tests.conftest import requires_hf_token
from tests.metrics.llm_judge import llm_judge_score

DATASET_PATH = Path(__file__).parent / "fixtures" / "eval_dataset.json"
E2E_CASES = json.loads(DATASET_PATH.read_text(encoding="utf-8"))["e2e"]


@pytest.fixture(autouse=True)
def chroma_backend(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_BACKEND", "chroma")


@pytest.mark.integration
@pytest.mark.parametrize("case", E2E_CASES, ids=[case["id"] for case in E2E_CASES])
def test_e2e_llm_judge(case):
    requires_hf_token()

    context = get_relevant_context(case["query"])
    assert context, f"{case['id']}: retrieval returned no context"

    answer = query_llm(context, case["query"])
    assert answer, f"{case['id']}: generation returned empty response"

    score, reason = llm_judge_score(case["query"], context, answer, case["rubric"])
    assert score >= case["min_judge_score"], (
        f"{case['id']}: judge score={score} < {case['min_judge_score']} ({reason})"
    )


@pytest.mark.integration
def test_e2e_fastapi_query_endpoint():
    requires_hf_token()

    client = TestClient(app)
    payload = {"query": "What are the five great vows (Mahavrata) in Jainism?"}
    response = client.post("/query", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["response"]

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert "RAG Chatbot API" in body["message"]


def test_query_rejects_empty_input(client):
    response = client.post("/query", json={"query": "   "})
    assert response.status_code == 400
    assert response.json()["detail"] == "Query cannot be empty"


def test_query_rejects_overlong_input(client):
    response = client.post("/query", json={"query": "a" * 1001})
    assert response.status_code == 400
    assert response.json()["detail"] == "Query too long (max 1000 characters)"


@patch("main.query_llm", return_value="Mocked answer about Ahimsa and the Mahavratas.")
@patch("main.get_relevant_context", return_value="Ahimsa Mahavrata context")
def test_query_success_with_mocks(mock_context, mock_llm, client):
    response = client.post(
        "/query",
        json={"query": "What are the five great vows (Mahavrata) in Jainism?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["response"] == "Mocked answer about Ahimsa and the Mahavratas."
    mock_context.assert_called_once()
    mock_llm.assert_called_once()


@patch("main.get_relevant_context", return_value="")
def test_query_no_context_response(mock_context, client):
    response = client.post("/query", json={"query": "Unknown Jain topic?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "no_context"
    assert "don't have enough information" in body["response"].lower()

"""API tests with a fake model, so they run in a second without a GPU.

Run from the project folder:  python -m pytest tests
"""

import pytest
from fastapi.testclient import TestClient

import api.main


class FakePredictor:
    def predict(self, text: str) -> dict:
        return {
            "intent": "order_status",
            "entities": {"time": "2 ghante"},
            "valid": True,
            "latency_ms": 5,
        }


@pytest.fixture
def client():
    api.main.predictor = FakePredictor()
    with TestClient(api.main.app) as test_client:
        yield test_client
    api.main.predictor = None


def test_predict(client):
    response = client.post(
        "/predict", json={"text": "  order kahan hai, 2 ghante ho gaye  "}
    )
    assert response.status_code == 200
    assert response.json() == {
        "intent": "order_status",
        "entities": {"time": "2 ghante"},
        "valid": True,
        "latency_ms": 5,
    }


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "x" * 501}, {"text": 5}])
def test_rejects_bad_input(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_demo_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Hinglish Support Reader" in response.text


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline

import src.api as api


@pytest.fixture
def client(tmp_path, monkeypatch):
    dummy_path = tmp_path / "ticket_router_model.pkl"

    dummy_model = Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", DummyClassifier(strategy="most_frequent"))
    ])

    dummy_model.fit(
        [
            "payment failed",
            "vpn connection issue",
            "application crashing"
        ],
        [
            "Billing and Payments",
            "IT Support",
            "Technical Support"
        ]
    )

    joblib.dump(dummy_model, dummy_path)
    monkeypatch.setattr(api, "MODEL_PATH", dummy_path)

    with TestClient(api.app) as test_client:
        yield test_client


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["application"] == "TicketRouter"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_single_prediction(client):
    response = client.post(
        "/predict",
        json={
            "subject": "Application crashing",
            "description": "The application crashes when opening dashboard."
        }
    )
    assert response.status_code == 200
    assert "predicted_queue" in response.json()
    assert "confidence" in response.json()


def test_batch_prediction(client):
    response = client.post(
        "/predict/batch",
        json={
            "tickets": [
                {"subject": "Payment failed", "description": "Payment was deducted but failed."},
                {"subject": "VPN issue", "description": "Unable to connect to office VPN."}
            ]
        }
    )
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_invalid_ticket(client):
    response = client.post(
        "/predict",
        json={"subject": "", "description": "Application error"}
    )
    assert response.status_code == 422

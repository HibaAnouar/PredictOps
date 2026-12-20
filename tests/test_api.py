import pytest
from fastapi.testclient import TestClient

from api import main

OBSERVATION = {
    "product_type": "M",
    "air_temperature": 300.5,
    "process_temperature": 310.2,
    "rotational_speed": 1450,
    "torque": 48.5,
    "tool_wear": 185,
}


@pytest.fixture
def client(model_files, monkeypatch):
    """A test client whose app loads the tiny model instead of the real one."""
    monkeypatch.setattr(main, "MODEL_PATH", model_files[0])
    monkeypatch.setattr(main, "METADATA_PATH", model_files[1])
    with TestClient(main.app) as test_client:  # "with" triggers the startup code
        yield test_client


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model-info").json()["decision_threshold"] == 0.3


def test_predict_applies_the_threshold(client):
    response = client.post("/predict", json=OBSERVATION)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "risk_score",
        "decision_threshold",
        "failure_prediction",
        "recommendation",
        "model_version",
    }
    assert 0 <= body["risk_score"] <= 1
    assert body["failure_prediction"] == (body["risk_score"] >= 0.3)


def test_low_and_high_torque_get_different_recommendations(client):
    low = client.post("/predict", json={**OBSERVATION, "torque": 20}).json()
    high = client.post("/predict", json={**OBSERVATION, "torque": 75}).json()
    assert low["recommendation"] == "No inspection needed"
    assert high["recommendation"] == "Inspection recommended"


def test_batch_matches_single_predictions_in_order(client):
    rows = [{**OBSERVATION, "torque": torque} for torque in (20, 75, 48.5)]
    body = client.post("/predict-batch", json={"observations": rows}).json()
    singles = [client.post("/predict", json=row).json() for row in rows]
    assert body["count"] == 3
    assert body["flagged"] == sum(item["failure_prediction"] for item in singles)
    for batch_item, single in zip(body["predictions"], singles):
        assert batch_item["risk_score"] == pytest.approx(single["risk_score"])


@pytest.mark.parametrize(
    "change",
    [
        {"product_type": "X"},
        {"air_temperature": 27.0},  # Celsius by mistake
        {"torque": "high"},
        {"torque": -1},
        {"torque": None},
        {"TWF": 1},  # leakage column sent by a client
    ],
)
def test_invalid_input_is_rejected_with_the_field_name(client, change):
    response = client.post("/predict", json={**OBSERVATION, **change})
    assert response.status_code == 422
    assert next(iter(change)) in response.text


def test_missing_field_and_empty_batch_are_rejected(client):
    incomplete = {key: value for key, value in OBSERVATION.items() if key != "torque"}
    assert client.post("/predict", json=incomplete).status_code == 422
    assert client.post("/predict-batch", json={"observations": []}).status_code == 422


def test_missing_model_gives_a_clear_503(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "absent.joblib")
    with TestClient(main.app) as client:
        for response in (client.get("/health"), client.post("/predict", json=OBSERVATION)):
            assert response.status_code == 503
            assert "src.train" in response.json()["detail"]

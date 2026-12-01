from app.db import PredictionLog, SessionLocal

FEATURES = [0.5, -0.2, 1.1, 0.0, -0.7, 0.3, 0.8, -0.4]


def test_scoring_persists_row(client, auth_headers):
    r = client.post(
        "/customers/cust_test_001/churn-score",
        json={"features": FEATURES},
        headers=auth_headers,
    )
    assert r.status_code == 200
    pred_id = r.json()["prediction_id"]

    db = SessionLocal()
    try:
        row = db.query(PredictionLog).filter_by(id=pred_id).one()
        assert row.customer_id == "cust_test_001"
        assert row.model_version.startswith("lr-v1-")
        assert row.input_features == {"features": FEATURES}
    finally:
        db.close()


def test_batch_creates_n_rows(client, auth_headers):
    payload = {
        "items": [
            {"customer_id": "b1", "features": FEATURES},
            {"customer_id": "b2", "features": FEATURES},
            {"customer_id": "b3", "features": FEATURES},
        ]
    }
    r = client.post("/predictions/batch", json=payload, headers=auth_headers)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3
    assert all(0.0 <= x["churn_probability"] <= 1.0 for x in body["results"])


def test_risk_history_404_when_empty(client, auth_headers):
    r = client.get("/customers/never_seen/risk-history", headers=auth_headers)
    assert r.status_code == 404
    assert r.json()["detail"] == "no_history"


def test_risk_history_returns_descending(client, auth_headers):
    for _ in range(2):
        client.post(
            "/customers/cust_history/churn-score",
            json={"features": FEATURES},
            headers=auth_headers,
        )
    r = client.get("/customers/cust_history/risk-history", headers=auth_headers)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    timestamps = [h["created_at"] for h in body["history"]]
    assert timestamps == sorted(timestamps, reverse=True)


def test_invalid_features_returns_422(client, auth_headers):
    r = client.post(
        "/customers/c1/churn-score",
        json={"features": []},   # empty — violates min_length=1
        headers=auth_headers,
    )
    assert r.status_code == 422

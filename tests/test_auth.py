FEATURES = [0.5, -0.2, 1.1, 0.0, -0.7, 0.3, 0.8, -0.4]


def test_no_key_returns_401(client):
    r = client.post("/customers/c1/churn-score", json={"features": FEATURES})
    assert r.status_code == 401
    assert r.json()["detail"] == "invalid_api_key"


def test_wrong_key_returns_401(client):
    r = client.post(
        "/customers/c1/churn-score",
        json={"features": FEATURES},
        headers={"X-API-Key": "nope"},
    )
    assert r.status_code == 401


def test_correct_key_returns_200(client, auth_headers):
    r = client.post(
        "/customers/c1/churn-score",
        json={"features": FEATURES},
        headers=auth_headers,
    )
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["model_version"].startswith("lr-v1-")

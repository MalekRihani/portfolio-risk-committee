from fastapi.testclient import TestClient
from riskcommittee.api import app


def test_review_endpoint(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    r = TestClient(app).post("/review", json={"weights": {"AAA": 0.6, "BBB": 0.4}})
    assert r.status_code == 200
    body = r.json()
    assert "Portfolio risk review" in body["report"] and body["findings"]


def test_review_bad_ticker():
    prices = {"AAA": [100 + i for i in range(60)]}
    r = TestClient(app).post("/review", json={"weights": {"AAA": 0.5, "ZZZ": 0.5}, "prices": prices})
    assert r.status_code == 400

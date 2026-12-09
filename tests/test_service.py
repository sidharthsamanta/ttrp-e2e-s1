from fastapi.testclient import TestClient

from src import service


def test_health_and_exact_scores(monkeypatch):
    monkeypatch.setattr(service, "scores", lambda: {"a": 0.123456, "b": 0.987654})
    client = TestClient(service.app)
    assert client.get("/health").json() == {"ok": True}
    result = client.post("/score", json={"customers": ["b", "a"]})
    assert result.status_code == 200
    assert result.json()["scores"] == [
        {"Customer_ID": "b", "p_buy": 0.987654}, {"Customer_ID": "a", "p_buy": 0.123456}]
    missing = client.post("/score", json={"customers": ["z"]})
    assert missing.status_code == 404 and missing.json() == {"error": "Unknown customer: z"}
    assert client.post("/score", json={"customers": []}).status_code == 422

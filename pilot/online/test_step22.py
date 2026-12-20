"""Common link checks in test_step21's disposable development and evaluation rounds."""
from fastapi.testclient import TestClient
from test_api import main


def register(admin):
    def manage(action, limit=2):
        result = admin.post("/research/enrollment", headers={"X-Pilot-Action": "enrollment"},
                            json=dict(action=action, review_confirmed=action == "open", capacity=limit))
        assert result.status_code == 200, result.text
        return result.json()

    def player():
        return TestClient(main.app, base_url="https://testserver", headers={"Authorization": "Journey"})

    other = player()
    assert other.post("/research/enrollment", json={"action": "status"}).status_code == 401
    assert admin.post("/research/enrollment", json={"action": "open"}).status_code == 403
    assert admin.post("/research/enrollment", json={"action": "open"},
                      headers={"X-Pilot-Action": "enrollment"}).status_code == 422
    status = manage("status")
    assert not status["enabled"] and status["registrations"] == 0
    payload = dict(code=status["path"].split("=")[1], study_agreed=True, consent="timing-v2")
    assert other.post("/api/join", json=payload).json() == {"state": "paused"}
    assert not other.cookies
    review_headers = {"X-Pilot-Action": "enrollment"}
    assert status["checks"] == {} and status["checks_updated_at"] is None
    partial = dict(protocol=True, consent=True, storage=True, decision=False)

    def save(checks):
        response = admin.post("/research/enrollment", headers=review_headers,
                              json=dict(action="save_review", checks=checks))
        assert response.status_code == 200 and not response.json()["enabled"]
        assert response.json()["checks_updated_at"] and manage("status")["checks"] == checks

    save(partial)
    assert admin.post("/research/enrollment", headers=review_headers,
                      json=dict(action="open", review_confirmed=True)).status_code == 422
    assert admin.post("/research/enrollment", headers=review_headers,
                      json=dict(action="save_review", checks=dict(partial, decision="yes"))).status_code == 422
    save(dict(partial, decision=True))
    manage("open")
    save(partial)
    assert other.post("/api/join", json=payload).json() == {"state": "paused"}
    save(dict(partial, decision=True))
    manage("open")
    assert other.post("/api/join", json=dict(payload, code="wrong")).json() == {"state": "invalid"}
    assert other.post("/api/join", json=dict(payload, study_agreed=False)).json() == {"state": "open"}
    assert not other.cookies
    assert other.post("/api/join", json=dict(payload, training_opt_in=True)).status_code == 422
    assert other.post("/api/join", json=dict(payload, study_agreed="true")).status_code == 422
    assert admin.post("/api/join", json=payload).status_code == 403
    admin.headers["Authorization"] = "Journey"
    for browser in (admin, other):
        first = browser.post("/api/join", json=payload)
        assert first.json() == {"state": "check_cookie"}
        assert all(s in first.headers["set-cookie"].lower() for s in ("httponly", "secure", "samesite=strict"))
        assert browser.post("/api/join", json=payload).json() == {"state": "registered"}
        assert browser.post("/api/join", json=payload).json() == {"state": "registered"}
    assert admin.cookies[main.JOIN_COOKIE] != other.cookies[main.JOIN_COOKIE]
    order = admin.get("/api/ready").json()["order"]
    assert order != other.get("/api/ready").json()["order"]
    assert manage("status")["registrations"] == 2
    assert player().post("/api/join", json=payload).json() == {"state": "full"}
    assert manage("pause")["enabled"] is False
    assert other.post("/api/withdraw-study").status_code == 200
    assert manage("rotate")["path"] != status["path"]
    assert other.post("/api/join", json=payload).json() == {"state": "invalid"}
    assert admin.post("/api/join", json=dict(payload, study_agreed=False)).json() == {"state": "registered"}
    return order

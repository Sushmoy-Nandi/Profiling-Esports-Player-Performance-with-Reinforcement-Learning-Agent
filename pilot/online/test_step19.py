"""Exercise real pilot SQL and API inside test_step14's disposable transaction."""
from contextlib import nullcontext
import os
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from test_api import example, main, research


def exercise_ui(db):
    with db.conn.transaction(force_rollback=True), patch.object(main, "connect", return_value=nullcontext(db)), \
            patch.dict(os.environ, RESEARCH_PASSWORD="private-test-password-only", RESEARCH_DATABASE_URL="unused"):
        client = TestClient(main.app, base_url="https://testserver")
        client.post("/research/login", json={"password": os.environ["RESEARCH_PASSWORD"]})
        invite = dict(device_check=False, review_confirmed=True, ui_pilot=True)
        headers = {"X-Pilot-Action": "invite"}
        for invalid in (dict(invite, review_confirmed=False), dict(invite, device_check=True)):
            assert client.post("/research/invitations", headers=headers, json=invalid).status_code == 422
        links = [client.post("/research/invitations", headers=headers, json=invite).json() for _ in range(4)]
        assert {(i["ui_version"], i["order"]) for i in links} == {
            (arm, order) for arm in ("control", "journey") for order in "AB"}
        for role in ("pilot_writer", "pilot_trainer"):
            assert not db.execute("SELECT has_table_privilege(%s,'public.pilot_ui_sample','SELECT')",
                                  (role,)).fetchone()[0]
        assert db.execute("SELECT public.pilot_ui_response(token_hash,'progress-v1',0,NULL,NULL,NULL) "
                          "FROM public.pilot_invites WHERE study_group='development' LIMIT 1").fetchone() == (False,)
        link = links[0]
        client.headers["Authorization"] = "Bearer " + link["token"]
        digest = main.personal_hash(client.headers["Authorization"])
        assert db.execute("SELECT * FROM public.pilot_lookup(%s)", (digest,)).fetchone() is None
        ready = client.get("/api/ready").json()
        assert ready == client.get("/api/ready").json()
        assert ready == dict(ready=True, can_opt_in=False, order=link["order"],
                             ui_version=link["ui_version"], ui_pilot=True)
        def send(**data):
            return client.post("/api/ui-response", json=data).status_code

        assert send(completed=0) == send(permission="progress-v1", completed=5) == 422
        assert send(permission="progress-v1", completed=0, trials=[]) == 422
        assert send(permission="feedback-v1", outcome="stopped", rating=0) == 422
        for stage in (0, 2, 2, 1):
            assert send(permission="progress-v1", completed=stage) == 204
        assert send(permission="feedback-v1", outcome="stopped", rating=4) == 204
        assert db.execute("SELECT stage,stopped_rating FROM public.pilot_ui_responses").fetchall() == [(2, 4)]
        data = dict(example(link["order"]), consent="timing-v2", study_agreed=True)
        assert client.post("/api/session", json=data).status_code == 422
        data.update(ui_consent="ui-v1", progress_consent="progress-v1")
        for extra in (dict(training_opt_in=True), dict(ui_version="journey")):
            assert client.post("/api/session", json=dict(data, **extra)).status_code == 422
        report = client.post("/api/session", json=data).json()
        assert report["ui_version"] == link["ui_version"]
        assert client.post("/api/session", json=data).json() == report
        assert client.post("/api/session", json=dict(data, progress_consent=None)).status_code == 409
        assert send(permission="feedback-v1", outcome="finished", rating=2, longest=4) == 204
        data["receipt"] = str(uuid4())
        assert client.post("/api/session", json=data).status_code == 200
        assert db.execute("SELECT count(*) FROM public.pilot_training").fetchone()[0] == 70
        assert db.execute("SELECT count(*) FROM public.pilot_shadow").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM public.pilot_sessions WHERE disposition='test'").fetchone()[0] == 2
        result = db.execute("SELECT * FROM public.pilot_ui_sample")
        rows = [dict(zip([c.name for c in result.description], row)) for row in result.fetchall()]
        assert len(rows) == 4
        saved, = [r for r in rows if r["hits"]]
        assert saved["bias"] == 9.5 and saved["wrong"] == 10 and saved["omissions"] == 0
        assert saved["finished_round"] == 4 and saved["stopped_rating"] == 4
        assert abs(saved["break_seconds"] - .02) < .0001
        stats = research.ui_summary(rows)
        arm = int(link["ui_version"] == "journey")
        assert stats["counts"][arm] == [2, 1, 1, 1, 1, 1, 1]
        assert not any(m["passed"] for m in stats["metrics"])
        assert client.post("/api/withdraw-study").status_code == 200
        assert send(permission="progress-v1", completed=3) == 403
        assert not db.execute("SELECT * FROM public.pilot_ui_responses").fetchall()
        assert db.execute("SELECT count(*) FROM public.pilot_ui_sample").fetchone()[0] == 3

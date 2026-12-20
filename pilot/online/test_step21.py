"""Journey participant links through the real invitation, scoring and cohort APIs in test_step14."""
from contextlib import nullcontext
import os
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from test_api import example, main
from scripts.validate_adaptation import cohort


def exercise_journey(db, group, common=False):
    with db.conn.transaction(force_rollback=True), patch.object(main, "connect", return_value=nullcontext(db)), \
            patch.dict(os.environ, RESEARCH_PASSWORD="journey-sandbox-password", RESEARCH_DATABASE_URL="unused"):
        # All test requests share one outer transaction. Keep the submission timestamp after the freeze.
        db.execute("ALTER TABLE public.pilot_sessions ALTER COLUMN created_at SET DEFAULT clock_timestamp()")
        client = TestClient(main.app, base_url="https://testserver")
        client.post("/research/login", json={"password": os.environ["RESEARCH_PASSWORD"]})
        if os.environ.get("CI_POSTGRES"):
            db.execute("SET LOCAL ROLE pilot_writer")
        if common:
            from test_step22 import register
            order = register(client)
        else:
            response = client.post("/research/invitations", headers={"X-Pilot-Action": "invite"},
                                   json={"device_check": False, "review_confirmed": True})
            assert response.status_code == 200, response.text
            invitation = response.json()
            assert invitation["group"] == group and invitation["ui_version"] == "journey"
            client.headers["Authorization"] = "Bearer " + invitation["token"]
            order = invitation["order"]
        assert client.get("/api/ready").json() == dict(ready=True, order=order, can_opt_in=True,
                                                       ui_pilot=False, ui_version="journey")
        data = dict(example(order), consent="timing-v2", study_agreed=True)
        assert client.post("/api/session", json=dict(data, ui_consent="ui-v1")).status_code == 422
        assert client.post("/api/session", json=data).status_code == 200
        # A later, distinct play is the first one with training permission.
        data.update(receipt=str(uuid4()), training_opt_in=True, notice_language="bn")
        data["session"]["trials"][6]["key_ms"] += 1
        report = client.post("/api/session", json=data).json()
        assert report["notice_version"] == 1 and report["notice_language"] == "bn"
        assert client.post("/api/session", json=dict(data, notice_language="en")).status_code == 409
        assert report["ui_version"] == "journey" and "ui_consent" not in report
        assert client.post("/api/session", json=data).json() == report
        db.execute("RESET ROLE")
        rid, cutoff = None, db.execute("SELECT clock_timestamp()").fetchone()[0]
        if group == "evaluation":
            rid, cutoff = db.execute("SELECT round_id, frozen_at FROM public.pilot_validation "
                                     "WHERE decided_at IS NULL").fetchone()
        receipts = [str(r[1]) for r in cohort(db, group, cutoff, rid)]
        assert receipts.count(data["receipt"]) == 1
        assert db.execute("SELECT count(*) FROM public.pilot_training WHERE participant_id="
                          "(SELECT participant_id FROM public.pilot_sessions WHERE receipt=%s)",
                          (data["receipt"],)).fetchone() == (1,)
        visible = db.execute("SELECT 1 FROM public.pilot_dashboard WHERE receipt=%s", (data["receipt"],)).fetchone()
        assert bool(visible) == (group == "development")
        assert not db.execute("SELECT 1 FROM public.pilot_ui_sample").fetchone()
        with db.conn.transaction(force_rollback=True):
            db.execute("""UPDATE public.pilot_sessions SET report=report || '{"ui_version":"control"}'::jsonb
                          WHERE receipt=%s""", (data["receipt"],))
            assert not db.execute("SELECT 1 FROM public.pilot_training WHERE receipt=%s", (data["receipt"],)).fetchone()
        assert client.post("/api/withdraw").status_code == 200
        assert not db.execute("SELECT 1 FROM public.pilot_training WHERE receipt=%s", (data["receipt"],)).fetchone()
        assert not client.get("/api/ready").json()["can_opt_in"]
        assert client.post("/api/session", json=data).status_code == 422
        if common:
            assert client.post("/api/withdraw-study").status_code == 200
            assert main.JOIN_COOKIE not in client.cookies
            assert not db.execute("SELECT 1 FROM public.pilot_invites WHERE join_consent IS NOT NULL").fetchone()
            code = db.execute("""UPDATE public.pilot_enrollment SET enabled=true, capacity=150,
                                 minute_start=now(), minute_count=12 RETURNING code::text""").fetchone()[0]
            assert db.execute("SELECT public.pilot_join(%s,'new-browser',true)", (code,)).fetchone() == ("busy",)
            assert db.execute("SELECT registrations FROM public.pilot_enrollment").fetchone() == (2,)

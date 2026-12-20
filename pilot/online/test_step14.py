"""Exercise the staged FastAPI scorer and registry in a disposable PostgreSQL schema."""
from contextlib import nullcontext
from datetime import date, timedelta
import os
from pathlib import Path
from unittest.mock import patch
import sys

import psycopg
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path("build/online").resolve()))
from test_api import example, main
from test_step13 import Sandbox, check, connect
from test_step21 import exercise_journey
from retrain import advance, initialize, check_candidate
from esports_profiling.rl.adapt import apply_candidate
from esports_profiling.rl.telemetry import timing_features


def replay(db):
    initialize(db, main.config)
    week = date(2027, 1, 4)
    def run(n):
        if os.environ.get("CI_POSTGRES"):
            db.execute("SET LOCAL ROLE pilot_trainer")
        result = advance(db, main.config, week + timedelta(weeks=n))
        db.execute("RESET ROLE")
        return result

    def pointer():
        return db.execute("SELECT active_id,previous_id FROM public.active_model").fetchone()

    v1 = main.collection["served_model_id"]
    assert pointer() == (v1, None)
    for role in ("pilot_trainer", "pilot_writer", "pilot_reader"):
        for table in ("pilot_sessions", "pilot_invites", "active_model", "model_versions"):
            can_read, can_write = db.execute("""
                SELECT has_table_privilege(%s,%s,'SELECT'),has_any_column_privilege(%s,%s,'UPDATE')""",
                (role, db.name+"."+table, role, db.name+"."+table)).fetchone()
            if role == "pilot_writer" or role == "pilot_trainer" and table.startswith("pilot_"):
                assert not can_read
            assert can_write == (role == "pilot_trainer" and table == "active_model")
    exercise_journey(db, "development")
    exercise_journey(db, "development", common=True)
    db.populate(40, "development")
    frozen = run(0)
    assert frozen["reason"] == "candidate_frozen", frozen
    exercise_journey(db, "evaluation")
    exercise_journey(db, "evaluation", common=True)
    assert db.execute("SELECT * FROM public.pilot_assign_ui('blocked')").fetchone() is None
    assert run(0)["reason"] == "already_checked"
    assert run(1)["reason"] == "evaluation_size"
    db.populate(30, "evaluation")

    # Simulate a failure after changing the pointer but before the weekly transaction commits.
    with db.conn.transaction(force_rollback=True):
        assert run(2)["decision"] == "ACTIVATE"
        assert pointer() == (frozen["candidate_id"], v1)
    assert pointer() == (v1, None)
    decision = run(2)
    assert decision["decision"] == "ACTIVATE", decision
    assert run(2)["reason"] == "already_checked"
    assert pointer() == (frozen["candidate_id"], v1)
    artifact = db.execute("SELECT public.pilot_active()").fetchone()[0]
    assert artifact["model_id"] == frozen["candidate_id"]
    from test_step15 import exercise
    exercise(db, artifact, run)
    from test_step19 import exercise_ui
    exercise_ui(db)
    try:
        check_candidate(dict(artifact, model_id="edited"), main.config, main.model_hash)
    except ValueError:
        pass
    else:
        raise AssertionError("Corrupt artifact accepted")

    data = example()
    for t in data["session"]["trials"]:
        t.update(key=t["target"], key_ms=t["beat_ms"] + (60 if t["note"] % 4 == 0 else 0))
    base = main.score_session(data["session"], main.conditions, main.model)
    gains = [base["gains_pp"][k]["predicted"] for k in ("preview", "wide")]
    expected = apply_candidate(artifact, main.model_hash, 75, gains, True)
    with patch.dict(os.environ, PILOT_INVITE="test", DATABASE_URL="unused"), patch.object(
            main, "connect", return_value=nullcontext(db)):
        client = TestClient(main.app, headers={"Authorization": "Bearer test"})
        response = client.post("/api/session", json=data)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["served_model_id"] == artifact["model_id"]
        np.testing.assert_allclose([report["gains_pp"][k]["predicted"] for k in ("preview", "wide")], expected)
        saved = db.execute("SELECT report FROM public.pilot_sessions WHERE receipt=%s", (data["receipt"],)).fetchone()
        assert saved[0] == report
        db.execute("UPDATE public.active_model SET active_id=previous_id,previous_id=active_id")
        assert client.post("/api/session", json=data).json() == report
        data["session"]["trials"][6]["key_ms"] += 1
        assert client.post("/api/session", json=data).status_code == 409
        second = example()
        assert client.post("/api/session", json=second).json()["served_model_id"] == v1
        assert db.execute("SELECT report FROM public.pilot_sessions WHERE receipt=%s",
                          (data["receipt"],)).fetchone()[0] == saved[0]

    # Check SQL summaries against the training/serving features including misses and wrong keys.
    db.execute("""UPDATE public.pilot_sessions SET session_data=jsonb_set(
        jsonb_set(session_data,'{trials,0,key_ms}','null'),'{trials,1,key}','"right"')
        WHERE disposition='eligible'""")
    x = db.execute("SELECT features FROM public.pilot_training LIMIT 1").fetchone()[0]
    taps = np.where(np.arange(1, 101)%4 == 0, 60., 0.)
    taps[0] = np.nan
    np.testing.assert_allclose(x, timing_features(taps[None], (np.arange(100)==1)[None])[0])


if __name__ == "__main__":
    local = os.getenv("CI_POSTGRES")
    with psycopg.connect(local) if local else connect() as db:
        try:
            if local:
                db.execute("CREATE ROLE pilot_writer; CREATE ROLE pilot_reader; CREATE ROLE pilot_trainer")
                sandbox = Sandbox(db)
                with db.transaction(force_rollback=True):
                    sandbox.execute(Path("pilot/online/test_step11.sql").read_text(encoding="utf-8"))
                with psycopg.connect(local) as contender:
                    assert contender.execute("SELECT pg_try_advisory_xact_lock(230513)").fetchone()[0]
                    assert advance(sandbox, main.config, date(2027,1,4))["reason"] == "busy"
                check(sandbox)
            replay(Sandbox(db))
            print("Registry replay, rollback, serving parity and duplicate checks passed.")
        finally:
            db.rollback()

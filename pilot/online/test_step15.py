"""Additional savepoints inside test_step14's disposable, activated registry."""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
import numpy as np

from test_api import main, example

sys.path.insert(0, str(Path("scripts").resolve()))
from pilot_control import control


def exercise(db, artifact, run):
    current, v1 = artifact["model_id"], main.collection["served_model_id"]
    def state():
        return db.execute("SELECT active_id, paused, paired FROM public.pilot_monitor").fetchone()

    assert state() == (current, False, 0)
    assert db.execute("SELECT count(*) FROM public.pilot_members").fetchone()[0] == 70
    for role in ("pilot_writer","pilot_reader","pilot_trainer"):
        assert not db.execute("SELECT has_function_privilege(%s,'public.pilot_retire(text[],text)','EXECUTE')",
                              (role,)).fetchone()[0]
        assert not db.execute("SELECT has_table_privilege(%s,'public.pilot_shadow','SELECT')",
                              (role,)).fetchone()[0]
    with patch.object(main, "training_connection", return_value=nullcontext(db)):
        data = example()["session"]
        for t in data["trials"]:
            t.update(key=t["target"], key_ms=t["beat_ms"] + (60 if t["note"]%4 == 0 else 0))
        # A stale error from another generation cannot change the live pointer.
        report, shadow = main.serve(data, (-1, "broken", None, current, artifact), True)
        assert report["served_model_id"] == current and report["fallback_reason"] == "invalid_forecast"
        assert shadow is None and state() == (current, False, 0)
    with db.conn.transaction(force_rollback=True):
        args = main.collection, main.model_hash
        assert control(db, "rollback", current, *args) == (v1, True)
        assert control(db, "resume", v1, *args) == (v1, False)
        try:
            control(db, "rollback", current, *args)
        except ValueError:
            pass
        else:
            raise AssertionError("Stale rollback accepted")

    with db.conn.transaction(force_rollback=True):
        token = db.execute("""SELECT token_hash FROM public.pilot_members JOIN public.pilot_sessions USING(receipt)
                              JOIN public.pilot_invites USING(participant_id) LIMIT 1""").fetchone()[0]
        assert db.execute("SELECT public.pilot_withdraw(%s)", (token,)).fetchone()[0]
        assert state() == (v1, True, 0)
        assert db.execute("SELECT count(*) FROM public.pilot_members").fetchone()[0] == 69
        assert db.execute("SELECT count(*) FROM public.pilot_eligible").fetchone()[0] == 69
        assert db.execute("SELECT public.pilot_delete_study(%s)", (token,)).fetchone()[0]
        assert db.execute("SELECT count(*) FROM public.pilot_sessions").fetchone()[0] == 69
    with db.conn.transaction(force_rollback=True):
        db.execute("""UPDATE public.pilot_sessions SET created_at=now()-interval '91 days'
                      WHERE receipt=(SELECT receipt FROM public.pilot_members LIMIT 1)""")
        db.execute("SELECT public.expire_timing_sessions()")
        assert state() == (v1, True, 0)
        assert db.execute("SELECT count(*) FROM public.pilot_members").fetchone()[0] == 69

    with db.conn.transaction(force_rollback=True), patch.object(main, "connect", return_value=nullcontext(db)), \
            patch.object(main, "training_connection", return_value=nullcontext(db)):
        token = "p2_" + "x"*32
        auth = "Bearer " + token
        hashed = main.personal_hash(auth)
        order = db.execute("SELECT public.pilot_issue(%s,'development')", (hashed,)).fetchone()[0]
        data = dict(example(order), consent="timing-v2", study_agreed=True, training_opt_in=True)
        client = TestClient(main.app, headers={"Authorization": auth})
        for t in data["session"]["trials"]:
            t.update(key=t["target"], key_ms=t["beat_ms"] + (60 if t["note"]%4 == 0 else 0))
        if os.environ.get("CI_POSTGRES"):
            db.execute("SET LOCAL ROLE pilot_writer")
        report = client.post("/api/session", json=data).json()
        assert report["served_model_id"] == current and "shadow" not in report
        assert client.post("/api/session", json=data).json() == report
        db.execute("RESET ROLE")
        assert state() == (current, False, 1)
        previous = main.score_session(data["session"],main.conditions,main.model)
        pair = db.execute("SELECT preview::float8,wide::float8 FROM public.pilot_shadow").fetchone()
        np.testing.assert_allclose(pair,[previous["gains_pp"][k]["predicted"] for k in ("preview","wide")])
        assert client.post("/api/withdraw").status_code == 200
        assert state() == (current, False, 0)
        assert client.post("/api/withdraw-study").status_code == 200
        assert client.post("/api/session", json=data).status_code == 403

        db.execute("UPDATE public.model_versions SET artifact=artifact-'heads' WHERE model_id=%s", (current,))
        with patch.dict(os.environ, PILOT_INVITE="test", DATABASE_URL="unused"):
            response = client.post("/api/session", json=example(), headers={"Authorization":"Bearer test"})
        assert response.json()["served_model_id"] == v1 and response.json()["fallback_reason"] == "invalid_forecast"
        assert state() == (v1, True, 0)

    with db.conn.transaction(force_rollback=True):
        # The first disjoint batch ties the 1 pp boundary. The second loses by 2 pp.
        db.execute("""
        DO $$
        DECLARE token text; assigned text; epoch bigint; sample jsonb; result text;
        BEGIN
            SELECT generation INTO epoch FROM public.active_model;
            FOR n IN 1..40 LOOP
                token := gen_random_uuid()::text;
                assigned := public.pilot_issue(token,'development');
                sample := jsonb_build_object('absolute_error',CASE WHEN n<=20 THEN 1 ELSE 2 END,'observed',0);
                SELECT state INTO result FROM public.pilot_monitored_submit(token,gen_random_uuid(),
                  'timing-v2',true,token,jsonb_build_object('order',assigned),
                  jsonb_build_object('unreliable_frames',false,'ui_version','journey','gains_pp',
                    jsonb_build_object('preview',sample,'wide',sample)),epoch,ARRAY[0,0]::numeric[]);
                ASSERT result='eligible';
                IF n=20 OR n=39 THEN
                    ASSERT NOT (SELECT paused FROM public.active_model);
                    ASSERT (SELECT count(*) FROM public.pilot_shadow WHERE NOT consumed)=n-20;
                END IF;
            END LOOP;
        END $$""")
        assert state() == (v1, True, 0)
        assert db.execute("SELECT count(*) FROM public.pilot_events WHERE reason='batch'").fetchone()[0] == 2
        assert db.execute("SELECT alert->>'reason' FROM public.pilot_monitor").fetchone()[0] == "mae_regression"
        assert run(3)["reason"] == "promotion_paused"
    print("Consent, expiry, hidden pairs, paused promotion and two independent batches passed.")

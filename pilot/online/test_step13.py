"""Run manually from the repository root. Synthetic PostgreSQL test, always rolled back."""
import hashlib
from pathlib import Path
import sys
import tomllib
from uuid import uuid4

sys.path.insert(0, str(Path.cwd()))
from scripts.train_adaptation import connect
from scripts.validate_adaptation import cycle, WEIGHTS


class Sandbox:
    def __init__(self, conn):
        self.conn = conn
        self.name = "validation_test_" + uuid4().hex
        conn.execute("CREATE SCHEMA " + self.name)
        for script in ("schema", "reader", "step11", "step13", "step13", "model_registry", "monitor", "monitor",
                       "engagement", "engagement", "journey", "journey", "common", "common", "ethics", "ethics",
                       "showcase", "showcase"):
            sql = Path(f"pilot/online/{script}.sql").read_text(encoding="utf-8")
            self.execute(sql.replace("SCHEMA public", "SCHEMA "+self.name))

    def execute(self, query, params=None):
        return self.conn.execute(query.replace("public.", self.name+"."), params)

    def populate(self, count, group):
        # Send QA records only to the disposable schema. Force wall time within this test transaction.
        rows = self.execute("""
            SELECT public.pilot_assign(gen_random_uuid()::text,false) FROM generate_series(1,%s)
        """, (count,)).fetchall()
        assert len(rows) == count
        base_hash = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
        result = self.execute("""
            WITH log AS (
                SELECT jsonb_build_object('trials',jsonb_agg(jsonb_build_object(
                    'note',n,'target','left','key','left','valid',true,'block','standard',
                    'beat_ms',1000,'key_ms',CASE WHEN n %% 4=0 THEN 1060 ELSE 1000 END))) AS session_data
                FROM generate_series(1,100) n
            )
            INSERT INTO public.pilot_sessions
                (receipt, participant_id, created_at, consent, training_opt_in, trial_hash,
                 session_data, report, disposition)
            SELECT gen_random_uuid(), i.participant_id, clock_timestamp(), 'timing-v2', true, i.token_hash,
                   log.session_data, jsonb_build_object('order',i.block_order,'ui_version','journey',
                      'hit_pct',jsonb_build_object('standard',75,'preview',89,'wide',83,'retest',76),
                      'protocol_version','two-lane-v1','feature_version','timing-9-v1',
                      'base_model_hash',%s::text,'served_model_id','v1-100-timing'), 'eligible'
            FROM public.pilot_invites i CROSS JOIN log WHERE i.study_group=%s
            AND NOT EXISTS(SELECT 1 FROM public.pilot_sessions s WHERE s.participant_id=i.participant_id)
        """, (base_hash, group))
        assert result.rowcount == count


def check(db):
    config = tomllib.loads(Path("configs/rl.toml").read_text(encoding="utf-8"))
    def advance(passed=True):
        return cycle(db, config, tests=lambda _: passed)

    assert advance()["decision"] == "WAIT"
    db.populate(20, "development")
    assert advance()["pilot"]["retest_mae_pp"] == 1
    db.populate(20, "development")
    assert advance()["reason"] == "candidate_frozen"
    db.populate(29, "evaluation")
    before = advance()
    assert before["participants"] == 29 and "metrics" not in before
    assert db.execute("SELECT count(*) FROM public.pilot_dashboard").fetchone()[0] == 40
    db.populate(1, "evaluation")
    decision = advance()
    assert decision["decision"] == "ACTIVATE", decision
    assert db.execute("SELECT count(*) FROM public.pilot_dashboard").fetchone()[0] == 70
    assert advance()["new_development"] == 0
    db.populate(19, "development")
    assert advance()["new_development"] == 19
    db.populate(1, "development")
    assert advance()["reason"] == "candidate_frozen"
    assert advance()["participants"] == 0
    db.populate(30, "evaluation")
    assert advance(False)["failed"] == ["test_failure_or_timeout"]
    db.populate(20, "development")
    assert advance()["reason"] == "candidate_frozen"
    db.execute("""UPDATE public.pilot_invites SET withdrawn_at=clock_timestamp()
                  WHERE participant_id=(SELECT participant_id FROM public.pilot_invites
                  WHERE study_group='development' LIMIT 1)""")
    assert db.execute("""SELECT verdict FROM public.pilot_validation
                         ORDER BY round_id DESC LIMIT 1""").fetchone()[0]["failed"] == ["stale_snapshot"]
    assert db.execute("SELECT count(*) FROM public.pilot_validation WHERE decided_at IS NOT NULL").fetchone()[0] == 3


if __name__ == "__main__":
    with connect() as conn:
        try:
            check(Sandbox(conn))
            print("Three isolated rounds passed. Rolling back the disposable schema.")
        finally:
            conn.rollback()

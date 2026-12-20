"""Owner-only rollback or resume, pinned to the inspected serving version."""
import argparse
import hashlib
from pathlib import Path
import tomllib

from esports_profiling.rl.adapt import verify_version
from scripts.train_adaptation import connect


def control(db, action, expected, collection, base_hash):
    db.execute("SELECT pg_advisory_xact_lock(230511)")
    active, previous, paused = db.execute("""SELECT active_id,previous_id,paused
                                            FROM public.active_model FOR UPDATE""").fetchone()
    if active != expected:
        raise ValueError("Serving version changed. Inspect the dashboard again.")
    v1 = collection["served_model_id"]

    def check(version):
        if version and version != v1:
            artifact = db.execute("""SELECT artifact FROM public.model_versions
                WHERE model_id=%s AND disabled_reason IS NULL""", (version,)).fetchone()
            verify_version(artifact and artifact[0], version, collection, base_hash)

    if action == "rollback" and active != v1:
        bad = [active]
        try:
            check(previous)
        except (ValueError, KeyError, TypeError, ArithmeticError):
            bad.append(previous)
        db.execute("SELECT public.pilot_retire(%s,'operator_rollback')", (bad,))
    elif action == "resume" and paused:
        check(active)
        check(previous)
        db.execute("UPDATE public.active_model SET paused=false")
    else:
        raise ValueError("Already on V1 or promotion is not paused.")
    return db.execute("SELECT active_id, paused FROM public.active_model").fetchone()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["rollback", "resume"])
    parser.add_argument("--expect", required=True, help="Current active ID shown on the dashboard")
    args = parser.parse_args()
    config = tomllib.loads(Path("configs/rl.toml").read_text(encoding="utf-8"))
    base = hashlib.sha256(Path("build/online/weights.npz").read_bytes()).hexdigest()
    with connect() as db:
        model_id, paused = control(db, args.action, args.expect, config["collection"], base)
    print("Active", model_id, "Paused", paused)

"""Preview a validation round. The CLI always rolls back human runs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import numpy as np
from psycopg.types.json import Jsonb

from esports_profiling.rl.adapt import metrics
from esports_profiling.rl.validate_adaptation import digest, freeze, readiness, validate
from scripts.train_adaptation import connect, prepare, read_rows, run, synthetic_rows

WEIGHTS = Path(__file__).resolve().parents[1] / "weights.npz"
if not WEIGHTS.exists():
    WEIGHTS = Path("build/online/weights.npz")


def release_tests(config):
    for command in (["-m", "unittest", "discover", "-s", "tests"], ["pilot/online/test_api.py"]):
        try:
            subprocess.run([sys.executable, *command], check=True,
                           timeout=config["promotion"]["test_timeout_s"], stdout=sys.stderr)
        except (OSError, subprocess.SubprocessError):
            return False
    return True


def synthetic(config):
    # Change both the random streams and participant namespace before scoring.
    rows = synthetic_rows(config)
    development = prepare(rows, config, WEIGHTS)
    model, _ = run(rows, "synthetic", config, WEIGHTS, prepared=development)
    if model is None:
        return dict(decision="WAIT", reason="synthetic_development_size")
    base = model["base_model_hash"]
    frozen = freeze(model, development, config, base)
    unseen = synthetic_rows(config, 30, independent=True)
    evaluation = prepare(unseen, config, WEIGHTS)
    return validate(frozen, development[0], evaluation, list("AB"*15), config, base,
                    tests_passed=True, source="synthetic")


def cohort(db, group, cutoff, round_id=None):
    # No evaluation gains are read until both A/B quotas have been met.
    return db.execute("""
        SELECT e.participant_id, e.receipt, e.block_order, e.created_at, e.trial_hash,
               e.base_hash, e.served_id, e.issued_at, e.snapshot
        FROM public.pilot_training e
        WHERE e.study_group=%s AND e.created_at > clock_timestamp()-interval '90 days'
          AND ((%s::bigint IS NULL AND e.created_at<=%s)
            OR (e.validation_round=%s AND e.issued_at>%s AND e.created_at>%s))
        ORDER BY e.created_at, e.receipt
    """, (group, round_id, cutoff, round_id, cutoff, cutoff)).fetchall()


def fingerprint(members):
    return digest([[str(item) for item in row] for row in members])


def load_group(db, group, members, config):
    selected = read_rows(db, group, [r[1] for r in members])
    expected = {r[0]: r[2] for r in members}
    if len(expected) != len(members) or {r[0] for r in selected} != set(expected):
        raise ValueError("Cohort no longer eligible.")
    return selected, [expected[r[0]] for r in selected]


def track_members(db, rid, model_id, members):
    db.execute("""INSERT INTO public.pilot_members(round_id,model_id,receipt)
                  SELECT %s,%s,unnest(%s::uuid[])""", (rid, model_id, [m[1] for m in members]))


def open_round(db, config, cutoff, previous, active):
    members = cohort(db, "development", cutoff)
    n = len(members)
    minimum = config["adaptation"]["minimum_participants"]
    policy = config["promotion"]
    new = sum(row[3] > previous and row[7] > previous for row in members) if previous else n
    wait = dict(decision="WAIT", reason="development_size", participants=n,
                minimum=minimum, new_development=new, new_required=policy["new_development"] if previous else 0)
    if n < policy["pilot_minimum"] or (previous and new < policy["new_development"]):
        return wait
    rows, orders = load_group(db, "development", members, config)
    data = prepare(rows, config, WEIGHTS)
    if n < minimum:
        quality = db.execute("""SELECT sum(rejected_trials),
                                       count(*) FILTER (WHERE unusual_timing)
                                FROM public.pilot_training WHERE receipt=ANY(%s::uuid[])""",
                             ([r[1] for r in members],)).fetchone()
        wait["pilot"] = dict(v1=metrics(np.array(data[2]), np.array(data[3]), config["transfer"]["tie_pp"]),
                             order_a=orders.count("A"), order_b=orders.count("B"),
                             rejected_trials=quality[0], unusual_timing=quality[1],
                             outside_range=n-sum(data[4]), retest_mae_pp=float(np.mean(np.abs(data[5]))),
                             retest_shift_pp=float(np.mean(data[5])))
        return wait
    candidate, summary = run(rows, "human", config, WEIGHTS, prepared=data)
    if candidate is None:
        return dict(wait, reason=summary["reason"])
    if db.execute("""SELECT 1 FROM public.model_versions
                     WHERE model_id=%s AND disabled_reason IS NOT NULL""", (candidate["model_id"],)).fetchone():
        return dict(wait, reason="retired_candidate")
    frozen = freeze(candidate, data, config, candidate["base_model_hash"], active)
    frozen["config"] = config
    frozen["development_metrics"] = summary["metrics"]
    frozen["training_snapshot"] = fingerprint(members)
    db.execute("SELECT pg_advisory_xact_lock(230511)")
    db.execute("SELECT public.pilot_lock_inputs()")
    if fingerprint(cohort(db, "development", cutoff)) != frozen["training_snapshot"]:
        raise ValueError("Consent or data changed during fitting.")
    rid = db.execute("""INSERT INTO public.pilot_validation(cutoff,frozen,snapshot_hash)
                        VALUES (%s,%s,%s) RETURNING round_id""",
                     (cutoff, Jsonb(frozen), digest(frozen))).fetchone()[0]
    track_members(db, rid, candidate["model_id"], members)
    return dict(decision="WAIT", reason="candidate_frozen", round_id=rid, development=n,
                candidate_id=candidate["model_id"], minimum=max(policy["minimum_evaluation"], policy["powered_minimum"]))


def finish_round(db, record, config, tests, active):
    rid, cutoff, frozen_at, frozen, signature = record
    base = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if frozen["active"] != active:
        return dict(decision="KEEP", failed=["active_model_changed"])
    members = cohort(db, "development", cutoff)
    if (digest(frozen) != signature or digest(config) != frozen["config_hash"]
            or base != frozen["base_hash"] or fingerprint(members) != frozen["training_snapshot"]):
        return dict(decision="KEEP", failed=["stale_snapshot"])
    available = cohort(db, "evaluation", frozen_at, rid)
    # Select the earliest sufficient prefix, independently of polling frequency or outcomes.
    orders = []
    for entry in available:
        orders.append(entry[2])
        if not readiness(orders, config):
            break
    waiting = readiness(orders, config)
    if waiting:
        return waiting
    selected = available[:len(orders)]
    if tests(config) is not True:
        return dict(decision="KEEP", failed=["test_failure_or_timeout"])
    rows, orders = load_group(db, "evaluation", selected, config)
    data = prepare(rows, config, WEIGHTS)
    v1 = config["collection"]["served_model_id"]
    served = {pid: active["model_id"] if active and ok else v1 for pid, ok in zip(data[0], data[4])}
    if any(r[5] != base or r[6] != served[r[0]] for r in selected):
        return dict(decision="KEEP", failed=["active_model_changed"])
    result = validate(frozen, [r[0] for r in members], data, orders, config, base,
                      tests_passed=True, source="human")
    # Final short lock excludes concurrent withdrawals, edits, or deletion while committing.
    db.execute("SELECT public.pilot_lock_inputs()")
    if (fingerprint(cohort(db, "development", cutoff)) != frozen["training_snapshot"]
            or cohort(db, "evaluation", frozen_at, rid)[:len(orders)] != selected
            or hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != base):
        return dict(decision="KEEP", failed=["eligibility_changed"])
    track_members(db, rid, frozen["candidate"]["model_id"], selected)
    result["cohort_hash"] = fingerprint(selected)
    return result


def cycle(db, config, tests=release_tests, *, active=None):
    db.execute("SET LOCAL TIME ZONE 'UTC'")
    db.execute("SET LOCAL lock_timeout='5s'")
    db.execute("SET LOCAL statement_timeout='30s'")
    db.execute("SELECT pg_advisory_xact_lock(230513)")
    pending = db.execute("""SELECT round_id,cutoff,frozen_at,frozen,snapshot_hash
                            FROM public.pilot_validation WHERE decided_at IS NULL FOR UPDATE""").fetchone()
    if pending is None:
        cutoff, previous = db.execute("SELECT clock_timestamp(),max(decided_at) FROM public.pilot_validation").fetchone()
        return open_round(db, config, cutoff, previous, active)
    try:
        result = finish_round(db, pending, config, tests, active)
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, TimeoutError):
        result = dict(decision="KEEP", failed=["integrity"])
    result["round_id"] = pending[0]
    if result["decision"] != "WAIT":
        db.execute("""UPDATE public.pilot_validation SET verdict=%s, decided_at=clock_timestamp()
                      WHERE round_id=%s AND decided_at IS NULL""", (Jsonb(result), pending[0]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "human"], required=True)
    source = parser.parse_args().source
    config = tomllib.loads(Path("configs/rl.toml").read_text(encoding="utf-8"))
    if source == "synthetic":
        result = synthetic(config)
    else:
        with connect() as db, db.transaction(force_rollback=True):
            active = db.execute("SELECT public.pilot_active()").fetchone()[0]
            result = cycle(db, config, active=active)
            result["dry_run"] = True
    output = json.dumps(result, indent=2, allow_nan=False)
    directory = Path("build/adaptation") / source
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "validation.json").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

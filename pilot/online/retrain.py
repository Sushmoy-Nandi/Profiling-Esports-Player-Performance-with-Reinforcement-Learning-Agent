"""One weekly transaction. Only a tested bundle can commit a new serving version."""
import hashlib
import json
import os
from pathlib import Path

import certifi
import numpy as np
import psycopg
from psycopg.types.json import Jsonb

from esports_profiling.rl.adapt import apply_candidate, verify_version
from esports_profiling.rl.pilot_report import baseline_forecast, load_weights, score_session
from esports_profiling.rl.telemetry import TIMING_FEATURES
from esports_profiling.rl.validate_adaptation import digest
from scripts.validate_adaptation import cycle, WEIGHTS

ROOT = Path(__file__).resolve().parent


def initialize(db, config):
    """Owner bootstrap. Never reset an existing active pointer."""
    base = config["collection"]["served_model_id"]
    db.execute("""INSERT INTO public.model_versions
        (model_id,base_hash,feature_schema,config_hash,cutoff,metrics)
        VALUES (%s,%s,%s,%s,clock_timestamp(),'{}') ON CONFLICT DO NOTHING""",
        (base, hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(), Jsonb(list(TIMING_FEATURES)), digest(config)))
    db.execute("INSERT INTO public.active_model(active_id) VALUES (%s) ON CONFLICT DO NOTHING", (base,))


def verified_release():
    # The workflow writes this manifest only after the synthetic and database tests pass.
    manifest = ROOT / "verified.json"
    if not manifest.is_file():
        return False
    files = json.loads(manifest.read_text())
    return ({"main.py", "retrain.py", "scripts/validate_adaptation.py", "weights.npz", "rl.toml",
             "index.html", "arcade.html", "research.html", "login.html",
             "research-information.html", "privacy.html", "consent.html"} <= files.keys()
            and all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum
                    for name, checksum in files.items()))


def check_candidate(candidate, config, base_hash):
    """Replay a supported synthetic session through the same scorer used on upload."""
    saved = json.loads(json.dumps(candidate, allow_nan=False))
    verify_version(saved, candidate["model_id"], config["collection"], base_hash)
    model = load_weights(WEIGHTS)
    conditions = config["pilot"]["conditions"]
    taps = np.where(np.arange(1, 101) % 4 == 0, 60., 0.)
    _, v1, hit, ok = baseline_forecast(taps[None], np.zeros((1, 100), bool), conditions, model)
    expected = apply_candidate(candidate, base_hash, hit, v1, ok)
    trials = [dict(valid=True, block="practice")] * 6
    for block in ("standard", "preview", "wide", "retest"):
        preview, window = conditions.get(block, conditions["standard"])
        trials.extend(dict(block=block, valid=True, note=n, preview_ms=preview, window_ms=window,
                           target="left", displayed_lane="left", key="left", max_frame_ms=16,
                           beat_ms=900, cue_ms=900-preview, key_ms=900+offset)
                      for n, offset in enumerate(taps, 1))
    report = score_session(dict(order="A", frame_ms=16, trials=trials), conditions, model,
                           candidate=saved, base_model_hash=base_hash)
    actual = [report["gains_pp"][name]["predicted"] for name in ("preview", "wide")]
    if (not ok or report["served_model_id"] != saved["model_id"] or not np.isfinite(actual).all()
            or not np.allclose(actual, expected, rtol=0, atol=1e-9)):
        raise ValueError("Serving prediction mismatch.")


def advance(db, config, week):
    """The caller owns the transaction. The week key comes from PostgreSQL UTC time."""
    if not db.execute("SELECT pg_try_advisory_xact_lock(230513)").fetchone()[0]:
        return dict(decision="SKIP", reason="busy")
    if db.execute("SELECT 1 FROM public.training_runs WHERE week_start=%s", (week,)).fetchone():
        return dict(decision="SKIP", reason="already_checked")
    db.execute("SET LOCAL lock_timeout='5s'")
    db.execute("SELECT pg_advisory_xact_lock(230511)")
    current, active, base, paused = db.execute("""SELECT active_id, artifact, base_hash, paused
        FROM public.active_model a JOIN public.model_versions ON model_id=active_id
        FOR UPDATE OF a""").fetchone()
    if base != hashlib.sha256(WEIGHTS.read_bytes()).hexdigest():
        raise ValueError("Different base weights require a new release.")
    def serving_test(settings):
        frozen = db.execute("""SELECT frozen FROM public.pilot_validation
                               WHERE decided_at IS NULL""").fetchone()[0]
        check_candidate(frozen["candidate"], settings, base)
        return True

    if paused:
        result = dict(decision="WAIT", reason="promotion_paused")
    else:
        result = cycle(db, config, tests=serving_test, active=active)
    if result.get("reason") == "candidate_frozen" or result["decision"] == "ACTIVATE":
        cutoff, frozen = db.execute("""SELECT cutoff, frozen FROM public.pilot_validation
                                       WHERE round_id=%s""", (result["round_id"],)).fetchone()
        candidate = frozen["candidate"]
        if result["decision"] == "WAIT":
            check_candidate(candidate, config, base)
        else:
            if result["active_id"] != current or candidate["model_id"] != result["candidate_id"]:
                raise ValueError("Stale promotion.")
            db.execute("""INSERT INTO public.model_versions
                (model_id,artifact,base_hash,feature_schema,config_hash,cutoff,metrics)
                VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                (candidate["model_id"], Jsonb(candidate), base, Jsonb(candidate["features"]),
                 digest(config), cutoff, Jsonb(result["metrics"])))
            changed = db.execute("""UPDATE public.active_model SET previous_id=active_id, active_id=%s
                WHERE active_id=%s AND EXISTS (SELECT 1 FROM public.model_versions
                WHERE model_id=%s AND artifact=%s AND base_hash=%s AND config_hash=%s)""",
                (candidate["model_id"], current, candidate["model_id"], Jsonb(candidate), base, digest(config)))
            if changed.rowcount != 1:
                raise ValueError("Registry update conflict.")
    json.dumps(result, allow_nan=False)
    db.execute("INSERT INTO public.training_runs(week_start,result) VALUES (%s,%s)", (week, Jsonb(result)))
    return result


def training_connection():
    return psycopg.connect(os.environ["TRAINING_DATABASE_URL"].strip(), connect_timeout=8,
                           sslmode="verify-full", sslrootcert=certifi.where(), prepare_threshold=None)


def scheduled(config):
    dry_run = os.getenv("AUTO_PROMOTE") != "true"
    if not dry_run and not verified_release():
        raise ValueError("Untested bundle.")
    with training_connection() as db:
        with db.transaction(force_rollback=dry_run):
            week = db.execute("SELECT date_trunc('week',now() AT TIME ZONE 'UTC')::date").fetchone()[0]
            result = advance(db, config, week)
            return dict(result, dry_run=dry_run, week_start=week.isoformat())

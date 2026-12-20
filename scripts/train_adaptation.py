"""Run a development comparison locally. Never publish or activate a model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tomllib

import numpy as np

from esports_profiling.rl.adapt import develop
from esports_profiling.rl.pilot_report import forecast_features, load_weights
from esports_profiling.rl.telemetry import timing_features


def connect():
    import certifi
    import psycopg

    url = os.getenv("ADAPTATION_DATABASE_URL")
    if not url and Path(".env.local").is_file():
        for line in Path(".env.local").read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("DATABASE_URL="):
                url = line.partition("=")[2].strip().strip("'\"")
                break
    if not url:
        raise SystemExit("Configure ADAPTATION_DATABASE_URL or the local Neon .env.local file.")
    return psycopg.connect(url, sslmode="verify-full", sslrootcert=certifi.where(),
                            connect_timeout=10, prepare_threshold=None)


def read_rows(conn, group="development", receipts=None):
    """Scope evaluation reads to an already selected, frozen cohort."""
    if group not in ("development", "evaluation") or (group == "evaluation" and not receipts):
        raise ValueError("Missing cohort selection.")
    return conn.execute("""
            SELECT e.participant_id, e.scores, e.protocol, e.feature_version, e.features
            FROM public.pilot_training e
            WHERE e.study_group=%s AND (%s::uuid[] IS NULL OR e.receipt=ANY(%s::uuid[]))
            ORDER BY e.participant_id
        """, (group, receipts, receipts)).fetchall()


def human_rows():
    with connect() as conn:
        conn.read_only = True
        return read_rows(conn)


def synthetic_rows(config, size=60, *, independent=False):
    """Smoke test with new simulated fixed-rule players, independent of any study records."""
    from esports_profiling.rl.agent import rule
    from esports_profiling.rl.pilot import environment
    from esports_profiling.rl.rollouts import play

    seed = config["adaptation"]["seed"] + int(independent)
    rng = np.random.default_rng(seed)
    versions = config["collection"]
    rows = []
    for i in range(size):
        profile = (i, rng.uniform(.58, .93), rng.uniform(12, 55))
        scores = {}
        for j, block in enumerate(("standard", "preview", "wide", "retest")):
            preview, window = config["pilot"]["conditions"].get(block, (120, 50))
            env = environment(profile, (preview, window), [seed, i, j])
            wrong, taps = play(env, rule, 1, 100)
            missing = (taps > 250) | (taps < -preview) | np.isnan(taps)
            scores[block] = int(np.sum(~wrong & ~missing & (np.abs(taps) <= window)))
            if block == "standard":
                baseline = timing_features(np.where(missing, np.nan, taps), wrong & ~missing)[0].tolist()
        prefix = "holdout" if independent else "sim"
        rows.append((f"{prefix}-{i}", scores, versions["protocol_version"], versions["feature_version"], baseline))
    return rows


def prepare(rows, config, weights_path):
    model = load_weights(weights_path)
    ids, hits, forecasts, supported, targets, retest = [], [], [], [], [], []
    collection = config["collection"]
    for pid, scores, protocol, feature_version, baseline in rows:
        if (protocol != collection["protocol_version"] or feature_version != collection["feature_version"]
                or baseline is None or len(baseline) != 9):
            raise ValueError("Incompatible pilot data.")
        _, v1, hit, ok = forecast_features(np.asarray([baseline], dtype=float),
                                          config["pilot"]["conditions"], model)
        if not np.isclose(hit, scores["standard"]) or not 0 <= scores["retest"] <= 100:
            raise ValueError("Invalid baseline or retest score.")
        ids.append(pid)
        hits.append(hit)
        forecasts.append(v1)
        supported.append(ok)
        targets.append([scores[k] - hit for k in ("preview", "wide")])
        retest.append(scores["retest"] - hit)
    return ids, hits, forecasts, targets, supported, retest


def run(rows, source, config, weights_path, *, prepared=None):
    minimum = config["adaptation"]["minimum_participants"]
    summary = dict(source=source, participants=len(rows), minimum=minimum, status="WAIT")
    if len(rows) < minimum:
        return None, summary
    base_hash = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    ids, hits, forecasts, targets, supported, retest = prepared or prepare(rows, config, weights_path)
    if sum(supported) < 2 * config["adaptation"]["folds"]:
        summary.update(reason="Too few supported profiles", fallback_count=len(rows)-sum(supported))
        return None, summary
    artifact, results = develop(ids, hits, forecasts, targets, supported, config, base_hash, source)
    summary.update(results, status="DEVELOPMENT_ONLY", model_id=artifact["model_id"],
                   retest_mean_change_pp=float(np.mean(retest)),
                   retest_mean_absolute_change_pp=float(np.mean(np.abs(retest))))
    return artifact, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "human"], required=True)
    source = parser.parse_args().source
    config = tomllib.loads(Path("configs/rl.toml").read_text(encoding="utf-8"))
    rows = human_rows() if source == "human" else synthetic_rows(config)
    artifact, summary = run(rows, source, config, Path("build/online/weights.npz"))
    directory = Path("build/adaptation") / source
    directory.mkdir(parents=True, exist_ok=True)
    if artifact:
        path = directory / (artifact["model_id"] + ".json")
        path.write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf-8")
    output = json.dumps(summary, indent=2, allow_nan=False)
    (directory / "summary.json").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

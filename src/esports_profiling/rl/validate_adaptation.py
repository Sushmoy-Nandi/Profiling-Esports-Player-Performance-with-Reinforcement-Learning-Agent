"""Step 13. Compare two frozen forecasts against paired, unseen outcomes in pp."""
import hashlib
import json

import numpy as np

from .adapt import apply_candidate, metrics


def digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def readiness(orders, config):
    rule = config["promotion"]
    if any(order not in ("A", "B") for order in orders):
        raise ValueError("Invalid block order.")
    counts = {letter: list(orders).count(letter) for letter in "AB"}
    minimum = max(rule["minimum_evaluation"], rule["powered_minimum"])
    if minimum < 1 or rule["minimum_per_order"] < 1:
        raise ValueError("Invalid cohort minimum.")
    if len(orders) < minimum or min(counts.values()) < rule["minimum_per_order"]:
        return dict(decision="WAIT", reason="evaluation_size", participants=len(orders),
                    minimum=minimum, orders=counts, minimum_per_order=rule["minimum_per_order"])
    return None


def paired_interval(deltas, config):
    """Each draw resamples whole participants, keeping both interventions together."""
    transfer = config["transfer"]
    confidence = config["promotion"]["confidence"]
    draws = transfer["bootstrap_draws"]
    if not 0 < confidence < 1 or draws < 2:
        raise ValueError("Invalid bootstrap settings.")
    rng = np.random.default_rng(transfer["seed"])
    means = rng.choice(deltas, size=(draws, len(deltas))).mean(axis=1)
    tail = (1 - confidence) / 2
    return np.quantile(means, [tail, 1-tail]).tolist()


def decide(observed, predictions, orders, config):
    """Statistical verdict only. The caller must also verify cohort and release integrity."""
    waiting = readiness(orders, config)
    if waiting:
        return waiting
    rule = config["promotion"]
    actual = np.asarray(observed, dtype=float)
    names = ("v1", "active", "hit_only", "candidate")
    pred = {key: np.asarray(predictions[key], dtype=float) for key in names}
    for matrix in [actual, *pred.values()]:
        if (matrix.shape != (len(orders), 2) or not np.isfinite(matrix).all()
                or (np.abs(matrix) > 100 + 1e-9).any()):
            raise ValueError("Missing, non-finite or impossible gains.")

    def measures(mask):
        return {k: metrics(p[mask], actual[mask], config["transfer"]["tie_pp"]) for k, p in pred.items()}

    overall = measures(slice(None))
    by_order = {k: measures(np.asarray(orders) == k) for k in "AB"}
    delta = (np.abs(pred["active"]-actual) - np.abs(pred["candidate"]-actual)).mean(axis=1)
    interval = paired_interval(delta, config)
    improvement = float(delta.mean())
    old, new = overall["active"], overall["candidate"]
    eps = 1e-10
    checks = {
        "mae_improvement": improvement + eps >= rule["min_mae_improvement_pp"],
        "positive_lower_bound": interval[0] > eps,
        "rmse": new["rmse_pp"] <= old["rmse_pp"] + eps,
        "agreement": new["agreement_pct"] + eps >= old["agreement_pct"],
        "regret": new["regret_pp"] <= old["regret_pp"] + eps,
        "v1": new["mae_pp"] <= overall["v1"]["mae_pp"] + eps,
        "hit_only": new["mae_pp"] <= overall["hit_only"]["mae_pp"] + eps,
    }
    for key in ("preview_mae_pp", "wide_mae_pp"):
        checks[key] = new[key] <= old[key] + rule["max_condition_loss_pp"] + eps
    for order, result in by_order.items():
        loss = result["candidate"]["mae_pp"] - result["active"]["mae_pp"]
        checks["order_" + order] = loss <= rule["max_order_loss_pp"] + eps
    failed = [k for k, passed in checks.items() if not passed]
    verdict = dict(decision="KEEP" if failed else "ACTIVATE", failed=failed, participants=len(orders),
                   orders={k: list(orders).count(k) for k in "AB"}, mae_improvement_pp=improvement,
                   interval_pp=interval, confidence=rule["confidence"], draws=config["transfer"]["bootstrap_draws"],
                   metrics=overall, by_order=by_order, checks=checks)
    json.dumps(verdict, allow_nan=False)
    return verdict


def freeze(candidate, development, config, base_hash, active=None):
    """Freeze both the residual model and the hit-only control before evaluation."""
    ids, hits, _, targets, _, _ = development
    if len(set(ids)) != len(ids) or len(ids) < config["adaptation"]["minimum_participants"]:
        raise ValueError("Invalid development cohort.")
    design = np.column_stack((np.ones(len(ids)), hits))
    coef = np.linalg.lstsq(design, targets, rcond=None)[0]
    for model in [candidate, active] if active is not None else [candidate]:
        if (model["protocol_version"] != config["collection"]["protocol_version"]
                or model["feature_version"] != config["collection"]["feature_version"]
                or model["base_model_id"] != config["collection"]["served_model_id"]
                or model["source"] != candidate["source"]):
            raise ValueError("Incompatible frozen model.")
        apply_candidate(model, base_hash, 50., [0., 0.], True)
    frozen = dict(candidate=candidate, active=active, hit_only_coef=coef.tolist(),
                  config_hash=digest(config), base_hash=base_hash,
                  development_hash=digest(sorted(map(str, ids))))
    # JSON round trip also breaks references to mutable training data.
    return json.loads(json.dumps(frozen, allow_nan=False))


def validate(frozen, development_ids, evaluation, orders, config, base_hash, *, tests_passed, source):
    ids, hits, v1, observed, supported, _ = evaluation
    if tests_passed is not True:
        return dict(decision="KEEP", failed=["tests"])
    if (source not in ("human", "synthetic") or frozen["candidate"]["source"] != source
            or frozen["base_hash"] != base_hash or frozen["config_hash"] != digest(config)
            or frozen["development_hash"] != digest(sorted(map(str, development_ids)))):
        raise ValueError("Frozen inputs changed.")
    if (len(set(ids)) != len(ids) or set(ids).intersection(development_ids)
            or any(len(field) != len(orders) for field in (ids, hits, v1, observed, supported))):
        raise ValueError("Overlapping, duplicate or misaligned participants.")
    waiting = readiness(orders, config)
    if waiting:
        return waiting

    def predict(model):
        if model is None:
            return np.asarray(v1)
        return np.array([apply_candidate(model, base_hash, hit, base, ok)
                         for hit, base, ok in zip(hits, v1, supported)])

    hits = np.asarray(hits, dtype=float)
    design = np.column_stack((np.ones(len(ids)), hits))
    control = design @ np.asarray(frozen["hit_only_coef"])
    predictions = dict(v1=v1, active=predict(frozen["active"]), candidate=predict(frozen["candidate"]),
                       hit_only=np.clip(control, -hits[:, None], 100-hits[:, None]))
    result = decide(observed, predictions, orders, config)
    result.update(candidate_id=frozen["candidate"]["model_id"], fallback_count=int(len(ids)-sum(supported)),
                  active_id=(frozen["active"] or {}).get("model_id", config["collection"]["served_model_id"]),
                  version=config["promotion"]["version"], config_hash=frozen["config_hash"], source=source)
    if source == "synthetic":
        result["would_decide"], result["decision"] = result["decision"], "DRY_RUN"
    return result

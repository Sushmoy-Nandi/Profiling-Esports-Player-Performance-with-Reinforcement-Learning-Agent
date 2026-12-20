"""Offline development of two residual regressions on frozen V1 forecasts."""

import hashlib
import json

import numpy as np

from .telemetry import TIMING_FEATURES

TARGETS = ["preview", "wide"]
FEATURES = ["v1_gain_pp", "baseline_hit_pct"]
SCHEMA = "timing-residual-ridge-v1"


def _fit(x, residual, alpha):
    """Standardize within this fit only. Leave the intercept unpenalized."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1
    z = (x - mean) / scale
    intercept = residual.mean()
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(2), z.T @ (residual - intercept))
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=coef.tolist(),
                intercept=float(intercept), alpha=float(alpha))


def _correct(head, x):
    params = np.array([head[k] for k in ("mean", "scale", "coef")], dtype=float)
    intercept = float(head["intercept"])
    if (params.shape != (3, 2) or not np.isfinite(params).all()
            or not np.isfinite(intercept) or (params[1] <= 0).any()):
        raise ValueError("Invalid adaptation coefficients.")
    mean, scale, coef = params
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        gain = x[:, 0] + intercept + ((x - mean) / scale) @ coef
    if not np.isfinite(gain).all():
        raise ValueError("Non-finite gain.")
    return np.clip(gain, -x[:, 1], 100 - x[:, 1])


def version_id(artifact):
    fields = {k: v for k, v in artifact.items() if k != "model_id"}
    checksum = hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return f"v2-{fields['source']}-{checksum[:16]}"


def verify_version(candidate, expected, collection, base_hash):
    if (not isinstance(candidate, dict) or candidate["source"] != "human"
            or expected != candidate["model_id"] or expected != version_id(candidate)
            or candidate["base_model_id"] != collection["served_model_id"]
            or any(candidate[k] != collection[k] for k in ("protocol_version","feature_version"))):
        raise ValueError("Incompatible model version.")
    # Check both heads even when a particular baseline is out of range.
    apply_candidate(candidate, base_hash, 50., [0., 0.], True)


def apply_candidate(candidate, base_model_hash, hit_pct, v1, supported):
    """Apply a serialized candidate to one participant without modifying their profile."""
    if (not base_model_hash or candidate["base_model_hash"] != base_model_hash
            or candidate["schema"] != SCHEMA or candidate["features"] != FEATURES
            or candidate["base_features"] != list(TIMING_FEATURES)
            or candidate["targets"] != TARGETS):
        raise ValueError("Incompatible base weights or feature schema.")
    v1 = np.asarray(v1, dtype=float)
    if v1.shape != (2,) or not np.isfinite(v1).all() or not 0 <= hit_pct <= 100:
        raise ValueError("Invalid baseline forecast.")
    if not supported:
        return v1.copy()
    return np.array([_correct(candidate["heads"][name], np.array([[gain, hit_pct]]))[0]
                     for name, gain in zip(TARGETS, v1)])


def _folds(indices, n, seed):
    for valid in np.array_split(np.random.default_rng(seed).permutation(indices), n):
        yield np.setdiff1d(indices, valid), valid


def _select(x, residual, indices, settings):
    """Tune each head by absolute gain error on inner validation participants."""
    losses = []
    for alpha in settings["ridge_alphas"]:
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Ridge penalties must be positive.")
        errors = []
        for train, valid in _folds(indices, settings["folds"], settings["seed"]):
            head = _fit(x[train], residual[train], alpha)
            errors.extend(abs(_correct(head, x[valid]) - (x[valid, 0] + residual[valid])))
        losses.append((np.mean(errors), alpha))
    return _fit(x[indices], residual[indices], min(losses)[1])


def comparison(predicted, actual, tie_pp):
    """Three-way agreement and expected gain lost under a fair draw on predicted ties."""
    def winner(gap):
        gap = gap.round(10)  # Subtracting hit rates can nudge an exact tie over the cutoff.
        return np.select([gap > tie_pp, gap < -tie_pp], ["preview", "wide"], default="tie")

    delta = actual[:, 0] - actual[:, 1]
    best = winner(delta)
    pick = winner(predicted[:, 0] - predicted[:, 1])
    regret = np.where(pick == "tie", abs(delta) / 2,
                      np.where(pick == "preview", np.maximum(-delta, 0), np.maximum(delta, 0)))
    return best, pick, regret


def metrics(prediction, observed, tie_pp):
    error = prediction - observed
    best, pick, regret = comparison(prediction, observed, tie_pp)
    return dict(mae_pp=float(np.abs(error).mean()), rmse_pp=float(np.sqrt(np.mean(error**2))),
                preview_mae_pp=float(np.abs(error[:, 0]).mean()),
                wide_mae_pp=float(np.abs(error[:, 1]).mean()),
                agreement_pct=float(100*np.mean(best == pick)), regret_pp=float(regret.mean()))


def develop(ids, hit_pct, v1, observed, supported, config, base_hash, source):
    """One verified first session per participant. All comparisons use identical outer folds."""
    settings = config["adaptation"]
    n = len(ids)
    if source not in ("human", "synthetic") or not base_hash:
        raise ValueError("Specify data provenance and base hash.")
    if any(not i for i in ids) or len(set(ids)) != n:
        raise ValueError("Require one eligible session per participant.")
    hits, v1, y = (np.asarray(a, dtype=float) for a in (hit_pct, v1, observed))
    ok = np.asarray(supported)
    if (hits.shape != (n,) or v1.shape != (n, 2) or y.shape != (n, 2)
            or ok.shape != (n,) or ok.dtype.kind != "b"
            or not all(np.isfinite(a).all() for a in (hits, v1, y))
            or np.any((hits < 0) | (hits > 100))
            or np.any((hits[:, None] + y < -1e-8) | (hits[:, None] + y > 100+1e-8))):
        raise ValueError("Invalid development observations.")
    folds = settings["folds"]
    if n < settings["minimum_participants"] or folds < 2 or folds > n:
        raise ValueError("Insufficient development participants.")
    # OOD participants stay in the comparisons. Only supported rows fit the correction.
    splits = list(_folds(np.arange(n), folds, settings["seed"]))
    if any(ok[train].sum() < folds for train, _ in splits):
        raise ValueError("Too few supported profiles for nested validation.")
    x = [np.column_stack((v1[:, j], hits)) for j in range(2)]
    residual = y - v1
    predictions = {"v1": v1, "mean": np.empty_like(y), "hit_only": np.empty_like(y), "v2": v1.copy()}
    design = np.column_stack((np.ones(n), hits))
    for train, valid in splits:
        predictions["mean"][valid] = y[train].mean(axis=0)
        coef = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
        predictions["hit_only"][valid] = np.clip(design[valid] @ coef, -hits[valid, None],
                                                  100 - hits[valid, None])
        for j, inputs in enumerate(x):
            head = _select(inputs, residual[:, j], train[ok[train]], settings)
            use = valid[ok[valid]]
            predictions["v2"][use, j] = _correct(head, inputs[use])

    heads = {name: _select(x[j], residual[:, j], np.flatnonzero(ok), settings)
             for j, name in enumerate(TARGETS)}
    collection = config["collection"]
    artifact = dict(schema=SCHEMA, source=source, base_model_hash=base_hash,
                    base_model_id=collection["served_model_id"], base_features=list(TIMING_FEATURES),
                    protocol_version=collection["protocol_version"], feature_version=collection["feature_version"],
                    features=FEATURES, targets=TARGETS, heads=heads)
    artifact["model_id"] = version_id(artifact)
    summary = dict(participants=n, fallback_count=int((~ok).sum()), folds=folds,
                   metrics={name: metrics(pred, y, config["transfer"]["tie_pp"])
                            for name, pred in predictions.items()})
    return artifact, summary

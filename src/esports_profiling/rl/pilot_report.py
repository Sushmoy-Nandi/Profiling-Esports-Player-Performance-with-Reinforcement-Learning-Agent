"""Score a local browser session without sending note logs to the demo."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
from .adapt import apply_candidate
from .oracle import forward, gains
from .telemetry import timing_features


def load_weights(path):
    with np.load(path, allow_pickle=False) as weights:
        model = dict(weights)
    model["state"] = {k: model.pop(k) for k in list(model) if "." in k}
    return model


def estimate(x, model):
    """Run the frozen 9 → 64 → 64 → 2 SiLU network with exported weights."""
    state = model["state"]
    x = (x.astype(np.float32) - np.asarray(model["x_mean"])) / np.asarray(model["x_scale"])
    for i in (0, 2, 4):
        x = x @ np.asarray(state[f"{i}.weight"]).T + np.asarray(state[f"{i}.bias"])
        if i != 4:
            x = x / (1 + np.exp(-np.clip(x, -80, 80)))
    return x * np.asarray(model["y_scale"]) + np.asarray(model["y_mean"])


def baseline_forecast(taps, errors, conditions, model):
    """Recompute V1 only from the standard block, even when a V2 report exists."""
    if tuple(conditions["standard"]) != (120, 50):
        raise ValueError("The timing MLP requires 120 ms preview and a ±50 ms window.")
    return forecast_features(timing_features(taps, errors), conditions, model)


def forecast_features(x, conditions, model):
    if x.shape != (1, 9) or not np.isfinite(x).all():
        raise ValueError("Expected one participant.")
    profile = estimate(x, model)[0]
    bounded = np.clip(profile, [55, 10], [95, 60])
    predicted = forward(bounded[0] / 100, bounded[1], conditions)
    return profile, predicted, float(100*x[0, 0]), bool(np.array_equal(profile, bounded))


def score_session(session, conditions, model, *, candidate=None, base_model_hash=None):
    order = session["order"]
    if order not in ("A", "B") or not 0 < session["frame_ms"] <= 20:
        raise ValueError("Invalid block order or display timing.")
    middle = ["preview", "wide"] if order == "A" else ["wide", "preview"]
    rows = [row for row in session["trials"] if row["valid"]]
    sequence = ["standard", *middle, "retest"]
    if [r["block"] for r in rows] != ["practice"] * 6 + [b for b in sequence for _ in range(100)]:
        raise ValueError("Expected practice and four complete blocks in the assigned order.")
    scores, estimates = {}, {}
    for i, name in enumerate(sequence):
        block = rows[6 + i * 100:6 + (i + 1) * 100]
        preview, window = conditions["standard" if name == "retest" else name]
        offsets, wrong = [], []
        for number, row in enumerate(block, 1):
            if (row["note"] != number or (row["preview_ms"], row["window_ms"]) != (preview, window)
                    or row["target"] not in ("left", "right") or row["target"] != row["displayed_lane"]
                    or row["key"] not in ("left", "right", None)
                    or (row["key"] is None) != (row["key_ms"] is None)):
                raise ValueError(f"Invalid cue or response in {name} note {number}.")
            limit = max(25, 2 * session["frame_ms"])
            if (not 0 < row["max_frame_ms"] <= limit
                    or not abs(row["beat_ms"] - row["cue_ms"] - preview) <= limit):
                raise ValueError(f"Invalid frame timing in {name} note {number}.")
            if row["key"] is not None and not row["cue_ms"] <= row["key_ms"] <= row["beat_ms"] + 250:
                raise ValueError("Response falls outside the recording period.")
            offsets.append(np.nan if row["key"] is None else row["key_ms"] - row["beat_ms"])
            wrong.append(row["key"] is not None and row["key"] != row["target"])
        taps, errors = np.array([offsets]), np.array([wrong])
        scores[name] = float(np.mean(~errors & (np.abs(taps) <= window)))
        if name == "standard":
            # Lock the baseline forecast before scoring either intervention.
            estimates[name], predicted, hit_pct, supported = baseline_forecast(taps, errors, conditions, model)
            if candidate is not None:
                predicted = apply_candidate(candidate, base_model_hash, hit_pct, predicted, supported)
        elif name == "retest":
            estimates[name] = estimate(timing_features(taps, errors), model)[0]

    actual = gains([scores[k] for k in ("standard", "preview", "wide")])
    report = {
        "order": order,
        "rejected_trials": len(session["trials"]) - len(rows),
        "hit_pct": {k: round(v * 100, 2) for k, v in scores.items()},
        "effective_estimates_cue_pct_motor_ms": {k: v.tolist() for k, v in estimates.items()},
        "absolute_retest_difference_pp_ms": np.abs(estimates["standard"] - estimates["retest"]).tolist(),
        "gains_pp": {k: {"predicted": float(predicted[i]), "observed": float(actual[i]),
                         "absolute_error": float(abs(predicted[i] - actual[i]))}
                     for i, k in enumerate(("preview", "wide"))},
    }
    if candidate is not None:
        report["served_model_id"] = candidate["model_id"] if supported else candidate["base_model_id"]
        report["fallback_reason"] = None if supported else "outside_training_range"
    return report


if __name__ == "__main__":
    import torch
    from .infer import CHECKPOINT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    config = tomllib.loads(Path("configs/rl.toml").read_text(encoding="utf-8"))
    model = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["models"]["100_timing"]
    report = score_session(json.loads(args.session.read_text(encoding="utf-8")),
                           config["pilot"]["conditions"], model)
    print(json.dumps(report, indent=2, allow_nan=False))

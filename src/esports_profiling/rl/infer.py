"""Recover cue reliability (percentage points) and motor SD (ms) from calibration notes."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..baseline import recovery_errors
from ..evaluate import predict
from ..train import fit_mlp
from .rollouts import BUDGETS, DATA


METRICS = Path("artifacts/metrics")
CHECKPOINT = Path("artifacts/checkpoints/rl_recovery.pt")
TARGETS = ("cue_pp", "motor_ms")
SCALES = np.array([40, 50])  # Widths of the two simulation ranges.


def timing(offset):
    """Signed offset quartiles and population SD over actual key presses."""
    valid = np.isfinite(offset).any(axis=1)
    stats = np.zeros((len(offset), 4))
    if not valid.any():
        return stats
    stats[valid, :3] = np.nanquantile(offset[valid], [0.25, 0.5, 0.75], axis=1).T
    stats[valid, 3] = np.nanstd(offset[valid], axis=1)
    return stats


def events(offset, wrong):
    """All attempted notes count. A wrong key can also be early or late."""
    missing = np.isnan(offset)
    hit = ~wrong & (np.abs(offset) <= 50)
    flags = [hit, wrong & ~missing, missing, offset < -50, offset > 50]
    return np.column_stack([flag.mean(axis=1) for flag in flags])


def features(offset, wrong, control, budget):
    if budget not in BUDGETS or offset.shape != wrong.shape or offset.shape[1] < budget:
        raise ValueError("Expected aligned gameplay with enough notes for the requested budget.")
    n = budget // 5
    if control.shape[1] < n or len(control) != len(offset):
        raise ValueError("Missing known-lane controls.")
    taps = offset[:, :budget]
    rates = events(taps, wrong[:, :budget])
    two_lane = taps[:, :budget - n]
    mixed = np.column_stack((events(two_lane, wrong[:, :budget - n]),
                             timing(two_lane), timing(control[:, :n])))
    return {"hit": rates[:, :1], "events": rates,
            "timing": np.column_stack((rates, timing(taps))), "mixed": mixed}


def prepare(data):
    """One row per run, grouped by the underlying profile across policy seeds."""
    ids = pd.DataFrame({key: data[key] for key in
                        ("profile", "seed", "split", "cue_reliability", "motor_sd_ms")})
    unique = ids.drop(columns="seed").drop_duplicates()
    if (unique.profile.duplicated().any() or unique.duplicated(["cue_reliability", "motor_sd_ms"]).any()
            or set(ids.split) != {"train", "validation", "test"}):
        raise ValueError("Each distinct profile must belong to exactly one split.")
    repeats = data["offset"].shape[1]
    rows = ids.loc[ids.index.repeat(repeats)].reset_index(drop=True)
    rows["repeat"] = np.tile(np.arange(repeats), len(ids))
    rows["cue_pp"] = rows.pop("cue_reliability") * 100
    rows["motor_ms"] = rows.pop("motor_sd_ms")
    logs = [data[k].reshape(len(rows), -1) for k in ("offset", "wrong", "control")]
    return rows, logs


def neighbors(x, y, query):
    """Nearest profile centroid and rejection ABC under the training grid prior."""
    scale = x.std(axis=0)
    keep = scale > 1e-10
    x, query = x[:, keep] / scale[keep], query[:, keep] / scale[keep]
    grid, group = np.unique(y, axis=0, return_inverse=True)
    centers = np.stack([x[group == i].mean(axis=0) for i in range(len(grid))])
    # Keep the closest 2.5% of simulated runs, including all ties at the cutoff.
    kth = int(np.ceil(0.025 * len(x))) - 1
    nearest, posterior = [], []
    for point in query:
        d = np.sum((centers - point) ** 2, axis=1)
        nearest.append(grid[d == d.min()].mean(axis=0))
        dist = np.sum((x - point) ** 2, axis=1)
        accepted = y[dist <= np.partition(dist, kth)[kth]]
        posterior.append(np.quantile(accepted, [0.05, 0.5, 0.95], axis=0, method="inverted_cdf"))
    return np.array(nearest), np.array(posterior)


def uncertain(lower, upper):
    """Treat floating-point ties at half the range as uncertain."""
    return ((upper - lower).round(8) >= SCALES / 2).any(axis=1)


def bootstrap_difference(truth, first, second, profiles, seed=2027):
    """Paired differences with whole profiles as the resampling unit."""
    delta = np.abs(first - truth) - np.abs(second - truth)
    by_player = pd.DataFrame(delta).groupby(profiles).mean().to_numpy()
    draws = np.random.default_rng(seed).integers(len(by_player), size=(2000, len(by_player)))
    lo, hi = np.quantile(by_player[draws].mean(axis=1), [0.025, 0.975], axis=0)
    return np.stack([by_player.mean(axis=0), lo, hi], axis=1)


def main():
    torch.set_num_threads(1)
    settings = tomllib.loads(Path("configs/base.toml").read_text(encoding="utf-8"))["training"]
    with np.load(DATA / "recovery.npz") as data:
        rows, logs = prepare(data)
    train, val, test = [rows.split.eq(split).to_numpy() for split in ("train", "validation", "test")]
    y = rows[list(TARGETS)].to_numpy()
    inputs = {n: features(*logs, n) for n in BUDGETS}
    models, validation = {}, []
    for budget, designs in inputs.items():
        for name, x in designs.items():
            key = f"{budget}_{name}"
            tensors = [torch.as_tensor(a, dtype=torch.float32)
                       for a in (x[train], y[train], x[val], y[val])]
            model = fit_mlp(*tensors, key, **settings)
            models[key] = model
            error = np.abs(predict(tensors[2], model) - y[val]).mean(axis=0)
            validation.append((budget, name, *error, np.mean(error / SCALES)))

    validation = pd.DataFrame(validation, columns=["notes", "input", "cue_mae_pp", "motor_mae_ms", "loss"])
    # Decide once across budgets before looking at any test errors.
    choice = validation.groupby("input").loss.mean().loc[["timing", "mixed"]].idxmin()
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"models": models, "calibration": choice}, CHECKPOINT)
    METRICS.mkdir(parents=True, exist_ok=True)
    validation.to_csv(METRICS / "bound_validation.csv", index=False)

    truth = y[test]
    players = rows.profile.to_numpy()[test]
    scores, coverage, differences, runs = [], [], [], []
    median = np.broadcast_to(np.median(y[train], axis=0), truth.shape)
    for budget, designs in inputs.items():
        scores.append((budget, "none", "median", *recovery_errors(truth, median)))
        predictions = {}
        for name, x in designs.items():
            nearest, abc = neighbors(x[train], y[train], x[test])
            mlp = predict(torch.as_tensor(x[test], dtype=torch.float32), models[f"{budget}_{name}"])
            predictions[name] = mlp
            if name == "timing":
                predictions["timing_nearest"] = nearest
                predictions["timing_abc"] = abc[:, 1]
            run = rows.loc[test, ["profile", "seed", "repeat", *TARGETS]].copy()
            run["notes"], run["input"] = budget, name
            for method, estimates in (("nearest", nearest), ("abc", abc[:, 1]), ("mlp", mlp)):
                scores.append((budget, name, method, *recovery_errors(truth, estimates)))
                run[[f"{method}_{k}" for k in TARGETS]] = estimates
            lower, upper = abc[:, 0], abc[:, 2]
            run[["low_cue_pp", "low_motor_ms"]] = lower
            run[["high_cue_pp", "high_motor_ms"]] = upper
            run["uncertain"] = uncertain(lower, upper)
            covered = ((lower <= truth) & (truth <= upper)).mean(axis=0)
            coverage.append((budget, name, *covered, *(upper - lower).mean(axis=0), run.uncertain.mean()))
            runs.append(run)
        for a, b in (("events", "hit"), ("timing", "hit"), ("timing", "events"), ("mixed", "timing"),
                     ("timing", "timing_nearest"), ("timing", "timing_abc")):
            delta = bootstrap_difference(truth, predictions[a], predictions[b], players)
            for target, stats in zip(TARGETS, delta):
                differences.append((budget, a, b, target, *stats))

    scores = pd.DataFrame(scores, columns=["notes", "input", "method", "cue_mae_pp", "motor_mae_ms",
                                           "cue_rmse_pp", "motor_rmse_ms"])
    scores.to_csv(METRICS / "bound_recovery.csv", index=False)
    pd.DataFrame(coverage, columns=["notes", "input", "cue_coverage", "motor_coverage", "width_pp",
                                    "width_ms", "uncertain_fraction"]).to_csv(METRICS / "bound_coverage.csv", index=False)
    pd.DataFrame(differences, columns=["notes", "first", "second", "target", "mae_delta", "low", "high"]
                 ).to_csv(METRICS / "bound_bootstrap.csv", index=False)
    pd.concat(runs).to_csv(METRICS / "bound_predictions.csv", index=False, float_format="%.8g")
    print(f"Validation selected {choice}. Test profiles: {len(np.unique(players))}")
    print(scores.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

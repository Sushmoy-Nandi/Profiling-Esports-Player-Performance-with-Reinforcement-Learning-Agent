"""Compare four fixed-budget calibration designs on frozen simulated players."""
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..baseline import recovery_errors
from ..evaluate import predict
from ..train import fit_mlp
from .evaluate import policies
from .infer import (METRICS, SCALES, TARGETS, bootstrap_difference, neighborhoods,
                    neighbors, prepare, uncertain)
from .pilot import environment
from .rollouts import DATA, play
from .telemetry import events, timing

BUDGET = 100
BLOCK = 20
FLIP = 0.20


def noisy_reliability(p):
    """An independent flip can corrupt a correct cue or repair an incorrect one."""
    return p * (1 - FLIP) + (1 - p) * FLIP


def noisy_block(data):
    """Reuse each player's original Q policy and independent probe random streams."""
    keys = list(zip(data["profile"], data["seed"]))
    tables = policies(set(keys))
    offsets, wrong = [], []
    repeats = data["offset"].shape[1]
    for (profile, seed), p, sd in zip(keys, data["cue_reliability"], data["motor_sd_ms"]):
        env = environment((profile, noisy_reliability(p), sd), (120, 50), [25, int(seed)])
        table = tables[profile, seed]
        errors, taps = play(env, lambda s: table.get(s, "wait"), repeats, BLOCK)
        offsets.append(taps)
        wrong.append(errors)
    return np.vstack(offsets), np.vstack(wrong)


def designs(offset, wrong, control, noisy, noisy_wrong):
    """Replace the last 20 standard notes per probe. Each block is summarized separately."""
    if (offset.ndim != 2 or offset.shape != (len(offset), BUDGET) or wrong.shape != offset.shape
            or control.shape != noisy.shape or noisy.shape != noisy_wrong.shape
            or noisy.shape != (len(offset), BLOCK)):
        raise ValueError("Expected aligned runs of 100 standard, 20 known and 20 noisy notes.")

    def standard(n):
        taps = offset[:, :n]
        return np.column_stack((events(taps, wrong[:, :n]), timing(taps)))

    known = timing(control)
    degraded = np.column_stack((events(noisy, noisy_wrong), timing(noisy)))
    base = standard(BUDGET - BLOCK)
    return {
        "gameplay": standard(BUDGET),
        "known": np.column_stack((base, known)),
        "noisy": np.column_stack((base, degraded)),
        "combined": np.column_stack((standard(BUDGET - 2 * BLOCK), known, degraded)),
    }


def example_index(rows, widths):
    """Illustrate the broadest average gameplay posterior using a typical run of that profile."""
    breadth = pd.Series((widths / SCALES).mean(axis=1).round(8))
    means = breadth.groupby(rows.profile.to_numpy()).mean()
    selected = breadth[rows.profile.to_numpy() == means.idxmax()]
    return (selected - selected.median()).abs().idxmin()


def main():
    torch.set_num_threads(1)
    settings = tomllib.loads(Path("configs/base.toml").read_text(encoding="utf-8"))["training"]
    with np.load(DATA / "recovery.npz") as data:
        rows, logs = prepare(data)
        inputs = designs(*logs, *noisy_block(data))

    train, val, test = [rows.split.eq(split).to_numpy() for split in ("train", "validation", "test")]
    y = rows[list(TARGETS)].to_numpy()
    truth = y[test]
    ids = rows.loc[test, ["profile", "seed", "repeat", *TARGETS]].reset_index(drop=True)
    profiles = ids.profile.to_numpy()
    summary, results, posterior = [], [], []
    for name, x in inputs.items():
        tensors = [torch.as_tensor(a, dtype=torch.float32) for a in (x[train], y[train], x[val], y[val])]
        model = fit_mlp(*tensors, name, **settings)
        estimates = predict(torch.as_tensor(x[test], dtype=torch.float32), model)
        _, abc = neighbors(x[train], y[train], x[test])
        low, median, high = abc.transpose(1, 0, 2)
        widths = high - low
        ambiguous = uncertain(low, high)
        if name == "gameplay":
            baseline = estimates
            example = example_index(ids, widths)
        delta = bootstrap_difference(truth, estimates, baseline, profiles)
        run = ids.assign(design=name, ambiguous=ambiguous)
        stats = dict(design=name, profiles=len(np.unique(profiles)), runs=len(truth),
                     ambiguous_pct=100 * ambiguous.mean())
        mae_cue, mae_motor, rmse_cue, rmse_motor = recovery_errors(truth, estimates)
        stats.update(cue_mae_pp=mae_cue, motor_mae_ms=mae_motor, cue_rmse_pp=rmse_cue, motor_rmse_ms=rmse_motor)
        for j, target in enumerate(TARGETS):
            for field, values in (("mlp", estimates), ("abc", median), ("low", low), ("high", high)):
                run[f"{field}_{target}"] = values[:, j]
            stats[f"width_{target}"] = widths[:, j].mean()
            covered = (low[:, j] <= truth[:, j]) & (truth[:, j] <= high[:, j])
            stats[f"coverage_{target}_pct"] = 100 * covered.mean()
            for field, value in zip(("delta", "ci_low", "ci_high"), delta[j]):
                stats[f"{field}_{target}"] = value
        summary.append(stats)
        results.append(run)

        # Retain paired grid samples, including the two parameters' dependence.
        _, accepted = next(neighborhoods(x[train], y[train], x[test][[example]]))
        grid, counts = np.unique(accepted, axis=0, return_counts=True)
        mass = pd.DataFrame(grid, columns=["grid_cue_pp", "grid_motor_ms"])
        posterior.append(mass.assign(design=name, count=counts, mass=counts / len(accepted),
                                     **ids.iloc[example].to_dict()))

    METRICS.mkdir(parents=True, exist_ok=True)
    for filename, table in (("calibration_summary", pd.DataFrame(summary)),
                            ("calibration_runs", pd.concat(results)),
                            ("abc_posterior", pd.concat(posterior))):
        table.to_csv(METRICS / f"{filename}.csv", index=False, float_format="%.9g")
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print("Posterior example", ids.iloc[example].to_dict())


if __name__ == "__main__":
    main()

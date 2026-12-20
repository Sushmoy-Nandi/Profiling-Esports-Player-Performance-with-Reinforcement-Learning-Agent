"""Forecast intervention gains from baseline notes, then score fresh frozen-policy runs."""

import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .agent import rule
from .oracle import solve
from .pilot import environment, sample
from .rollouts import DATA, play


CONDITIONS = ("standard", "preview", "wide")
IDS = ["player", "profile", "seed"]
METRICS = Path("artifacts/metrics")


def gains(rates):
    """Preview and wider-window gains relative to the same standard condition, in pp."""
    standard, preview, wide = rates
    return 100 * np.array([preview - standard, wide - standard])


def forward(p, sd, conditions, policy=None):
    """Integrate the simulator over cue and delay draws for a given profile."""
    return gains([solve(float(p), float(sd), *conditions[c], policy)[0] for c in CONDITIONS])


def policies(players):
    actions = pd.read_csv(DATA / "recovery_actions.csv")
    keys = ["profile", "seed", "remaining_ms", "evidence", "window_ms"]
    if actions.duplicated(keys).any():
        raise ValueError("Duplicate states in the frozen policies.")
    tables = {}
    for key, block in actions.groupby(keys[:2]):
        if key in players:
            tables[key] = block.set_index(keys[2:]).action.to_dict()
    if set(tables) != players:
        raise ValueError("Missing frozen policy for a requested profile and seed.")
    return tables


def export_test_actions(tables):
    """Publish the evaluated policies without requiring the raw rollout archive in the app."""
    path = Path("artifacts/checkpoints/rl_test_actions.csv")
    pd.DataFrame([(i, seed, *state, action) for (i, seed), table in tables.items()
                  for state, action in table.items()],
                 columns=["profile", "seed", "remaining_ms", "evidence", "window_ms", "action"]
                 ).to_csv(path, index=False)


def population(training, conditions):
    """Average the training policies' gains without using any held-out outcomes."""
    tables = policies({(i, seed) for i, seed, _, _ in training})
    values = []
    for i, seed, p, sd in training:
        table = tables[i, seed]
        values.append(forward(p, sd, conditions, lambda s: table.get(s, "wait")))
    return np.mean(values, axis=0)


def forecast(offsets, wrong, checkpoint, conditions, average):
    """The profiler receives only standard-condition offsets and key errors."""
    import torch

    from ..evaluate import predict
    from .infer import events, timing

    if offsets.shape != wrong.shape or offsets.ndim != 2 or offsets.shape[1] != 100:
        raise ValueError("Expected aligned runs of 100 baseline notes.")
    if checkpoint["calibration"] != "timing" or tuple(conditions["standard"]) != (120, 50):
        raise ValueError("This experiment requires Step 8's two-lane timing calibration.")
    rates = events(offsets, wrong)
    inputs = {"hit": rates[:, :1], "timing": np.column_stack((rates, timing(offsets)))}
    result = pd.DataFrame({"baseline_pct": 100 * rates[:, 0]})
    result["population_preview"], result["population_wide"] = average
    for method, x in inputs.items():
        estimates = predict(torch.as_tensor(x, dtype=torch.float32), checkpoint["models"]["100_" + method])
        # Restrict forward simulation to the training grid's physical ranges.
        estimates = np.clip(estimates, [55, 10], [95, 60])
        result[[method + "_cue_pct", method + "_sd_ms"]] = estimates
        unique, index = np.unique(estimates, axis=0, return_inverse=True)
        predicted = np.array([forward(cue / 100, sd, conditions) for cue, sd in unique])
        result[[method + "_preview", method + "_wide"]] = predicted[index]
    return result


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


def fresh_scores(job):
    kind, i, seed, p, sd, table, conditions, settings = job
    policy = rule if kind == "rule" else lambda s: table.get(s, "wait")
    scores = []
    for j, name in enumerate(CONDITIONS):
        env = environment((i, p, sd), conditions[name], [settings["seed"], 2, seed, j])
        scores.append(sample(env, policy, settings["evaluation_notes"]))
    return kind, i, seed, 100 * scores[0], *gains(scores)


def score(forecasts, observed, tie_pp):
    merged = forecasts.merge(observed, on=IDS, how="left", validate="many_to_one")
    actual = merged[["actual_preview", "actual_wide"]].to_numpy()
    if not np.isfinite(actual).all():
        raise ValueError("Every forecast requires fresh outcomes.")
    results = []
    for method in ("population", "hit", "timing"):
        pred = merged[[method + "_preview", method + "_wide"]].to_numpy()
        best, pick, regret = comparison(pred, actual, tie_pp)
        result = merged[IDS + ["repeat", "baseline_pct", "fresh_pct", "actual_preview", "actual_wide"]].copy()
        result["method"] = method
        result[["pred_preview", "pred_wide"]] = pred
        result[["preview_mae_pp", "wide_mae_pp"]] = np.abs(pred - actual)
        result["mae_pp"] = np.abs(pred - actual).mean(axis=1)
        result["winner"], result["choice"] = best, pick
        result["agreement_pct"] = (best == pick) * 100
        result["regret_pp"] = regret
        results.append(result)
    return pd.concat(results, ignore_index=True)


def summarize(results, settings):
    """Paired 95% intervals, resampling whole profiles with both policies and all runs."""
    metrics = ["preview_mae_pp", "wide_mae_pp", "mae_pp", "agreement_pct", "regret_pp"]
    rows = []
    for kind, block in results.groupby("player"):
        grouped = block.groupby(["method", "profile"])[metrics].mean()
        rng = np.random.default_rng(settings["seed"])
        n = block.profile.nunique()
        draws = rng.integers(n, size=(settings["bootstrap_draws"], n))
        values = {m: grouped.loc[m].to_numpy() for m in ("population", "hit", "timing")}
        for base in ("hit", "population"):
            values["timing_minus_" + base] = values["timing"] - values[base]
        for method, data in values.items():
            low, high = np.quantile(data[draws].mean(axis=1), [0.025, 0.975], axis=0)
            for metric, mean, lo, hi in zip(metrics, data.mean(axis=0), low, high):
                rows.append((kind, method, metric, n, mean, lo, hi))
    return pd.DataFrame(rows, columns=["player", "method", "metric", "profiles", "mean", "low", "high"])


def main():
    import torch

    from .infer import CHECKPOINT, prepare

    torch.set_num_threads(1)
    config = tomllib.loads(Path("configs/rl.toml").read_text(encoding="utf-8"))
    conditions, settings = config["pilot"]["conditions"], config["transfer"]
    checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    with np.load(DATA / "recovery.npz") as data:
        rows, (offset, wrong, _) = prepare(data)
        profiles = list(zip(data["profile"], data["seed"], data["cue_reliability"], data["motor_sd_ms"]))
        training = [prof for prof, split in zip(profiles, data["split"]) if split == "train"]
        held_out = [prof for prof, split in zip(profiles, data["split"]) if split == "test"]
        repeats, notes = data["offset"].shape[1:]
    average = population(training, conditions)
    test = rows.split.eq("test")
    ids = rows.loc[test, ["profile", "seed", "repeat"]].reset_index(drop=True)
    controls = []
    for i, seed, p, sd in held_out:
        env = environment((i, p, sd), conditions["standard"], [settings["seed"], 1, seed])
        controls.append(play(env, rule, repeats, notes))
    control_wrong, control_offset = map(np.vstack, zip(*controls))
    forecasts = []
    for kind, taps, errors in (("q", offset[test], wrong[test]), ("rule", control_offset, control_wrong)):
        prediction = forecast(taps, errors, checkpoint, conditions, average)
        forecasts.append(pd.concat([ids.assign(player=kind), prediction], axis=1))
    forecasts = pd.concat(forecasts, ignore_index=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(METRICS / "rl_forecasts.csv", index=False)
    print(f"Saved {len(forecasts)} baseline forecasts before evaluation.", flush=True)

    tables = policies({(i, seed) for i, seed, _, _ in held_out})
    jobs = [(kind, i, seed, p, sd, tables[i, seed], conditions, settings)
            for kind in ("q", "rule") for i, seed, p, sd in held_out]
    with ProcessPoolExecutor(max_workers=4) as pool:
        observed = pd.DataFrame(list(pool.map(fresh_scores, jobs)),
                                columns=IDS + ["fresh_pct", "actual_preview", "actual_wide"])
    results = score(forecasts, observed, settings["tie_pp"])
    summary = summarize(results, settings)
    results.to_csv(METRICS / "rl_transfer.csv", index=False)
    summary.to_csv(METRICS / "rl_transfer_summary.csv", index=False)
    export_test_actions(tables)
    print(summary.pivot(index=["player", "method"], columns="metric", values="mean").round(3).to_string())


if __name__ == "__main__":
    main()

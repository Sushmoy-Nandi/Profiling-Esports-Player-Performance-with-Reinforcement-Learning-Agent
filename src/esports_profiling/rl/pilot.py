"""Run the two-lane policy comparison from the project root."""

import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

from .agent import greedy, rule, train
from .env import ACTIONS, RhythmEnv
from .oracle import solve


def environment(profile, condition, seed):
    name, p, sd = profile
    preview, window = condition
    return RhythmEnv(seed=seed, player_id=name, cue_reliability=p, motor_sd_ms=sd,
                     preview_ms=preview, window_ms=window)


def sample(env, policy, notes):
    hits = 0
    for _ in range(notes):
        state = env.reset()
        while state is not None:
            state, reward, _ = env.step(policy(state))
        hits += reward
    return hits / notes


def calibrate(job):
    """Choose one rule per profile and one pooled rule for each condition."""
    profiles, condition, index, notes = job
    candidates = [(0, 100, 100)]
    candidates.extend((k, t, start) for k, t, start in product((1, 2, 3), (60, 80, 100), (100, 120))
                      if t < start)
    scores = []
    for player, profile in enumerate(profiles):
        scores.append([
            sample(environment(profile, condition, [1, player, index]),
                   partial(rule, threshold=k, deadline=t, start=start), notes)
            for k, t, start in candidates
        ])
    pooled = [sum(column) for column in zip(*scores)]
    return [candidates[row.index(max(row))] for row in [*scores, pooled]]


def run(job):
    profile, index, seed, settings, choices = job
    name, p, sd = profile
    conditions = settings["conditions"]
    envs = [environment(profile, cond, [2, index, seed, j])
            for j, cond in enumerate(conditions.values())]
    table, counts, history = train(envs, settings["episodes"], seed)
    learned = partial(greedy, table)
    scores, states = [], {}
    for j, (label, (preview, window)) in enumerate(conditions.items()):
        optimal, reference = solve(p, sd, preview, window)
        states.update(reference)
        personal, shared = choices[j][index], choices[j][-1]
        policies = {
            "fixed": rule,
            "shared": partial(rule, threshold=shared[0], deadline=shared[1], start=shared[2]),
            "tuned": partial(rule, threshold=personal[0], deadline=personal[1], start=personal[2]),
            "q_learning": learned,
            "optimal": reference.__getitem__,
        }
        for method, policy in policies.items():
            env = environment(profile, (preview, window), [3, index, seed, j])
            observed = sample(env, policy, settings["evaluation_notes"])
            expected = optimal if method == "optimal" else solve(p, sd, preview, window, policy)[0]
            params = {"shared": shared, "tuned": personal, "fixed": (0, 100, 100)}
            scores.append((name, p, sd, seed, label, preview, window, method, *params.get(method, (None,) * 3),
                           settings["evaluation_notes"], observed, expected, 100 * (optimal - expected)))
    policy_rows = [(name, seed, *s, learned(s), action, *table.get(s, (0, 0, 0)),
                    *counts.get(s, (0, 0, 0))) for s, action in states.items()]
    return scores, policy_rows, [(name, seed, n, r) for n, r in history]


def main():
    import pandas as pd

    settings = tomllib.loads(Path("configs/rl.toml").read_text(encoding="utf-8"))["pilot"]
    grid = product(settings["grid_reliability"], settings["grid_motor_sd_ms"])
    profiles = [("A", 0.65, 12), ("B", 0.88, 60)]
    profiles.extend((f"G{i}", p, sd) for i, (p, sd) in enumerate(grid, 1))
    with ProcessPoolExecutor(max_workers=4) as pool:
        choices = list(pool.map(calibrate, [
            (profiles, condition, j, settings["calibration_notes"])
            for j, condition in enumerate(settings["conditions"].values())
        ]))
        jobs = [(profile, i, seed, settings, choices)
                for i, profile in enumerate(profiles) for seed in settings["seeds"]]
        results = list(pool.map(run, jobs))

    metrics = Path("artifacts/metrics")
    checkpoints = Path("artifacts/checkpoints")
    for directory in (metrics, checkpoints):
        directory.mkdir(parents=True, exist_ok=True)
    scores, policies, curves = zip(*results)
    keys = ["profile", "seed"]
    scores = pd.DataFrame([row for group in scores for row in group], columns=[
        "profile", "cue_reliability", "motor_sd_ms", "seed", "condition", "preview_ms",
        "window_ms", "method", "threshold", "deadline_ms", "start_ms", "notes", "hit_rate",
        "expected_hit_rate", "gap_pp"])
    scores.to_csv(metrics / "rl_comparison.csv", index=False)
    pd.DataFrame([row for group in curves for row in group],
                 columns=keys + ["episodes", "reward"]).to_csv(metrics / "rl_training.csv", index=False)
    pd.DataFrame([row for group in policies for row in group], columns=[
        *keys, "remaining_ms", "evidence", "window_ms", "action", "optimal_action",
        *(f"q_{a}" for a in ACTIONS), *(f"n_{a}" for a in ACTIONS)
    ]).to_csv(checkpoints / "rl_policies.csv", index=False)
    print(scores.groupby("method")[["hit_rate", "expected_hit_rate", "gap_pp"]].mean())


if __name__ == "__main__":
    main()

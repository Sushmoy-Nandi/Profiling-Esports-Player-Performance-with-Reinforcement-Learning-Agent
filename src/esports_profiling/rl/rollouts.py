"""Generate independent players and observable note logs for bound recovery."""

import csv
import tomllib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .agent import greedy, rule, train
from .env import RhythmEnv
from .pilot import environment


DATA = Path("data/synthetic/rl")
BUDGETS = (25, 50, 100)


def profiles(size, seed):
    """Training grid plus a different interior point per cell in each held-out split."""
    if size < 3:
        raise ValueError("Use a grid with at least three levels per parameter.")
    rng = np.random.default_rng(seed)
    p = np.linspace(0.55, 0.95, size)
    sd = np.linspace(10, 60, size)
    for x, y in product(p, sd):
        yield "train", x, y
    for split in ("validation", "test"):
        for i, j in product(range(size - 1), repeat=2):
            yield split, rng.uniform(p[i], p[i + 1]), rng.uniform(sd[j], sd[j + 1])


def play(env, policy, repeats, notes):
    """Keep only outcomes that could be recorded by the game."""
    wrong = np.zeros((repeats, notes), dtype=bool)
    offset = np.full(wrong.shape, np.nan)
    for index in np.ndindex(wrong.shape):
        state = env.reset()
        while state is not None:
            state, _, _ = env.step(policy(state))
        log = env.gameplay
        if not log["omission"]:
            wrong[index] = log["key"] != log["target"]
            offset[index] = log["offset_ms"]
    return wrong, offset


def simulate_player(job):
    profile_id, params, seed, pilot, repeats = job
    split, p, sd = params
    profile = (profile_id, p, sd)
    envs = [environment(profile, cond, [8, seed, j])
            for j, cond in enumerate(pilot["conditions"].values())]
    table, _, _ = train(envs, pilot["episodes"], seed)
    actions = {s: greedy(table, s) for s in table}
    # Unvisited states use the same wait-on-tie default as greedy().
    standard = environment(profile, (120, 50), [9, seed])
    wrong, offsets = play(standard, lambda s: actions.get(s, "wait"), repeats, max(BUDGETS))
    known = RhythmEnv(seed=[10, seed], player_id=profile_id, cue_reliability=p,
                      motor_sd_ms=sd, preview_ms=120, window_ms=50, known_lane=True)
    _, control = play(known, rule, repeats, max(BUDGETS) // 5)
    return (profile_id, split, p, sd, seed, wrong, offsets, control), actions


def main():
    config = tomllib.loads(Path("configs/rl.toml").read_text(encoding="utf-8"))
    settings = config["recovery"]
    grid = profiles(settings["grid_size"], settings["seed"])
    jobs = [(i, params, settings["seed"] + i * settings["policies_per_profile"] + k,
             config["pilot"], settings["repeats"])
            for i, params in enumerate(grid) for k in range(settings["policies_per_profile"])]
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool, (DATA / "recovery_actions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["profile", "seed", "remaining_ms", "evidence", "window_ms", "action"])
        for row, actions in pool.map(simulate_player, jobs):
            rows.append(row)
            writer.writerows((row[0], row[4], *state, action) for state, action in actions.items())
            if len(rows) % 20 == 0:
                print(f"Trained {len(rows)}/{len(jobs)} policies", flush=True)
    fields = ("profile", "split", "cue_reliability", "motor_sd_ms", "seed", "wrong", "offset", "control")
    np.savez_compressed(DATA / "recovery.npz", **dict(zip(fields, zip(*rows))))
    print(f"Saved {len(rows)} policies and their calibration notes to {DATA}")


if __name__ == "__main__":
    main()

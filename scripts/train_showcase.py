"""Train the offline 20-note, 300 ms preview demo after running rl.rollouts."""
import csv
import json
import tomllib
from pathlib import Path

import numpy as np
import torch

from esports_profiling.evaluate import predict
from esports_profiling.rl.env import RhythmEnv
from esports_profiling.rl.rollouts import DATA, play
from esports_profiling.rl.telemetry import events, timing
from esports_profiling.train import fit_mlp


def main():
    torch.set_num_threads(1)
    settings = tomllib.loads(Path("configs/base.toml").read_text())["training"]
    with (DATA / "recovery_actions.csv").open() as file:
        actions = {}
        for row in csv.DictReader(file):
            if row["window_ms"] == "50":
                key = int(row["profile"]), int(row["seed"])
                state = int(row["remaining_ms"]), int(row["evidence"]), 50
                actions.setdefault(key, {})[state] = row["action"]

    x, y, split = [], [], []
    with np.load(DATA / "recovery.npz") as data:
        for i, seed, part, p, sd in zip(*(data[k] for k in
                ("profile", "seed", "split", "cue_reliability", "motor_sd_ms"))):
            env = RhythmEnv(seed=[27, seed], player_id=i, cue_reliability=p, motor_sd_ms=sd,
                            preview_ms=300, window_ms=50)
            table = actions[i, seed]
            wrong, offsets = play(env, lambda s: table.get(s, "wait"), 20, 20)
            x.extend(np.column_stack((events(offsets, wrong), timing(offsets))))
            y.extend([[100*p, sd]] * 20)
            split.extend([part] * 20)
    x, y = (torch.tensor(np.array(a), dtype=torch.float32) for a in (x, y))
    train, val, test = [np.array(split) == k for k in ("train", "validation", "test")]
    model = fit_mlp(x[train], y[train], x[val], y[val], "showcase", **settings)
    estimates = predict(x[test], model)
    mae = np.abs(estimates - y[test].numpy()).mean(axis=0)
    baseline = np.abs(y[train].median(0).values.numpy() - y[test].numpy()).mean(axis=0)
    print("Test runs:", test.sum(), "MAE (cue pp, motor ms):", mae, "median baseline:", baseline)
    assert (mae < baseline).all()
    weights = {k: model[k] for k in ("x_mean", "x_scale", "y_mean", "y_scale")}
    export = {k: v.tolist() for k, v in {**weights, **model["state"]}.items()}
    export.update(mae=mae.tolist(), example=x[test][0].tolist(), expected=estimates[0].tolist())
    Path("pilot/showcase_model.json").write_text(json.dumps(export, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

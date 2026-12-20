# Esports Player Profiling

An ML project for estimating timing bias and timing variability from simulated rhythm-game trials. The planned experiment compares what can be recovered from hit rate, early and late input counts, and per-trial timing errors.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/esports_profiling/simulate.py` | Generate trials for simulated players with known timing parameters. |
| `src/esports_profiling/features.py` | Build each telemetry representation and split datasets by player. |
| `src/esports_profiling/baseline.py` | Estimate parameters using simple statistics for comparison. |
| `src/esports_profiling/model.py` | Define the PyTorch model. |
| `src/esports_profiling/train.py` | Fit the model on training players and save checkpoints. |
| `src/esports_profiling/evaluate.py` | Measure parameter recovery on held-out players. |
| `configs/` | Version experiment settings, including simulation and training settings. |
| `data/synthetic/` | Store generated trials and their ground-truth parameters. |
| `notebooks/` | Explore trial distributions and visualize results. |
| `artifacts/` | Store generated checkpoints, metrics, and figures. |

## Setup

Use Python 3.11 or newer. In an active virtual environment, install the package from the project root.

```powershell
python -m pip install -e .
```

The Python modules are placeholders. Generated data and experiment outputs are ignored by Git.

# Same score, different players

[Try the live Streamlit demo](https://same-score-different-players.streamlit.app/) · [Held-out results](#held-out-results) · [Run locally](#run-the-demo)

Two players hit 40 of 100 beats. One missed early 60 times. The other missed early 12 times and late 48 times. How much of that difference can we recover from a score, directional miss counts or a complete timing log?

![Two simulated players with the same hit rate and different tap distributions](artifacts/figures/same_score_different_players.png)

The figure shows a matched validation pair. The [demo](https://same-score-different-players.streamlit.app/) starts with another pair of 40% runs. Select **Hit rate** to see both players get identical estimates. Switch to **Hits and early / late misses** to see the model distinguish early from late timing. Then try **All tap offsets** to see how much the estimates change.

## Run the demo

Streamlit Community Cloud runs [app/demo.py](app/demo.py) from the `main` branch with Python 3.12. The repository includes the trained CPU checkpoints. To run the same demo locally, use a Python 3.12 virtual environment and run

```powershell
git clone https://github.com/Sushmoy-Nandi/Profiling-Esports-Player-Performance-with-Reinforcement-Learning-Agent.git
cd Profiling-Esports-Player-Performance-with-Reinforcement-Learning-Agent
python -m pip install -r requirements.txt
python -m streamlit run app/demo.py
```

Each player gets 100 simulated taps with a fixed random seed. The sliders change the distribution of those taps. The table compares the parameters you set with estimates from the observed run. A negative bias means early taps. Variability is the standard deviation of tap offsets.

## Held-out results

The experiment uses 5,000 synthetic players with 100 trials each and a ±50 ms hit window. We trained on 4,000 players, selected checkpoints on 500 validation players and evaluated on the remaining 500. All errors are in milliseconds. Lower is better.

| Input | Estimator | Bias MAE | Variability MAE | Bias RMSE | Variability RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| None | Training median | 44.67 | 16.44 | 51.56 | 18.96 |
| Hit rate | Grid average | 44.68 | 11.02 | 51.54 | 13.97 |
| Hit rate | MLP | 44.65 | 11.13 | 51.55 | 13.95 |
| Hit, early and late rates | Gaussian grid fit | 6.34 | 7.43 | 8.10 | 10.29 |
| Hit, early and late rates | MLP | 5.64 | 5.72 | 7.02 | 7.46 |
| Signed offsets | Mean and standard deviation | **3.55** | 2.59 | 4.94 | 3.49 |
| Signed offsets | MLP | 3.58 | **2.51** | **4.83** | **3.29** |

A symmetric scoring window gives identical hit probabilities for equal and opposite biases at the same variability. Keeping early and late misses separate reduced the MLP's bias MAE from 44.65 to 5.64 ms. With full timing logs, the sample mean gave the lowest bias MAE. [Test metrics](artifacts/metrics/parameter_recovery.csv)

Across all three windows, more taps improved both estimates when the model received directional miss counts. Full timing logs gave the lowest errors for each trial budget. [Robustness metrics](artifacts/metrics/robustness.csv)

![Recovery error for 25, 50 and 100 trials at three hit windows](artifacts/figures/error_vs_trial_count.png)

These are single-seed results from independent Gaussian taps. In GEM, 117 of 125 human runs averaged early taps, compared with 256 of 500 simulated runs at 25 trials. The human summaries describe 15 people tapping to a metronome. Only the simulator supplies known parameters for measuring recovery. [Human and simulated summaries](artifacts/metrics/human_vs_simulated.csv)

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

The raw data and synthetic archive are generated locally. Selected figures, results and the demo checkpoint are included in Git.

## Rhythm simulation and statistical baselines

From the project root, install the plotting dependencies and run the experiment.

```powershell
python -m pip install -e ".[eda]"
python -m esports_profiling.run_baseline
```

[Default settings](configs/base.toml) generate 100 independent Gaussian offsets for each of 5,000 simulated players. The simulation samples bias uniformly from −90 to +90 ms and variability from 15 to 80 ms. These are experimental choices. A tap at either edge of the ±50 ms window counts as a hit.

- `data/synthetic/players.npz` stores one row per player with ID, split, true bias and variability, hit rate, grouped rates (hit, early miss, late miss) and signed offsets. The split assigns 80% of players to training, 10% to validation and 10% to testing.
- `artifacts/metrics/baseline_validation.csv` reports validation MAE and RMSE in milliseconds. The constant predictor uses training medians. The grouped fit maximizes multinomial likelihood on a 1 ms grid. Hit rate alone gives mirrored biases equal likelihood, so the uniform-grid posterior mean for bias is zero. Full offsets give the sample mean and sample standard deviation.
- `artifacts/figures/same_score_different_players.png` shows the validation pair with the largest difference in observed standard deviation among players with identical hit counts.

## Baseline and MLP comparison

After generating `players.npz`, run the following commands from the project root.

```powershell
python -m esports_profiling.train
python -m esports_profiling.evaluate
python -m jupyter lab notebooks/02_baseline_vs_mlp.ipynb
```

Training fits one CPU network per input, scales features and targets using training players, and saves the best validation checkpoints in `artifacts/checkpoints/timing_mlps.pt`. The full-offset model receives all trials sorted by signed offset because the simulator draws independent taps.

Evaluation writes test MAE and RMSE in milliseconds to `artifacts/metrics/parameter_recovery.csv`. The [comparison notebook](notebooks/02_baseline_vs_mlp.ipynb) shows the results and exports both parameter recovery plots to `artifacts/figures/`.

## Human timing data

The [timing notebook](notebooks/01_timing_eda.ipynb) compares mean tap offsets and within-run variability for 15 participants across 125 fixed-beat runs from [GEM Experiment 1](https://doi.org/10.3389/fnhum.2022.916551).

Run these commands from the project root, then run all cells to regenerate `artifacts/figures/human_timing_eda.png`.

```powershell
python -m pip install -e ".[eda]"
python scripts/download_data.py
python -m jupyter lab notebooks/01_timing_eda.ipynb
```

## Trial counts and hit windows

With the synthetic archive and GEM CSV in place, run the sweep and open the [robustness notebook](notebooks/03_robustness.ipynb).

```powershell
python -m esports_profiling.robustness
python -m jupyter lab notebooks/03_robustness.ipynb
```

The sweep uses the first 25, 50 and 100 taps from each player, with hit windows of ±25, ±50 and ±75 ms. It refits the rate models for each setting and the offset model once per trial count. The same test players contribute to every row in `artifacts/metrics/robustness.csv`. Run all notebook cells to plot recovery errors, compare GEM run summaries with simulated runs, and inspect repeated runs by participant.

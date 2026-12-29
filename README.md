# Same score, different players

Two players hit 69 of 100 notes. Would they both benefit more from seeing the next cue earlier, or from having more time to hit it?

[**Try the Streamlit demo**](https://same-score-different-players.streamlit.app/) · [**Play the two-lane task**](https://two-lane-timing-pilot.vercel.app/) · [**Explore the notebooks**](notebooks/) · [**Browse all project links**](LINKS.md)

For a short demonstration, open [Rhythm Game AI](https://rhythm-game-ai-sushmoy.vercel.app/showcase). Play 20 notes, inspect a Q-learning agent's decisions or challenge it on the same targets. The [classroom demo](pilot/README.md#classroom-showcase) stays local unless an adult opts in to share a single completed round with the private dashboard. Showcase rounds never enter the study or training pipeline.

In **Player profiles**, switch from **Score only** to **Timing and error types**. With score alone, both simulated players get identical forecasts. With timing data, the model predicts different benefits for each player. In fresh trials, player 100 benefited more from an earlier cue, while player 106 had a near tie.

The profiler predicted the larger benefit or a tie in **78.54%** of held-out Q-learning runs. Score alone achieved **41.25%**. The agents practiced both conditions. These results describe simulated gameplay. Human validation is pending.

| Research question | Evidence |
| --- | --- |
| When does a player commit to a lane? | [Learned and optimal policies](artifacts/figures/rl_policy_heatmap.png) · [Q-learning experiment](notebooks/04_rl_policy.ipynb) |
| Can timing reveal cue reliability and motor variability? | [Profile recovery](notebooks/05_bound_recovery.ipynb) · [Test errors](artifacts/metrics/bound_recovery.csv) |
| Would dedicated calibration notes help separate these parameters? | [Calibration experiment](notebooks/09_parameter_identifiability.ipynb) · [Uncertainty heatmaps](artifacts/figures/calibration_ambiguity.png) · [Joint ABC posterior](artifacts/figures/calibration_posterior.png) |
| Which change helps each player more? | [Held-out predictions](notebooks/06_transfer.ipynb) · [Predicted and observed gains](artifacts/figures/rl_transfer.png) |
| When does a forecast cost the player points? | [Failure analysis](notebooks/08_failure_analysis.ipynb) · [Confusion matrix](artifacts/figures/rl_confusion_matrix.png) · [Threshold sensitivity](artifacts/figures/rl_sensitivity.png) |

[Run locally](#run-the-demo) · [Timing results](#held-out-results) · [Pilot protocol](pilot/README.md#protocol) · [Participant information](https://two-lane-timing-pilot.vercel.app/research-information)

Public practice and [Night Rush Arcade](https://two-lane-timing-pilot.vercel.app/arcade) keep gameplay on your device. If you have a study invitation, use it before practicing. The [Journey study](pilot/README.md#step-22--common-journey-link) asks separately for permission to use eligible sessions for training or held-out validation.

## Timing simulator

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

In **Timing simulator**, each player gets 100 simulated taps with a fixed random seed. The sliders change the distribution of those taps. A negative bias means early taps. Variability is the standard deviation of tap offsets.

**Player profiles** compares matched runs from the first seed and first run of each test profile. The default pair has the closest shared score to the median. Change the profiler input to compare raw MLP estimates and separate ABC intervals. In **RL policy**, select a task condition to see the same players' learned actions. The profiler input only changes estimates and forecasts.

**Failure analysis** recomputes the confusion matrix, individual disagreements and regret for either model at thresholds from 0 to 4 pp. Switch the chart to **Cost by type** to inspect the consequences of each error. The headline always reports timing-based agreement at the original 2 pp threshold.

**Calibration** compares four 100-note designs. Select a profile and run to inspect estimates and uncertainty. The joint posterior uses one fixed example, profile 113, so the same run can be compared across designs. Expand the design comparison for paired uncertainty intervals. **Methods** explains the evaluation and its limitations. The app reads saved synthetic results and needs no training or participant data.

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

## Two-lane rhythm environment

The [two-lane task](src/esports_profiling/rl/env.py) simulates one note per episode. A player can wait 20 ms for another noisy cue or commit to a left or right press. A correct press earns 1 if it lands within the inclusive hit window. All other rewards are zero. Waiting leaves less time for the movement, whose lognormal delay averages 100 ms.

After the editable install above, run the fixed-rule example from the repository root.

```powershell
python -m esports_profiling.rl.env
python -m unittest discover -s tests -p test_rhythm_env.py -v
```

With the [default settings](configs/rl.toml), the rule waits for a two-vote lead or until 80 ms remain. Evidence counts right cues minus left cues.

| Time to beat | Evidence | Action | Reward |
| ---: | ---: | --- | ---: |
| 120 ms | −1 | Wait | 0 |
| 100 ms | 0 | Wait | 0 |
| 80 ms | +1 | Press right | 1 |

The first cue pointed left. Two more cues reversed the decision. The right press landed 31.13 ms late, inside the ±50 ms window. Set `known_lane = true` to provide perfect cues while keeping movement noise.

`RhythmEnv.reset()` returns the first observation. Pass only that observation to the policy. Each `step("wait" | "left" | "right")` returns the next observation, reward and completion flag. After the episode, collect `env.gameplay` and `env.internals` before resetting. The example writes these rows to `data/synthetic/rl/trace_gameplay.csv` and `trace_internals.csv`. Keep simulator internals out of inference inputs. The example uses a fixed rule. RL training is a separate experiment.

## Two-lane Q-learning pilot

Can players learn when to stop gathering evidence? Each [Q-learning agent](src/esports_profiling/rl/agent.py) trained for 60,000 notes across three task conditions. The pilot used 11 synthetic profiles, three training seeds per profile and separate random streams for calibration, training and evaluation. Each method played 3,000 fresh notes per profile, seed and condition.

| Policy | Observed hit rate | Expected hit rate | Gap to optimum (pp) |
| --- | ---: | ---: | ---: |
| Fixed, press at 100 ms | 69.89% | 69.82% | 4.82 |
| Shared threshold | 73.40% | 73.33% | 1.31 |
| Individually tuned threshold | 73.67% | 73.59% | 1.05 |
| Q-learning | 73.69% | 73.58% | 1.07 |
| Optimal policy | 74.67% | 74.64% | 0.00 |

The [dynamic programming reference](src/esports_profiling/rl/oracle.py) integrates over the noisy cues and delay distribution for each frozen policy. Its optimal policy knows the profile and sees the same evidence as the learner. Gaps use unrounded expectations. The tuned rule and Q-learning were nearly tied. The mean Q-learning gap met the 3 percentage point target, although 10 of 99 comparisons exceeded it. The largest gap was 5.75 points for G3 with the wider window and seed 7.

The two illustrative players had similar expected hit rates under the standard condition (A 70.96%, B 70.74%). Increasing preview from 120 to 300 ms helped A by 13.58 points. Widening the window from ±50 to ±75 ms helped B by 13.83 points. These are practiced conditions for simulated agents. Inferring unknown player parameters is a separate experiment.

![Actions learned by players A and B alongside their optimal policies](artifacts/figures/rl_policy_heatmap.png)

[Training rewards](artifacts/figures/rl_training.png) · [Gaps by profile and seed](artifacts/figures/rl_gap_by_seed.png) · [Full comparison](artifacts/metrics/rl_comparison.csv) · [Q values and visits](artifacts/checkpoints/rl_policies.csv)

To reproduce the pilot from the project root, install the EDA dependencies above and run

```powershell
python -m esports_profiling.rl.pilot
python -m jupyter lab notebooks/04_rl_policy.ipynb
```

Run all notebook cells to regenerate the figures. The notebook also works with the committed CSVs alone.

## Player profile recovery

Can the profiler infer how reliably a player reads a lane cue and how precisely they time a press? We trained 242 Q-learning policies for 121 synthetic profiles. A 7 × 7 grid supplied 49 training profiles. Each grid cell supplied a separate validation and test profile with intermediate parameters. Both policy seeds and all 20 repeats per seed stayed in the same split. The 36 test profiles contributed 1,440 runs per design and budget.

All calibration notes used a 120 ms preview and a ±50 ms window. The profiler saw only gameplay summaries. Validation favored keeping all notes in the two-lane task over replacing 20% with a known-lane control. The selected MLP used hit, wrong-lane, omission, early and late rates plus the quartiles and SD of signed press offsets.

| Notes | Cue MAE (pp) | Motor SD MAE (ms) | Cue RMSE (pp) | Motor SD RMSE (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 4.17 | 4.97 | 5.36 | 6.35 |
| 50 | 3.12 | 3.65 | 3.97 | 4.82 |
| 100 | 2.40 | 2.64 | 3.03 | 3.57 |

At 100 notes, the hit-only MLP had errors of 5.39 percentage points and 9.73 ms. Adding event rates accounted for most of the cue improvement. Adding timing summaries to event rates reduced motor MAE by another 1.40 ms (95% paired profile bootstrap interval 1.16–1.62 ms). Each point below represents one run. Open circles show the averages per profile.

![Recovery of hidden cue reliability and movement variability and the joint distribution of errors](artifacts/figures/bound_recovery.png)

The [notebook](notebooks/05_bound_recovery.ipynb) compares the training median, nearest simulated profile, rejection ABC and MLP. With 100 two-lane notes and timing summaries, nominal 90% ABC intervals covered 95.9% of true cue probabilities and 85.8% of motor SDs. Treat these as approximate intervals. The regressors report raw predictions, which can fall outside the simulated ranges. The experiment measures recovery in a shared simulator and does not validate human profiles.

[Errors by budget](artifacts/figures/bound_budget.png) · [Test metrics](artifacts/metrics/bound_recovery.csv) · [Validation](artifacts/metrics/bound_validation.csv) · [Bootstrap differences](artifacts/metrics/bound_bootstrap.csv) · [ABC coverage](artifacts/metrics/bound_coverage.csv)

To regenerate the study with the EDA dependencies installed, run

```powershell
python -m esports_profiling.rl.rollouts
python -m esports_profiling.rl.infer
python -m jupyter lab notebooks/05_bound_recovery.ipynb
```

The first command trains fresh policies and writes calibration notes and frozen actions under `data/synthetic/rl/`. The second saves 12 MLPs in `artifacts/checkpoints/rl_recovery.pt` and per-run estimates in `artifacts/metrics/bound_predictions.csv`. The notebook runs from the saved CSVs without retraining.

## Parameter identifiability and calibration

Can dedicated calibration trials help separate cue reliability from motor variability? We kept the total at 100 notes and replaced 20 standard notes per probe. The known-lane probe provides perfect cues and uses a fixed press rule. The noisy probe independently reverses each cue with 20% probability while retaining the original Q-learning policy. All four MLPs target the original player parameters.

| Design | Standard / known / noisy notes | Cue MAE (pp) | Motor SD MAE (ms) | Broad ABC intervals |
| --- | ---: | ---: | ---: | ---: |
| Gameplay only | 100 / 0 / 0 | 2.40 | 2.64 | 41.25% |
| Known lane | 80 / 20 / 0 | 2.66 | 2.61 | 67.57% |
| Noisy cue | 80 / 0 / 20 | 2.60 | 2.81 | 73.19% |
| Combined | 60 / 20 / 20 | 2.90 | 2.70 | 78.61% |

The same 36 held-out simulated profiles contributed 1,440 runs per design. The known-lane probe changed motor MAE by −0.027 ms (95% paired profile bootstrap interval −0.139 to +0.092 ms) and increased cue MAE by 0.264 pp. None of these substitutions demonstrated an improvement on both parameters.

![Paired change in recovery error for three calibration designs](artifacts/figures/calibration_effects.png)

The last column counts runs where either 90% rejection ABC interval spans at least 20 pp of cue reliability or 25 ms of motor SD. Width depends on the prior grid, summary features and acceptance rule. The [notebook](notebooks/09_parameter_identifiability.ipynb) reports coverage alongside width and shows several parameter pairs consistent with one difficult run. These diagnostics concern practical recovery within the simulator. Human validation remains pending.

[Four-design summary](artifacts/metrics/calibration_summary.csv) · [Paired test runs](artifacts/metrics/calibration_runs.csv) · [Example posterior mass](artifacts/metrics/abc_posterior.csv)

Open the notebook directly with the saved CSVs. To regenerate the tables, use the EDA environment above and run the following commands from the project root. Skip the first command if the original recovery archive and frozen actions are already available. The experiment leaves the deployed checkpoint unchanged.

```powershell
python -m esports_profiling.rl.rollouts
python -m esports_profiling.rl.identifiability
python -m jupyter lab notebooks/09_parameter_identifiability.ipynb
```

## Predicting intervention gains

Which change helps a player more, showing the cue earlier (120 → 300 ms) or widening the scoring window (±50 → ±75 ms)? Each prediction used only 100 standard notes. Both changes were familiar to the simulated players. The profiler saw no intervention outcomes for the test players before forecasting.

The [evaluation](src/esports_profiling/rl/evaluate.py) saved forecasts before playing 10,000 fresh notes per condition and frozen policy. It covered all 36 held-out profiles, with two policies per profile and 20 separate calibration runs per policy. The population baseline averages the 98 training policies. Both MLP approaches use the simulator's optimal policy at the inferred profile to compute expected gains.

| Predictor | Gain MAE (pp) | Decision agreement | Mean regret (pp) |
| --- | ---: | ---: | ---: |
| Population average | 3.50 | 30.56% | 2.73 |
| Score only | 3.10 | 41.25% | 2.00 |
| Timing and error types | 1.56 | 78.54% | 0.31 |

Agreement counts longer preview, wider window and ties as separate outcomes. Differences up to 2 percentage points count as ties. Regret measures the hit rate lost relative to the better change, averaging the two losses for a predicted tie. Timing reduced gain MAE by 1.53 pp over score alone (95% paired profile bootstrap interval 1.00–2.10 pp).

![Predicted and observed gains for the held-out Q-learning players](artifacts/figures/rl_transfer.png)

When players followed a fixed majority-vote rule, timing-based MAE rose to 3.23 pp. The same profiler still beat score alone (4.79 pp), but the improvement in decision agreement was inconclusive. These results concern simulated strategies. Human transfer remains untested.

[Baseline forecasts](artifacts/metrics/rl_forecasts.csv) · [All outcomes](artifacts/metrics/rl_transfer.csv) · [Intervals and paired differences](artifacts/metrics/rl_transfer_summary.csv) · [Strategy comparison](artifacts/figures/rl_transfer_comparison.png)

After the recovery pipeline, run the commands below. The [notebook](notebooks/06_transfer.ipynb) can also run directly from the saved CSVs and configuration.

```powershell
python -m esports_profiling.rl.evaluate
python -m jupyter lab notebooks/06_transfer.ipynb
```

## Failure analysis and tie sensitivity

At the original 2 percentage point (pp) threshold, the timing model disagreed with the observed label in **309 of 1,440** simulated Q-learning runs. These are repeated decisions from 36 held-out profiles, with two policies per profile and 20 calibration runs per policy.

| Disagreement | Decisions | Mean hit rate lost (pp) |
| --- | ---: | ---: |
| Model predicted a tie despite a clear winner | 158 | 1.73 |
| Model chose a winner despite an observed tie | 146 | 0.16 |
| Model chose the opposite intervention | 5 | 4.23 |

![Observed outcomes against timing forecasts and mean regret by disagreement type](artifacts/figures/rl_confusion_matrix.png)

Player 106 illustrates why a label mismatch can cost nothing. The wider window improved hit rate by 11.57 pp and the longer preview by 11.03 pp. The model chose the wider window. It earned the larger gain, but the 0.54 pp gap counted as a tie.

The timing model beat score alone on agreement and mean regret at every tested threshold from 0 to 4 pp. Widening the threshold from 2 to 4 pp raised agreement from 78.54% to 85.35% while **increasing** mean regret from 0.31 to 0.49 pp. A forecast tie splits the choice evenly, so it can lose points even when the labels agree. This exploratory sweep keeps the original forecasts and outcomes fixed.

![Agreement and regret across five tie thresholds](artifacts/figures/rl_sensitivity.png)

To regenerate the figures and tables, run these commands from the project root and execute all cells in [08_failure_analysis.ipynb](notebooks/08_failure_analysis.ipynb). The notebook uses saved transfer results and needs no retraining or participant data.

```powershell
python -m pip install -e ".[eda]"
python -m jupyter lab notebooks/08_failure_analysis.ipynb
```

[Matrix counts](artifacts/metrics/rl_confusion_matrix.csv) · [Individual disagreements](artifacts/metrics/rl_failure_cases.csv) · [Sensitivity results](artifacts/metrics/rl_sensitivity.csv)

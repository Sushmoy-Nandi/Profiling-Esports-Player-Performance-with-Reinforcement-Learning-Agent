# Same score, different players · Project links

[Public demos](#public-demos) · [Notebooks](#research-notebooks) · [Code and results](#code-and-results) · [Study documents](#study-documents) · [Project management](#project-management)

## Public demos

| Open | What to try |
| --- | --- |
| [Rhythm Game AI · Showcase](https://rhythm-game-ai-sushmoy.vercel.app/showcase) | Play 20 notes or watch the agent. Sharing is optional for each human round and separate from research. |
| [Streamlit · Same score, different players](https://same-score-different-players.streamlit.app/) | Open **Player profiles** to compare forecasts for two simulated players who both hit 69 of 100 notes. |
| [Timing Lab · Beat Journey](https://two-lane-timing-pilot.vercel.app/) | Try the two-lane task with F and J on a desktop keyboard. Public practice keeps gameplay on the device. |
| [Night Rush Arcade](https://two-lane-timing-pilot.vercel.app/arcade) | Play a shorter rhythm game with a keyboard or touch controls. Arcade scores stay on the device. |
| [GitHub repository](https://github.com/Sushmoy-Nandi/Profiling-Esports-Player-Performance-with-Reinforcement-Learning-Agent) | Read the [research overview](README.md), inspect the experiments or [run the demo locally](README.md#run-the-demo). |

**For a research presentation**, start with the Streamlit comparison, show the [policy heatmap](artifacts/figures/rl_policy_heatmap.png), then compare [forecasts with observed gains](artifacts/figures/rl_transfer.png). The RL results come from simulated players. Human validation is pending.

## Research notebooks

| Notebook | Question |
| --- | --- |
| [01 · Human timing](notebooks/01_timing_eda.ipynb) | How early or late did people tap in the GEM experiment? |
| [02 · Statistical baseline vs MLP](notebooks/02_baseline_vs_mlp.ipynb) | How accurately can each method recover timing bias and variability? |
| [03 · Robustness](notebooks/03_robustness.ipynb) | What changes with 25, 50 or 100 trials and different hit windows? |
| [04 · Q-learning](notebooks/04_rl_policy.ipynb) | When does a learned policy wait for another cue or commit to a lane? |
| [05 · Profile recovery](notebooks/05_bound_recovery.ipynb) | Can the model recover cue reliability and motor variability? |
| [06 · Transfer evaluation](notebooks/06_transfer.ipynb) | Which players benefit more from earlier cues or a wider hit window? |
| [08 · Failure analysis](notebooks/08_failure_analysis.ipynb) | Which disagreements cost points, and how does the tie threshold affect the result? |
| [09 · Parameter identifiability](notebooks/09_parameter_identifiability.ipynb) | Can known-lane or noisy cues separate perceptual and motor limits within 100 notes? |

**Human reference data** · [GEM Experiment 1 CSV at the revision used here](https://github.com/janatalab/GEM-Experiments-POC/blob/479205607a3b0526c129afac0521347404154114/Data/one_all.csv) · [GEM paper](https://doi.org/10.3389/fnhum.2022.916551) · [Download script](scripts/download_data.py)

## Code and results

| Area | Resources |
| --- | --- |
| Implementation | [ML and RL source](src/esports_profiling/) · [RL environment and agents](src/esports_profiling/rl/) · [Experiment settings](configs/) |
| Training | [Scripts](scripts/) · [Human adaptation](scripts/train_adaptation.py) · [Validation](scripts/validate_adaptation.py) |
| Saved models | [All checkpoints](artifacts/checkpoints/) · [Timing MLPs](artifacts/checkpoints/timing_mlps.pt) · [Profile recovery model](artifacts/checkpoints/rl_recovery.pt) · [Q-tables](artifacts/checkpoints/rl_policies.csv) |
| Results | [Metrics](artifacts/metrics/) · [Figures](artifacts/figures/) · [Transfer results by run](artifacts/metrics/rl_transfer.csv) |
| Applications | [Streamlit app](app/demo.py) · [Pilot game](pilot/) · [FastAPI backend](pilot/online/main.py) |
| Reproducibility | [Tests](tests/) · [GitHub Actions runs](https://github.com/Sushmoy-Nandi/Profiling-Esports-Player-Performance-with-Reinforcement-Learning-Agent/actions) · [CI workflow](.github/workflows/pilot-ci.yml) |

## Study documents

| Participant resource | English | বাংলা |
| --- | --- | --- |
| Study information | [Read the guide](https://two-lane-timing-pilot.vercel.app/research-information) | [গবেষণার তথ্য](https://two-lane-timing-pilot.vercel.app/research-information?lang=bn) |
| Consent form | [Review the choices](https://two-lane-timing-pilot.vercel.app/consent) | [সম্মতিপত্র](https://two-lane-timing-pilot.vercel.app/consent?lang=bn) |
| Privacy notice | [Read the notice](https://two-lane-timing-pilot.vercel.app/privacy) | [গোপনীয়তার নীতি](https://two-lane-timing-pilot.vercel.app/privacy?lang=bn) |
| Data deletion | [Copy a private request](https://two-lane-timing-pilot.vercel.app/privacy#delete) | [তথ্য মুছে ফেলার অনুরোধ](https://two-lane-timing-pilot.vercel.app/privacy?lang=bn#delete) |

Reading these pages does not register you. Use your invitation to make consent choices. For questions or help with deletion, contact the person who invited you privately.

- **Study design** · [Research protocol](docs/ethics/research_protocol.md) · [Pilot documentation](pilot/README.md) · [All eight ethics documents](docs/ethics/)
- **Review materials** · [Self-assessment](docs/ethics/ethics_self_assessment.md) · [Blank review record](docs/ethics/review_record.md) · [Data management plan](docs/ethics/data_management_plan.md) · [Risk assessment](docs/ethics/risk_assessment.md)
- **External guidance** · [Bangladesh Bioethics Society ERC](https://erc.bioethics.org.bd/) · [ERC contact](https://erc.bioethics.org.bd/contact) · [Aalto University research ethics](https://www.aalto.fi/en/services/research-ethics-review-research-ethics-committee)

This is an independent project. The external references do not imply affiliation or ethics approval.

## Project management

These services require authorized access. Keep invitations, credentials and participant records private.

| Service | Where to go |
| --- | --- |
| [Private research dashboard](https://two-lane-timing-pilot.vercel.app/research) | Review consent, manage invitations, inspect eligible sessions and monitor model versions. |
| [Showcase Analytics](https://rhythm-game-ai-sushmoy.vercel.app/research#showcase) | Sign in to view shared classroom rounds, filter scores, inspect taps and export a CSV. |
| [Common Journey study link](pilot/README.md#step-22--common-journey-link) | In the dashboard, go to **Participant invitations → Common Journey link → Copy link**. Share the current URL privately only after review and opening registration. |
| [Individual invitations](pilot/README.md#invite-a-player) | Issue one private invitation per participant or create a device test link. |
| [Vercel project](https://vercel.com/arise-59e8/two-lane-timing-pilot) | [Deployments](https://vercel.com/arise-59e8/two-lane-timing-pilot/deployments) · [Runtime logs](https://vercel.com/arise-59e8/two-lane-timing-pilot/logs) |
| [Neon database](https://console.neon.tech/app/projects/curly-wildflower-41449331) | Manage the pilot PostgreSQL database and access settings. |
| [Streamlit Community Cloud](https://share.streamlit.io/) | Manage the public demo. |

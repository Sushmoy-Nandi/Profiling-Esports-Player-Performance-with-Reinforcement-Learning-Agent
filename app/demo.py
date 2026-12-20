"""Compare simulated rhythm players using the trained timing models."""

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esports_profiling.baseline import fit_offsets, fit_rates, gaussian_grid
from esports_profiling.evaluate import predict
from esports_profiling.features import timing_features
from esports_profiling.model import input_tensor
from esports_profiling.simulate import BIAS_RANGE_MS, SD_RANGE_MS
from esports_profiling.train import CHECKPOINT
from esports_profiling.rl.dashboard import load_results, render_profiles, render_policy, render_methods
from esports_profiling.rl.experiments_ui import render_failures, render_calibration

TRIALS = 100
WINDOW = 50
PRESETS = {"A": (-56, 16, 19), "B": (58, 73, 17)}
COLORS = {"A": "#116C86", "B": "#AC4926"}
INPUTS = {"Hit rate": "hit_rate", "Hits and early / late misses": "grouped_rates",
          "All tap offsets": "offsets_ms"}


@st.cache_resource
def load_models():
    return torch.load(ROOT / CHECKPOINT, map_location="cpu", weights_only=True)["models"]


def reset_players():
    for player, (bias, sd, _) in PRESETS.items():
        st.session_state[f"bias_{player}"] = bias
        st.session_state[f"sd_{player}"] = sd


def histogram(counts, color, edges, max_count):
    bins = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "taps": counts})
    x_scale = alt.Scale(domain=[int(edges[0]), int(edges[-1])], nice=False)
    zone = alt.Chart(pd.DataFrame({"start": [-WINDOW], "end": [WINDOW]})).mark_rect(
        color="#DAE9E7"
    ).encode(x=alt.X("start:Q", scale=x_scale), x2="end:Q")
    bars = alt.Chart(bins[bins.taps > 0]).mark_rect(color=color, stroke="white", strokeWidth=0.6).encode(
        x=alt.X("start:Q", title="Tap offset (ms)", scale=x_scale, axis=alt.Axis(tickCount=6)),
        x2="end:Q",
        y=alt.Y("taps:Q", title="Taps", scale=alt.Scale(domain=[0, max_count])),
        y2=alt.datum(0),
        tooltip=[alt.Tooltip("start:Q", title="From (ms)"), alt.Tooltip("end:Q", title="To (ms)"),
                 alt.Tooltip("taps:Q", title="Taps")],
    )
    beat = alt.Chart(pd.DataFrame({"beat": [0]})).mark_rule(
        color="#172F42", strokeDash=[4, 3]
    ).encode(x="beat:Q")
    return (zone + bars + beat).properties(height=170).configure_view(stroke=None)


st.set_page_config(page_title="Timing Lab · Same score, different players", layout="wide")
st.html(ROOT / "app/style.css")
repo = "https://github.com/Sushmoy-Nandi/Profiling-Esports-Player-Performance-with-Reinforcement-Learning-Agent"
artifacts = ROOT / "artifacts"
results, actions, summary, runs = load_results(artifacts)
timing = runs[runs.method == "timing"]
st.html(f"""
<div class="mast">
  <div class="brand">
    <span class="mark" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>
    Timing Lab<small>Simulated player study</small>
  </div>
  <div class="external">
    <a href="{repo}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
    <a href="https://two-lane-timing-pilot.vercel.app/" target="_blank" rel="noopener noreferrer">
      Play game</a>
  </div>
</div>
<div class="banner">
  <div><h1>Same score, different players<span>.</span></h1>
    <p>Can timing reveal which game change helps each player?</p></div>
  <div class="numbers">
    <div><strong>{timing.profile.nunique()}</strong><small>Test profiles</small></div>
    <div><strong>{len(timing):,}</strong><small>Test runs</small></div>
    <div title="Timing model, 2 pp tie threshold"><strong>{timing.agreement_pct.mean():.2f}%</strong><small>Agreement · 2 pp</small></div>
  </div>
</div>
""")
profiles_tab, policy_tab, errors_tab, calibration_tab, timing_tab, methods_tab = st.tabs(
    ["Player profiles", "RL policy", "Failure analysis", "Calibration", "Timing simulator", "Methods"])
with profiles_tab:
    selected = render_profiles(results)
with policy_tab:
    render_policy(actions, selected)
with errors_tab:
    render_failures(runs, artifacts / "metrics")
with calibration_tab:
    render_calibration(artifacts / "metrics")
with timing_tab:
    st.subheader("Two ways to miss the beat", anchor=False)
    st.write("Adjust each player’s timing. A tap scores a hit within 50 ms of the beat in either direction.")
    st.caption("100 simulated taps per player · Negative bias means early taps · Higher variability means less consistent timing")

    if "bias_A" not in st.session_state:
        reset_players()

    panels = st.columns(2, gap="medium", border=True)
    headers = []
    parameters = []
    samples = []
    for panel, (player, (_, _, seed)) in zip(panels, PRESETS.items()):
        with panel:
            headers.append(st.empty())
            left, right = st.columns(2)
            bias = left.slider("Timing bias", *BIAS_RANGE_MS, key=f"bias_{player}", format="%d ms")
            sd = right.slider("Variability", *SD_RANGE_MS, key=f"sd_{player}", format="%d ms")
            parameters.append((bias, sd))
            # Fixed random draws keep slider changes comparable.
            samples.append(np.random.default_rng(seed).normal(bias, sd, TRIALS))

    offsets = np.stack(samples)
    features = timing_features(offsets, WINDOW)
    limit = max(150, int(np.ceil(np.abs(offsets).max() / 50)) * 50)
    edges = np.arange(-limit, limit + 10, 10)
    counts = np.stack([np.histogram(taps, bins=edges)[0] for taps in offsets])
    for i, player in enumerate(PRESETS):
        hits, early, late = np.rint(features["grouped_rates"][i] * TRIALS).astype(int)
        color = COLORS[player]
        headers[i].html(f'<div class="player" style="color:{color}"><strong>Player {player}</strong>'
                        f'<b>{hits}% hit rate</b><span>{early} early · {late} late misses</span></div>')
        panels[i].altair_chart(histogram(counts[i], color, edges, int(counts.max())), width="stretch")

    note, reset = st.columns([4, 1], vertical_alignment="center")
    note.caption("The shaded region marks the hit window. The dashed line marks the beat.")
    reset.button("Reset players", key="reset", on_click=reset_players, width="stretch")

    st.subheader("What can the model recover?", anchor=False)
    choice = st.radio("Data available to each estimator", list(INPUTS), index=2, horizontal=True, key="timing_input")
    key = INPUTS[choice]
    if key == "offsets_ms":
        baseline = fit_offsets(offsets)
        st.caption("The baseline uses the sample mean and standard deviation. The MLP sees all 100 sorted tap offsets.")
    else:
        baseline = fit_rates(features[key], TRIALS, *gaussian_grid(WINDOW))
        if key == "hit_rate":
            st.caption("Early and late biases of the same size give equal hit probabilities. The symmetric grid averages to zero bias.")
        else:
            st.caption("The baseline fits a Gaussian to the three counts. Separate miss rates preserve which side of the beat each miss fell on.")
    mlp = predict(input_tensor(features, key, slice(None)), load_models()[key])
    rows = []
    for i, player in enumerate(PRESETS):
        for j, label in enumerate(("Bias", "Variability")):
            rows.append((f"Player {player}", label, parameters[i][j], baseline[i, j], mlp[i, j]))
    table = pd.DataFrame(rows, columns=["Player", "Parameter", "Simulated (ms)", "Baseline (ms)", "MLP (ms)"])
    st.dataframe(table.round(1), hide_index=True, width="stretch")
    st.caption("Estimates use a single simulated run. The research results cover 500 held-out players.")

with methods_tab:
    render_methods(summary, repo)

st.divider()
st.caption(f"Timing Lab · Independent simulation study by Sushmoy Nandi · [Source and results]({repo})")

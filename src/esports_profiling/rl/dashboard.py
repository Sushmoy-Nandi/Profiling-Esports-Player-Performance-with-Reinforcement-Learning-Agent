"""Compare measured outcomes for held-out Q-learning players."""

from itertools import combinations

import altair as alt
import pandas as pd
import streamlit as st


LABELS = {"preview": "Longer preview", "wide": "Wider window", "tie": "Tie"}
CONDITIONS = {"Standard": (120, 50), "Longer preview": (300, 50), "Wider window": (120, 75)}


@st.cache_data
def load_results(artifacts):
    metrics = artifacts / "metrics"
    runs = pd.read_csv(metrics / "rl_transfer.csv")
    runs = runs[(runs.player == "q") & (runs.method != "population")]
    first = runs.sort_values(["profile", "seed", "repeat"]).drop_duplicates(["profile", "method"])
    bounds = pd.read_csv(metrics / "bound_predictions.csv").query("notes == 100")
    joined = first.merge(bounds.rename(columns={"input": "method"}),
                         on=["profile", "seed", "repeat", "method"], validate="one_to_one")
    actions = pd.read_csv(artifacts / "checkpoints/rl_test_actions.csv")
    summary = pd.read_csv(metrics / "rl_transfer_summary.csv")
    return joined, actions, summary


def gain_chart(row):
    rows = [(LABELS[k], label, getattr(row, f"{field}_{k}"))
            for k in ("preview", "wide") for label, field in [("Forecast", "pred"), ("Observed", "actual")]]
    source = pd.DataFrame(rows, columns=["Change", "Result", "Gain"])
    chart = alt.Chart(source).encode(
        x=alt.X("Gain:Q", title="Hit rate gain (percentage points)", scale=alt.Scale(domain=[-2, 20])),
        y=alt.Y("Change:N", title=None, axis=alt.Axis(labelLimit=115)),
        yOffset=alt.YOffset("Result:N"),
        tooltip=["Change", "Result", alt.Tooltip("Gain:Q", format="+.2f", title="Gain (pp)")],
    )
    bars = chart.mark_bar(size=14, cornerRadiusEnd=3).encode(
        color=alt.Color("Result:N", scale=alt.Scale(domain=["Forecast", "Observed"],
                         range=["#5380AD", "#00786D"]), legend=alt.Legend(orient="top", title=None)))
    text = chart.mark_text(align="left", dx=5, color="#173248", fontSize=12).encode(
        text=alt.Text("Gain:Q", format="+.1f"))
    return (bars + text).properties(height=235).configure_view(stroke=None)


def policy_chart(actions, row, condition):
    preview, window = CONDITIONS[condition]
    data = actions[(actions.profile == row.profile) & (actions.seed == row.seed) &
                   (actions.window_ms == window)].copy()
    # Preview lengths share a table. Only one evidence parity is possible per time step.
    cues = (preview - data.remaining_ms) // 20 + 1
    data = data[(data.remaining_ms <= preview) & (data.remaining_ms >= 0) &
                (data.evidence.abs() <= cues) & ((cues - data.evidence) % 2 == 0)]
    return alt.Chart(data).mark_rect(cornerRadius=2).encode(
        x=alt.X("remaining_ms:O", sort="descending", title="Time to beat (ms)",
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("evidence:O", sort="descending", title="Right cues − left cues"),
        color=alt.Color("action:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["wait", "left", "right"],
                                        range=["#CADAE5", "#00786D", "#C65325"])),
        tooltip=[alt.Tooltip("remaining_ms:O", title="ms left"), "evidence", "action"]
    ).properties(height=440 if preview == 300 else 330).configure_view(stroke=None)


def render_rl(artifacts):
    results, actions, summary = load_results(artifacts)
    st.subheader("Which change helps each player?", anchor=False)
    st.write("Two simulated players hit the same number of notes. Give them more time to see "
             "the target or more time to land the press.")
    first = results[results.method == "timing"]
    pairs = {f"{score:.0f} hits · {a} & {b}": (a, b)
             for score, group in first.groupby("baseline_pct")
             for a, b in combinations(sorted(group.profile), 2)}
    scores = first.set_index("profile").baseline_pct
    default = min(pairs, key=lambda label: abs(scores.loc[pairs[label][0]] - scores.median()))
    left, right = st.columns([2, 3])
    pair = left.selectbox("Matched runs · 100 notes", list(pairs), index=list(pairs).index(default))
    mode = right.radio("Profiler input", ["Score only", "Timing and error types"], index=1, horizontal=True)
    method = "hit" if mode == "Score only" else "timing"
    selected = results[results.method == method].set_index("profile", drop=False).loc[list(pairs[pair])]
    st.caption("Preview increases from 120 to 300 ms. The hit window widens from ±50 to ±75 ms. "
               "Gains within 2 percentage points of each other count as a tie.")
    profiles = []
    for panel, row in zip(st.columns(2, border=True), selected.itertuples()):
        with panel:
            st.markdown(f"**Player {row.profile}** · {row.baseline_pct:.0f}% hit rate")
            st.altair_chart(gain_chart(row), width="stretch")
            st.markdown(f"Forecast **{LABELS[row.choice]}** · Observed **{LABELS[row.winner]}**")
        flag = "Uncertain" if row.uncertain else "Narrower"
        profiles.extend([
            [row.profile, "Cue reliability", f"{row.cue_pp:.1f}%", f"{row.mlp_cue_pp:.1f}%",
             f"{row.low_cue_pp:.1f}–{row.high_cue_pp:.1f}%", flag],
            [row.profile, "Motor SD", f"{row.motor_ms:.1f} ms", f"{row.mlp_motor_ms:.1f} ms",
             f"{row.low_motor_ms:.1f}–{row.high_motor_ms:.1f} ms", flag],
        ])
    st.caption("Forecasts use the first 100-note run. Observed gains use 10,000 fresh notes per condition, "
               "including a fresh standard run. Both changes were practiced by the agents.")
    st.subheader("What the profiler inferred", anchor=False)
    st.dataframe(pd.DataFrame(profiles, columns=["Player", "Parameter", "Simulator", "MLP estimate",
                                                 "90% ABC interval", "Profile"]),
                 hide_index=True, width="stretch")
    st.caption("Cue reliability is the chance of reading a lane correctly. Motor SD measures variation in "
               "press delay. The ABC intervals come from a separate simulation-based estimator. "
               "A profile is uncertain if either interval spans at least 20 percentage points or 25 ms. "
               "On held-out timing runs, coverage was 95.9% for cues and 85.8% for motor SD.")
    st.subheader("When the agents press", anchor=False)
    condition = st.radio("Task condition", list(CONDITIONS), horizontal=True)
    st.caption("Read left to right. Each colored cell shows the action learned for that time and cue balance. "
               "Blank cells are unreachable or unvisited. The profiler never sees this evidence.")
    for panel, row in zip(st.columns(2), selected.itertuples()):
        with panel:
            st.markdown(f"**Player {row.profile}**")
            st.altair_chart(policy_chart(actions, row, condition), width="stretch")
    with st.expander("How well did this work across all 36 test profiles?"):
        stats = summary[(summary.player == "q") & summary.method.isin(["population", "hit", "timing"])]
        table = stats.pivot(index="method", columns="metric", values="mean")
        table = table.loc[["population", "hit", "timing"], ["mae_pp", "agreement_pct", "regret_pp"]]
        table.index = ["Population average", "Score only", "Timing and error types"]
        table.columns = ["Gain error (pp)", "Agreement (%)", "Regret (pp)"]
        st.dataframe(table.round(2), width="stretch")
        st.write("Regret measures the hit rate lost by choosing the less useful change. The model "
                 "assumes optimal decisions. Gain error rose to 3.23 pp for players following a "
                 "fixed rule. These results cover simulated players only.")

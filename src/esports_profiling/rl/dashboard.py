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
    return joined, actions, summary, runs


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
    bars = chart.mark_bar(size=15, cornerRadiusEnd=4).encode(
        color=alt.Color("Result:N", scale=alt.Scale(domain=["Forecast", "Observed"],
                         range=["#5075CA", "#008477"]), legend=alt.Legend(orient="top", title=None)))
    text = chart.mark_text(align="left", dx=5, color="#173248", fontSize=12).encode(
        text=alt.Text("Gain:Q", format="+.1f"))
    return (bars + text).properties(height=226).configure_view(stroke=None).configure_axis(
        labelFontSize=12, labelColor="#38516A", titleColor="#38516A", gridColor="#E6ECF2")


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
                axis=alt.Axis(labelAngle=0, labelOverlap=True)),
        y=alt.Y("evidence:O", sort="descending", title="Right cues − left cues"),
        color=alt.Color("action:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["wait", "left", "right"],
                                        range=["#CADAE5", "#00786D", "#C65325"])),
        tooltip=[alt.Tooltip("remaining_ms:O", title="ms left"), "evidence", "action"]
    ).properties(height=440 if preview == 300 else 330).configure_view(stroke=None)


def render_profiles(results):
    first = results[results.method == "timing"]
    pairs = {f"{score:.0f} hits · {a} & {b}": (a, b)
             for score, group in first.groupby("baseline_pct")
             for a, b in combinations(sorted(group.profile), 2)}
    scores = first.set_index("profile").baseline_pct
    default = min(pairs, key=lambda label: abs(scores.loc[pairs[label][0]] - scores.median()))
    left, right = st.columns([2, 3])
    pair = left.selectbox("Matched players · 100 notes", list(pairs), index=list(pairs).index(default), key="pair")
    mode = right.radio("Profiler input", ["Score only", "Timing and error types"], index=1,
                       horizontal=True, key="profiler")
    method = "hit" if mode == "Score only" else "timing"
    selected = results[results.method == method].set_index("profile", drop=False).loc[list(pairs[pair])]
    profiles = []
    for i, (panel, row) in enumerate(zip(st.columns(2, border=True), selected.itertuples())):
        with panel:
            st.html(f"""
            <div class="player">
              <div class="identity"><i class="{'second' if i else 'first'}">{'AB'[i]}</i>
                <div><strong>Player {row.profile}</strong><small>Simulated Q-learning agent</small></div></div>
              <div class="score"><b>{row.baseline_pct:.0f}%</b><span>Hit rate</span></div>
            </div>""")
            st.altair_chart(gain_chart(row), width="stretch")
            st.html(f"""
            <div class="outcome">
              <div><small>Forecast</small><b>{LABELS[row.choice]}</b></div>
              <div><small>Observed</small><b class="{'good' if row.choice == row.winner else 'different'}">{LABELS[row.winner]}</b></div>
              <div><small>Hit rate lost</small><b>{row.regret_pp:.2f} pp</b></div>
            </div>""")
        flag = "Uncertain" if row.uncertain else "Narrower"
        profiles.extend([
            [row.profile, "Cue reliability", f"{row.cue_pp:.1f}%", f"{row.mlp_cue_pp:.1f}%",
             f"{row.low_cue_pp:.1f}–{row.high_cue_pp:.1f}%", flag],
            [row.profile, "Motor SD", f"{row.motor_ms:.1f} ms", f"{row.mlp_motor_ms:.1f} ms",
             f"{row.low_motor_ms:.1f}–{row.high_motor_ms:.1f} ms", flag],
        ])
    if method == "hit":
        message = "With the same hit rate, both players get identical forecasts. Switch to timing and error types to compare their individual estimates."
    else:
        notes = []
        for row in selected.itertuples():
            gap = abs(row.actual_preview - row.actual_wide)
            if row.winner == "tie":
                reason = f"the changes were only {gap:.2f} pp apart, within the 2 pp tie threshold"
            else:
                reason = f"the {LABELS[row.winner].lower()} helped more by {gap:.2f} pp"
            notes.append(f"<b>Player {row.profile}</b> · {reason}.")
        message = " ".join(notes)
    st.html(f'<div class="explain">{message}</div>')
    st.caption("Longer preview shows the cue earlier (120 → 300 ms). A wider window allows more timing error "
               "(±50 → ±75 ms). Gains within 2 percentage points (pp) count as a tie. "
               "Lost hit rate assumes an even split between changes for a forecast tie.")
    st.subheader("What the profiler inferred", anchor=False)
    st.dataframe(pd.DataFrame(profiles, columns=["Player", "Parameter", "Simulator", "MLP estimate",
                                                 "90% ABC interval", "Profile"]),
                 hide_index=True, width="stretch")
    st.caption("Cue reliability is the chance of reading a lane correctly. Motor SD measures variation in "
               "press delay. The ABC intervals come from a separate simulation-based estimator. "
               "A profile is uncertain if either interval spans at least 20 percentage points or 25 ms. "
               "On held-out timing runs, coverage was 95.9% for cues and 85.8% for motor SD.")
    return selected


def render_policy(actions, selected):
    a, b = selected.profile
    st.subheader("When do the agents commit to a lane?", anchor=False)
    st.write(f"Players **{a}** and **{b}** follow the policies they learned during training. "
             "Use Player profiles to change the pair. Switching the profiler input leaves their policies unchanged.")
    condition = st.radio("Task condition", list(CONDITIONS), horizontal=True, key="condition")
    st.caption("Read left to right. Each colored cell shows the action learned for that time and cue balance. "
               "Blank cells are unreachable or unvisited. The profiler never sees this evidence.")
    for panel, row in zip(st.columns(2), selected.itertuples()):
        with panel:
            st.markdown(f"**Player {row.profile}**")
            st.altair_chart(policy_chart(actions, row, condition), width="stretch")
    st.caption("Each wait adds 20 ms of evidence gathering. The horizontal axis counts down to the beat. "
               "The charts show decisions up through the beat.")


def render_methods(summary, repo):
    st.subheader("How the models were evaluated", anchor=False)
    st.write("The experiment trained 242 Q-learning policies across 121 simulated profiles. Each policy "
             "practiced the standard task and both changes. A neural network estimated cue reliability "
             "and movement variability from 100 standard notes. An optimal policy at those estimates "
             "then predicted how much each change would help.")
    st.write("The 36 held-out profiles each contributed two policies and 20 calibration runs per policy. "
             "The 20 runs share one evaluation of 10,000 fresh notes per condition, including standard play. "
             "The player comparison uses the first policy and first run for each profile.")
    st.subheader("Q-learning results at the original 2 pp threshold", anchor=False)
    stats = summary[(summary.player == "q") & summary.method.isin(["population", "hit", "timing"])]
    table = stats.pivot(index="method", columns="metric", values="mean")
    table = table.loc[["population", "hit", "timing"], ["mae_pp", "agreement_pct", "regret_pp"]]
    table.index = ["Population average", "Score only", "Timing and error types"]
    table.columns = ["Gain error (pp)", "Agreement (%)", "Regret (pp)"]
    st.dataframe(table.round(2), width="stretch")
    st.write("Agreement checks three labels, longer preview, wider window and tie. Regret measures "
             "the hit rate lost compared with the best observed change. Predicted ties choose each change "
             "with equal probability. The headline agreement always uses the timing model at 2 pp.")
    st.subheader("Limits of the evidence", anchor=False)
    st.write("On a separate fixed-rule strategy, timing-based gain error rose to 3.23 pp. "
             "The timing simulator is a separate Gaussian tapping experiment. All results shown here "
             "come from simulations. Validation with human players is pending.")
    st.markdown(f"[Research notebooks]({repo}/tree/main/notebooks) · [Result tables]({repo}/tree/main/artifacts/metrics) · "
                f"[Pilot protocol]({repo}/blob/main/pilot/README.md#protocol)")

"""Interactive views of the frozen transfer and calibration experiments."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from .adapt import comparison

INK = "#18354F"
TEAL = "#00786D"
BLUE = "#5075CA"
DESIGNS = {
    "gameplay": ("Gameplay only", "100 standard notes"),
    "known": ("Known lane", "80 standard + 20 perfect-cue notes"),
    "noisy": ("Noisy cue", "80 standard + 20 noisy notes"),
    "combined": ("Combined", "60 standard + 20 perfect-cue + 20 noisy notes"),
}


def figures(*items):
    cells = "".join(f"<div><small>{label}</small><strong>{value}</strong></div>" for label, value in items)
    st.html(f'<div class="figures">{cells}</div>')


def decisions(runs, method, threshold):
    data = runs.loc[runs.method == method].copy()
    actual, pred, cost = comparison(data[["pred_preview", "pred_wide"]].to_numpy(),
                                    data[["actual_preview", "actual_wide"]].to_numpy(), threshold)
    data["Observed"], data["Forecast"], data["Regret (pp)"] = actual, pred, cost
    data["Decision"] = np.select([actual == pred, pred == "tie", actual == "tie"],
                                 ["Match", "Forecast tie", "Observed tie"], default="Opposite choice")
    return data


def confusion(data):
    labels = ["preview", "tie", "wide"]
    counts = pd.crosstab(data.Observed, data.Forecast).reindex(index=labels, columns=labels, fill_value=0)
    cells = counts.stack().rename("Runs").reset_index()
    total = cells.groupby("Observed").Runs.transform("sum")
    cells["Share"] = cells.Runs.div(total.replace(0, np.nan)).fillna(0)
    cells["Detail"] = np.where(total == 0, "No cases", cells.Share.map("{:.1%}".format))
    chart = alt.Chart(cells).encode(
        x=alt.X("Forecast:N", sort=labels, title="Forecast", axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("Observed:N", sort=labels, title="Observed"),
        tooltip=["Observed", "Forecast", "Runs", alt.Tooltip("Detail", title="Within row")])
    tiles = chart.mark_rect(cornerRadius=5, stroke="white", strokeWidth=2).encode(
        color=alt.Color("Share:Q", scale=alt.Scale(domain=[0, .5, 1], range=["#EDF3F8", "#85CCBF", "#006458"]),
                        legend=None))
    color = alt.condition("datum.Share > 0.72", alt.value("white"), alt.value(INK))
    values = chart.mark_text(dy=-8, fontSize=17, fontWeight="bold").encode(text="Runs:Q", color=color)
    share = chart.mark_text(dy=11, fontSize=11).encode(text="Detail:N", color=color)
    return (tiles + values + share).properties(height=268).configure_view(stroke=None)


def sensitivity_chart(sweep, threshold, metric):
    column = "agreement_pct" if metric == "Agreement" else "mean_regret_pp"
    sweep = sweep.assign(Input=sweep.method.map({"timing": "Timing + errors", "hit": "Score only"}))
    title = "Agreement (%)" if metric == "Agreement" else "Mean regret (pp)"
    chart = alt.Chart(sweep).encode(
        x=alt.X("tie_pp:Q", title="Tie threshold (pp)", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y(f"{column}:Q", title=title, scale=alt.Scale(zero=True)),
        color=alt.Color("Input:N", scale=alt.Scale(domain=["Timing + errors", "Score only"],
                          range=[TEAL, BLUE]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Input", alt.Tooltip("tie_pp:Q", title="Threshold (pp)"),
                 alt.Tooltip(f"{column}:Q", format=".2f", title=title)])
    highlight = chart.transform_filter(alt.datum.tie_pp == threshold)
    rule = alt.Chart(pd.DataFrame({"cut": [threshold]})).mark_rule(
        strokeDash=[4, 4], color="#8191A4").encode(x="cut:Q")
    return (rule + chart.mark_line(point=True, strokeWidth=3) +
            highlight.mark_circle(size=130)).properties(height=268).configure_view(stroke=None)


def failure_costs(errors):
    costs = errors.groupby("Decision", as_index=False).agg(
        Runs=("profile", "size"), Regret=("Regret (pp)", "mean"))
    chart = alt.Chart(costs).encode(
        y=alt.Y("Decision:N", title=None, axis=alt.Axis(labelLimit=115)),
        x=alt.X("Regret:Q", title="Mean hit rate lost (pp)",
                scale=alt.Scale(domain=[0, costs.Regret.max() * 1.45])),
        tooltip=["Decision", "Runs", alt.Tooltip("Regret", title="Mean loss (pp)", format=".2f")])
    bars = chart.mark_bar(color="#BC5429", cornerRadiusEnd=4, size=24)
    text = chart.mark_text(align="left", dx=5, color=INK, fontSize=12).encode(text=alt.Text("Regret:Q", format=".2f"))
    return (bars + text).properties(height=250).configure_view(stroke=None)


@st.fragment
def render_failures(runs, metrics):
    st.subheader("When does a prediction cost points?", anchor=False)
    st.write("A tie means the two gains differ by at most the selected threshold. "
             "Changing it relabels both the forecast and the measured result for the same runs.")
    left, right = st.columns(2)
    mode = left.radio("Model input", ["Timing and error types", "Score only"], horizontal=True, key="failure_input")
    method = "hit" if mode == "Score only" else "timing"
    threshold = right.slider("Tie threshold (percentage points)", 0, 4, 2, key="threshold")
    data = decisions(runs, method, threshold)
    errors = data[data.Decision != "Match"]
    opposite = int(errors.Decision.eq("Opposite choice").sum())
    figures(("Agreement", f"{100*(1-len(errors)/len(data)):.2f}%"), ("Disagreements", f"{len(errors):,}"),
            ("Opposite choices", opposite), ("Mean regret", f"{data['Regret (pp)'].mean():.2f} pp"))
    left, right = st.columns(2, border=True)
    with left:
        view = st.radio("Disagreements", ["Confusion matrix", "Cost by type"], horizontal=True, key="error_view")
        if view == "Confusion matrix":
            st.altair_chart(confusion(data), width="stretch")
            st.caption("Each cell shows a count and its share of the observed row.")
        else:
            st.altair_chart(failure_costs(errors), width="stretch")
            st.caption("Only disagreements appear here. Hover for the number of decisions in each group.")
    with right:
        metric = st.radio("Threshold sensitivity", ["Agreement", "Mean regret"], horizontal=True, key="sensitivity")
        sweep = pd.read_csv(metrics / "rl_sensitivity.csv")
        st.altair_chart(sensitivity_chart(sweep, threshold, metric), width="stretch")
        other = sweep[(sweep.tie_pp == threshold) & (sweep.method != method)].iloc[0]
        label = "Score only" if method == "timing" else "Timing and error types"
        st.caption(f"{label} at {threshold} pp · {other.agreement_pct:.2f}% agreement · {other.mean_regret_pp:.2f} pp regret")
    st.html(f'<div class="explain"><b>{len(errors)-opposite} of {len(errors)} disagreements involved a tie.</b> '
            'A forecast tie splits the choice evenly. Even matching tie labels can lose points when the gains differ.</div>')
    st.caption("Preview shows the cue earlier. Wide allows more timing error. Regret is the hit rate lost relative "
               "to the better change. The 1,440 decisions are repeated measurements from 36 simulated profiles.")
    with st.expander("Inspect individual disagreements"):
        counts = errors.Decision.value_counts()
        group = st.selectbox("Disagreement type", ["All", *counts.index], key="cases")
        selected = errors if group == "All" else errors[errors.Decision == group]
        st.write(f"**{len(selected)} decisions** · {selected['Regret (pp)'].mean():.2f} pp mean regret in this group")
        fields = ["profile", "seed", "repeat", "Decision", "Forecast", "Observed", "Regret (pp)",
                  "pred_preview", "pred_wide", "actual_preview", "actual_wide"]
        st.dataframe(selected[fields].sort_values("Regret (pp)", ascending=False).round(2),
                     hide_index=True, width="stretch", height=260)


@st.cache_data
def calibration_data(metrics):
    summary = pd.read_csv(metrics / "calibration_summary.csv").set_index("design")
    runs = pd.read_csv(metrics / "calibration_runs.csv")
    mass = pd.read_csv(metrics / "abc_posterior.csv")
    return summary, runs, mass


def ambiguity_map(profiles, selected):
    data = profiles.copy()
    data["Cue bin"] = pd.cut(data.cue_pp, np.linspace(55, 95, 7), labels=False)
    data["Motor bin"] = pd.cut(data.motor_ms, np.linspace(10, 60, 7), labels=False)
    data["ID"] = data.profile.astype(str)
    chart = alt.Chart(data).encode(
        x=alt.X("Cue bin:O", title="Cue reliability · low to high →", axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("Motor bin:O", sort="descending", title="Motor SD  →",
                axis=alt.Axis(labels=False, ticks=False)),
        tooltip=[alt.Tooltip("profile:N", title="Profile"), alt.Tooltip("cue_pp:Q", title="True cue (%)", format=".2f"),
                 alt.Tooltip("motor_ms:Q", title="True motor SD (ms)", format=".2f"),
                 alt.Tooltip("ambiguous:Q", title="Broad intervals", format=".1%")])
    tiles = chart.mark_rect(cornerRadius=5, strokeWidth=2.5).encode(
        stroke=alt.condition(alt.datum.profile == selected, alt.value("#DF751A"), alt.value("white")),
        color=alt.Color("ambiguous:Q", title="Broad intervals", scale=alt.Scale(domain=[0, .5, 1],
                        range=["#EDF3F8", "#85CCBF", "#006458"]),
                        legend=alt.Legend(orient="bottom", format=".0%", gradientLength=135)))
    numbers = chart.mark_text(fontWeight="bold", fontSize=12).encode(
        text="ID:N", color=alt.condition("datum.ambiguous > 0.72", alt.value("white"), alt.value(INK)))
    return (tiles + numbers).properties(height=330).configure_view(stroke=None)


def posterior_chart(grid, case):
    points = alt.Chart(grid).mark_circle(color=TEAL, opacity=.72).encode(
        x=alt.X("grid_cue_pp:Q", title="Cue reliability (%)", scale=alt.Scale(domain=[50, 100])),
        y=alt.Y("grid_motor_ms:Q", title="Motor SD (ms)", scale=alt.Scale(domain=[4, 66])),
        size=alt.Size("mass:Q", scale=alt.Scale(domain=[0, .25], range=[0, 800]),
                      legend=alt.Legend(orient="bottom", format=".0%", title="ABC mass", values=[.05, .10, .20])),
        tooltip=[alt.Tooltip("grid_cue_pp", title="Cue (%)", format=".2f"),
                 alt.Tooltip("grid_motor_ms", title="Motor SD (ms)", format=".2f"),
                 alt.Tooltip("mass", title="Posterior mass", format=".1%")])
    markers = pd.DataFrame({"Point": ["True profile", "MLP estimate"], "Cue": [case.cue_pp, case.mlp_cue_pp],
                            "Motor": [case.motor_ms, case.mlp_motor_ms]})
    overlay = alt.Chart(markers).mark_point(filled=True, size=165, stroke="white", strokeWidth=1.2).encode(
        x="Cue:Q", y="Motor:Q",
        shape=alt.Shape("Point:N", scale=alt.Scale(domain=markers.Point.tolist(), range=["cross", "diamond"]),
                        legend=alt.Legend(orient="top", title=None)),
        color=alt.Color("Point:N", scale=alt.Scale(domain=markers.Point.tolist(), range=[INK, "#BD501A"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Point", alt.Tooltip("Cue", title="Cue (%)", format=".2f"),
                 alt.Tooltip("Motor", title="Motor SD (ms)", format=".2f")])
    return (points + overlay).properties(height=395).configure_view(stroke=None)


def effect_chart(summary, target):
    data = summary.drop("gameplay").copy()
    data["Design"] = [DESIGNS[key][0] for key in data.index]
    data[["Change", "Low", "High"]] = data[[f"{part}_{target}" for part in ("delta", "ci_low", "ci_high")]]
    unit = "pp" if target == "cue_pp" else "ms"
    axis = alt.X("Low:Q", title=f"Change in MAE ({unit})", scale=alt.Scale(zero=True))
    chart = alt.Chart(data).encode(
        y=alt.Y("Design:N", title=None, sort=None),
        tooltip=["Design", *[alt.Tooltip(field + ":Q", format="+.3f") for field in ("Change", "Low", "High")]])
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="zero:Q")
    intervals = chart.mark_rule(color=BLUE, strokeWidth=3).encode(x=axis, x2="High:Q")
    dots = chart.mark_circle(color=TEAL, size=110, opacity=1, stroke="white").encode(x="Change:Q")
    return (intervals + zero + dots).properties(height=194).configure_view(stroke=None)


@st.fragment
def render_calibration(metrics):
    summary, runs, mass = calibration_data(metrics)
    st.subheader("Can 100 notes separate perception from movement?", anchor=False)
    st.write("Trade regular gameplay for calibration notes. Each design fits a separate neural network "
             "on the same training profiles and tests on the same 36 unseen profiles.")
    design = st.radio("Calibration design", list(DESIGNS), format_func=lambda k: DESIGNS[k][0],
                      horizontal=True, key="design")
    stats = summary.loc[design]
    st.caption(f"{DESIGNS[design][1]} · Perfect cues use a fixed press rule. Noisy cues flip independently "
               "with 20% probability under the frozen Q-learning policy.")
    figures(("Cue MAE", f"{stats.cue_mae_pp:.2f} pp"), ("Motor MAE", f"{stats.motor_mae_ms:.2f} ms"),
            ("Broad intervals", f"{stats.ambiguous_pct:.2f}%"), ("Test runs", f"{stats.runs:,.0f}"))
    if design == "gameplay":
        message = "Gameplay alone had the lowest cue error. The small drop in motor error with known lanes was inconclusive."
    else:
        message = (f"Change in mean absolute error vs gameplay only · Cue {stats.delta_cue_pp:+.3f} pp "
                   f"[{stats.ci_low_cue_pp:+.3f}, {stats.ci_high_cue_pp:+.3f}] · Motor {stats.delta_motor_ms:+.3f} ms "
                   f"[{stats.ci_low_motor_ms:+.3f}, {stats.ci_high_motor_ms:+.3f}]. "
                   "Negative favors calibration. Brackets show 95% paired profile bootstrap intervals.")
    st.html(f'<div class="explain">{message}</div>')
    block = runs[runs.design == design]
    profiles = block.groupby(["profile", "cue_pp", "motor_ms"], as_index=False).ambiguous.mean()
    example = mass.iloc[0]
    left, right = st.columns(2, border=True)
    with right:
        ids = profiles.profile.tolist()
        profile = st.selectbox("Inspect a test profile", ids, index=ids.index(example.profile), key="profile")
        subset = block[block.profile == profile].sort_values(["seed", "repeat"])
        number = st.slider("Run within profile", 1, len(subset), 1, key="run")
        row = subset.iloc[number - 1]
        st.caption(f"Policy seed {row.seed} · Repeat {row['repeat']} · {100*subset.ambiguous.mean():.1f}% "
                   f"of this profile’s runs had broad intervals.")
        interval_rows = []
        for field, name, unit in (("cue_pp", "Cue", "%"), ("motor_ms", "Motor SD", " ms")):
            interval_rows.append([name, f"{row[field]:.2f}{unit}", f"{row['mlp_'+field]:.2f}{unit}",
                                  f"{row['low_'+field]:.1f}–{row['high_'+field]:.1f}{unit}"])
        st.dataframe(pd.DataFrame(interval_rows, columns=["Parameter", "Truth", "MLP", "90% ABC interval"]),
                     hide_index=True, width="stretch")
        st.markdown("**Broad interval**" if row.ambiguous else "**Both intervals below the cutoff**")
        st.caption("The flag applies when either interval spans at least 20 pp in cue reliability or 25 ms in motor SD.")
    with left:
        st.markdown("**Where are the profiles hard to separate?**")
        st.caption("Each tile is a profile ID. Darker tiles have more broad intervals across 40 runs. Orange marks your selection.")
        st.altair_chart(ambiguity_map(profiles, profile), width="stretch")
    st.subheader("Which parameter pairs fit the same observations?", anchor=False)
    grid = mass[mass.design == design]
    case = block[(block.profile == example.profile) & (block.seed == example.seed) &
                 (block["repeat"] == example["repeat"])].iloc[0]
    graph, text = st.columns([1.25, 1])
    graph.altair_chart(posterior_chart(grid, case), width="stretch")
    with text:
        st.markdown(f"**Fixed example · Profile {int(case.profile)} · {DESIGNS[design][0]}**")
        st.write(f"This example stays on seed {case.seed}, repeat {case['repeat']} across designs. "
                 "It comes from the profile with the broadest average normalized intervals under gameplay alone.")
        st.write("Approximate Bayesian computation (ABC) keeps the closest 2.5% of simulated training runs, "
                 "including distance ties. Larger circles mean more accepted runs at that parameter pair.")
        st.caption(f"Across all profiles, 90% ABC intervals covered {stats.coverage_cue_pp_pct:.1f}% of cue truths "
                   f"and {stats.coverage_motor_ms_pct:.1f}% of motor truths. Width depends on the grid and feature set.")
    with st.expander("Compare all four calibration designs"):
        measure = st.radio("Change from gameplay only", ["Cue reliability", "Motor variability"],
                           horizontal=True, key="effect")
        st.altair_chart(effect_chart(summary, "cue_pp" if measure == "Cue reliability" else "motor_ms"),
                        width="stretch")
        st.caption("Left of zero favors calibration. Each line spans a 95% interval from 2,000 paired "
                   "bootstrap samples of whole test profiles.")
        table = summary[["cue_mae_pp", "motor_mae_ms", "cue_rmse_pp", "motor_rmse_ms", "ambiguous_pct"]].copy()
        table.index = [DESIGNS[k][0] for k in table.index]
        table.columns = ["Cue MAE (pp)", "Motor MAE (ms)", "Cue RMSE (pp)", "Motor RMSE (ms)", "Broad (%)"]
        st.dataframe(table.round(2), width="stretch")
        st.write("Each calibration block replaces 20 ordinary notes. The comparison does not address adding "
                 "extra gameplay or validating parameters in humans.")

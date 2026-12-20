"""Re-score paired, held-out Q-learning forecasts without fitting another model."""
import numpy as np
import pandas as pd

from .adapt import comparison

LABELS = ["preview", "tie", "wide"]
KEYS = ["profile", "seed", "repeat"]


def analyze(runs, tie_pp):
    """Return the timing confusion matrix, individual disagreements and threshold sweep."""
    q = runs.loc[(runs.player == "q") & runs.method.isin(["hit", "timing"])]
    paired = q.set_index(["method", *KEYS], verify_integrity=True).sort_index()
    hit, timing = paired.loc["hit"], paired.loc["timing"]
    outcomes = ["actual_preview", "actual_wide"]
    predictions = ["pred_preview", "pred_wide"]
    if not hit[outcomes].equals(timing[outcomes]):
        raise ValueError("Score and timing forecasts must cover identical runs and outcomes.")
    if not np.isfinite(paired[outcomes + predictions].to_numpy()).all():
        raise ValueError("Every gain must be finite.")

    actual = timing[outcomes].to_numpy()
    summary = []
    for threshold in sorted({0, 1, 2, 3, 4, tie_pp}):
        for method, frame in (("hit", hit), ("timing", timing)):
            observed, forecast, regret = comparison(frame[predictions].to_numpy(), actual, threshold)
            match = observed == forecast
            kind = np.select([match, forecast == "tie", observed == "tie"],
                             ["match", "forecast_tie", "observed_tie"], default="opposite")
            summary.append(dict(tie_pp=threshold, method=method, runs=len(frame),
                                agreement_pct=100 * match.mean(), mean_regret_pp=regret.mean(),
                                observed_ties=(observed == "tie").sum(), predicted_ties=(forecast == "tie").sum(),
                                forecast_tie_errors=(kind == "forecast_tie").sum(),
                                observed_tie_errors=(kind == "observed_tie").sum(),
                                opposite_errors=(kind == "opposite").sum()))
            if threshold != tie_pp:
                continue
            if not (np.array_equal(frame.winner, observed) and np.array_equal(frame.choice, forecast)
                    and np.allclose(frame.regret_pp, regret, atol=1e-9, rtol=0)):
                raise ValueError("Stored transfer results disagree with the configured tie threshold.")
            if method == "timing":
                matrix = pd.crosstab(observed, forecast, rownames=["observed"], colnames=["forecast"])
                matrix = matrix.reindex(index=LABELS, columns=LABELS, fill_value=0)
                cases = frame.loc[~match, ["baseline_pct", *predictions, *outcomes, "winner", "choice",
                                           "regret_pp"]].copy()
                cases["failure"] = kind[~match]
                cases = cases.sort_values("regret_pp", ascending=False, kind="stable").reset_index()
    return matrix, cases, pd.DataFrame(summary)

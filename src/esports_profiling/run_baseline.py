"""Generate synthetic trials, compare baselines and plot a matched pair."""

import csv
import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .baseline import validation_results
from .simulate import simulate


def matched_pair(data):
    """Find equal hit counts with the largest observed difference in timing SD."""
    validation = np.flatnonzero(data["split"] == "validation")
    rates = data["hit_rate"][:, 0]
    sd = data["offsets_ms"].std(axis=1, ddof=1)
    groups = [validation[rates[validation] == rate] for rate in np.unique(rates[validation])]
    matches = [group for group in groups if len(group) >= 2]
    if not matches:
        raise ValueError("No equal hit rates in validation. Increase the number of players.")
    group = max(matches, key=lambda indices: np.ptp(sd[indices]))
    return group[sd[group].argmin()], group[sd[group].argmax()]


def plot_pair(data, pair, path):
    window = data["hit_window_ms"]
    trials = data["offsets_ms"].shape[1]
    hits = round(data["hit_rate"][pair[0], 0] * trials)
    # Align bin edges with both hit boundaries so hits and misses never share a bar.
    limit = np.abs(data["offsets_ms"][list(pair)]).max()
    bin_width = window / 5
    steps = max(6, int(np.ceil(limit / bin_width)))
    bins = np.arange(-steps, steps + 1) * bin_width
    ink = "#172F42"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.23, top=0.68, wspace=0.1)
    fig.text(0.07, 0.9, f"{hits} hits in {trials} trials, two timing profiles",
             fontsize=20, weight="bold", color=ink)
    fig.text(0.07, 0.83, f"Simulated players   /   Shading marks the ±{window:g} ms hit window",
             fontsize=11, color="#42596A")
    for ax, index, color in zip(axes, pair, ["#116C86", "#A74525"]):
        offsets = data["offsets_ms"][index]
        early = (offsets < -window).sum()
        late = (offsets > window).sum()
        ax.axvspan(-window, window, color="#E0EBF0")
        ax.axvline(0, color=ink, linewidth=1, linestyle="--")
        ax.hist(offsets, bins=bins, color=color, edgecolor="white", linewidth=0.7)
        ax.set_title(f"Player {data['player_id'][index]}    /    {early} early misses    /    "
                     f"{late} late misses", loc="left", pad=12, weight="bold", color=color)
        ax.set_xlabel("Tap offset (ms)", labelpad=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0, -0.32, f"Mean {offsets.mean():+.1f} ms    ·    SD {offsets.std(ddof=1):.1f} ms",
                transform=ax.transAxes, weight="bold", fontsize=11, color=color)
    axes[0].set_ylabel("Trials")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    config = tomllib.loads(Path("configs/base.toml").read_text(encoding="utf-8"))
    data = simulate(**config["simulation"])
    pair = matched_pair(data)
    results = validation_results(data)

    synthetic = Path("data/synthetic")
    figures = Path("artifacts/figures")
    metrics = Path("artifacts/metrics")
    for directory in (synthetic, figures, metrics):
        directory.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(synthetic / "players.npz", **data)
    plot_pair(data, pair, figures / "same_score_different_players.png")
    with (metrics / "baseline_validation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["baseline", "players", "bias_mae_ms", "variability_mae_ms",
                         "bias_rmse_ms", "variability_rmse_ms"])
        writer.writerows(results)
    for name, count, bias_error, sd_error, *_ in results:
        print(f"{name:<15}  {count} players    MAE    bias {bias_error:.2f} ms    SD {sd_error:.2f} ms")


if __name__ == "__main__":
    main()

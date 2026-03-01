"""Visualization utilities for Chrome Dino DQN experiments.

Generates publication-quality plots:
    1. Training curves (score vs episode, smoothed)
    2. Algorithm comparison bar chart
    3. Evaluation boxplot (yzheng51 style)
    4. Epsilon decay curves
    5. Loss curves

All plots are saved to results/plots/.

Usage:
    python visualize.py                           # From ablation JSON files
    python visualize.py --history results/train_history.json  # Single run
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Style
plt.rcParams.update({
    "figure.figsize": (12, 7),
    "font.size": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.5,
})

COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2",
]


def smooth(data: list[float], window: int = 50) -> np.ndarray:
    """Moving average smoothing."""
    arr = np.array(data, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def plot_training_curves(
    histories: dict[str, dict],
    output_path: str = "results/plots/training_curves.png",
    window: int = 50,
) -> None:
    """Plot smoothed training score curves for multiple algorithms.

    Args:
        histories: Dict mapping algorithm name to history dict
                   (must contain 'episode_scores').
        output_path: Where to save the plot.
        window: Smoothing window size.
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    for i, (name, hist) in enumerate(histories.items()):
        scores = hist.get("episode_scores", [])
        if not scores:
            continue
        smoothed = smooth(scores, window)
        episodes = np.arange(window - 1, window - 1 + len(smoothed))
        color = COLORS[i % len(COLORS)]
        ax.plot(episodes, smoothed, label=name, color=color)

        # Light fill for raw data range
        raw = np.array(scores)
        if len(raw) >= window:
            rolling_max = np.array([raw[max(0, j - window):j + 1].max()
                                    for j in range(len(raw))])[window - 1:]
            rolling_min = np.array([raw[max(0, j - window):j + 1].min()
                                    for j in range(len(raw))])[window - 1:]
            ax.fill_between(episodes, rolling_min, rolling_max,
                            alpha=0.1, color=color)

    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Score (smoothed, window={window})")
    ax.set_title("Training Curves — Algorithm Comparison")
    ax.legend(loc="upper left", fontsize=10)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved training curves to %s", output_path)


def plot_comparison_bar(
    summary: dict[str, dict],
    output_path: str = "results/plots/comparison_bar.png",
) -> None:
    """Bar chart comparing final mean scores across algorithms.

    Args:
        summary: Dict mapping algo name to stats dict with 'mean', 'std'.
    """
    names = list(summary.keys())
    means = [summary[n]["mean"] for n in names]
    stds = [summary[n]["std"] for n in names]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(names))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=COLORS[:len(names)],
                  edgecolor="black", linewidth=0.5, alpha=0.85)

    # Value labels on bars
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{mean:.0f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Mean Score (last 100 episodes)")
    ax.set_title("Algorithm Performance Comparison")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved comparison bar to %s", output_path)


def plot_evaluation_boxplot(
    eval_results: dict[str, list[float]],
    output_path: str = "results/plots/evaluation_boxplot.png",
) -> None:
    """Boxplot of evaluation scores (yzheng51 style).

    Args:
        eval_results: Dict mapping algo name to list of eval scores.
    """
    names = list(eval_results.keys())
    data = [eval_results[n] for n in names]

    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(data, labels=names, patch_artist=True, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "red",
                               "markersize": 6})

    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(COLORS[i % len(COLORS)])
        patch.set_alpha(0.6)

    ax.set_ylabel("Score")
    ax.set_title("Evaluation Score Distribution (100 episodes)")
    plt.xticks(rotation=30, ha="right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved boxplot to %s", output_path)


def plot_loss_curves(
    histories: dict[str, dict],
    output_path: str = "results/plots/loss_curves.png",
    window: int = 50,
) -> None:
    """Plot training loss curves."""
    fig, ax = plt.subplots(figsize=(14, 7))

    for i, (name, hist) in enumerate(histories.items()):
        losses = hist.get("episode_losses", [])
        if not losses or all(l == 0 for l in losses):
            continue
        smoothed = smooth(losses, window)
        episodes = np.arange(window - 1, window - 1 + len(smoothed))
        ax.plot(episodes, smoothed, label=name, color=COLORS[i % len(COLORS)])

    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Loss (smoothed, window={window})")
    ax.set_title("Training Loss Curves")
    ax.legend(loc="upper right", fontsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved loss curves to %s", output_path)


def plot_epsilon_curves(
    histories: dict[str, dict],
    output_path: str = "results/plots/epsilon_curves.png",
) -> None:
    """Plot epsilon decay schedules."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (name, hist) in enumerate(histories.items()):
        epsilons = hist.get("episode_epsilons", [])
        if not epsilons:
            continue
        ax.plot(epsilons, label=name, color=COLORS[i % len(COLORS)])

    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Exploration Rate Decay")
    ax.legend(fontsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved epsilon curves to %s", output_path)


def generate_comparison_table(
    summary: dict[str, dict],
    output_path: str = "results/plots/comparison_table.txt",
) -> str:
    """Generate a formatted text table for the report.

    Returns:
        Formatted table string.
    """
    header = (
        f"{'Algorithm':<28} {'Mean':>7} {'Std':>7} {'Max':>6} "
        f"{'Q25':>6} {'Median':>7} {'Q75':>6} {'>100':>6} {'>200':>6} {'>500':>6}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]

    for name, stats in summary.items():
        line = (
            f"{name:<28} {stats['mean']:>7.1f} {stats['std']:>7.1f} "
            f"{stats['max']:>6d} {stats['q25']:>6.0f} {stats['median']:>7.0f} "
            f"{stats['q75']:>6.0f} {stats['success_rate_100']*100:>5.0f}% "
            f"{stats['success_rate_200']*100:>5.0f}% "
            f"{stats['success_rate_500']*100:>5.0f}%"
        )
        lines.append(line)

    lines.append(sep)
    table = "\n".join(lines)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(table)

    logger.info("Saved comparison table to %s", output_path)
    print(table)
    return table


def visualize_from_ablation(ablation_dir: str = "results/ablation") -> None:
    """Load ablation results and generate all plots."""
    ab_path = Path(ablation_dir)

    if not ab_path.exists():
        logger.error("Ablation directory not found: %s", ablation_dir)
        return

    # Load all experiment files
    histories = {}
    summary = {}

    for json_file in sorted(ab_path.glob("exp*.json")):
        with open(json_file) as f:
            data = json.load(f)

        name = data["name"]

        # Combine scores across seeds for training curves
        all_scores = []
        for seed_result in data.get("seeds", []):
            scores = seed_result.get("scores", [])
            if len(scores) > len(all_scores):
                all_scores = scores  # Use longest run

        histories[name] = {"episode_scores": all_scores}
        summary[name] = data.get("aggregate_stats", {})

    if not histories:
        logger.warning("No experiment data found in %s", ablation_dir)
        return

    # Generate all plots
    plot_training_curves(histories)
    plot_comparison_bar(summary)
    generate_comparison_table(summary)

    # Boxplot from last 100 scores
    eval_data = {}
    for name, hist in histories.items():
        scores = hist["episode_scores"]
        eval_data[name] = scores[-100:] if len(scores) >= 100 else scores
    if eval_data:
        plot_evaluation_boxplot(eval_data)

    logger.info("All plots generated in results/plots/")


def visualize_single_history(history_path: str) -> None:
    """Generate plots from a single training history JSON."""
    with open(history_path) as f:
        history = json.load(f)

    name = history.get("config", {}).get("reward_version", "DQN")
    label = f"{name} (seed={history.get('config', {}).get('seed', '?')})"

    histories = {label: history}
    plot_training_curves(histories)

    if "episode_losses" in history:
        plot_loss_curves(histories)
    if "episode_epsilons" in history:
        plot_epsilon_curves(histories)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment plots")
    parser.add_argument(
        "--history", type=str, default=None,
        help="Single training history JSON file",
    )
    parser.add_argument(
        "--ablation-dir", type=str, default="results/ablation",
        help="Directory with ablation experiment results",
    )
    args = parser.parse_args()

    if args.history:
        visualize_single_history(args.history)
    else:
        visualize_from_ablation(args.ablation_dir)


if __name__ == "__main__":
    main()

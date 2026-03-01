"""Ablation experiment runner — trains and evaluates all 7 DQN variants.

Experiments (following yzheng51 methodology):
    0. Tabular Q-learning (baseline)
    1. Vanilla DQN
    2. Double DQN
    3. Dueling DQN
    4. Dueling + Double DQN
    5. Full DQN (Dueling + Double + PER)
    6. Full DQN + Shaped Reward

Each experiment is run with N seeds for statistical significance.
Results are saved as JSON for visualization.

Usage:
    python experiment.py                          # Run all experiments
    python experiment.py --experiments 0 1 2      # Run specific ones
    python experiment.py --seeds 3 --episodes 1500
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Experiment definitions ──────────────────────────────────────────

EXPERIMENTS = {
    0: {
        "name": "Tabular Q-learning",
        "agent_type": "tabular",
    },
    1: {
        "name": "Vanilla DQN",
        "agent_type": "dqn",
        "use_double": False,
        "use_dueling": False,
        "use_per": False,
        "reward_version": "simple",
    },
    2: {
        "name": "Double DQN",
        "agent_type": "dqn",
        "use_double": True,
        "use_dueling": False,
        "use_per": False,
        "reward_version": "simple",
    },
    3: {
        "name": "Dueling DQN",
        "agent_type": "dqn",
        "use_double": False,
        "use_dueling": True,
        "use_per": False,
        "reward_version": "simple",
    },
    4: {
        "name": "Dueling Double DQN",
        "agent_type": "dqn",
        "use_double": True,
        "use_dueling": True,
        "use_per": False,
        "reward_version": "simple",
    },
    5: {
        "name": "Full DQN (D3+PER)",
        "agent_type": "dqn",
        "use_double": True,
        "use_dueling": True,
        "use_per": True,
        "reward_version": "simple",
    },
    6: {
        "name": "Full DQN + Shaped Reward",
        "agent_type": "dqn",
        "use_double": True,
        "use_dueling": True,
        "use_per": True,
        "reward_version": "shaped",
    },
}


def run_tabular_experiment(seed: int, num_episodes: int) -> dict:
    """Run a single tabular Q-learning experiment."""
    from config import TabularConfig
    from tabular_agent import train_tabular

    cfg = TabularConfig(num_episodes=num_episodes, seed=seed)
    history = train_tabular(tab_cfg=cfg, log_freq=num_episodes // 5)
    return history


def run_dqn_experiment(
    seed: int,
    num_episodes: int,
    use_double: bool,
    use_dueling: bool,
    use_per: bool,
    reward_version: str,
) -> dict:
    """Run a single DQN experiment."""
    from config import TrainConfig
    from train import train

    cfg = TrainConfig(
        num_episodes=num_episodes,
        seed=seed,
        use_double=use_double,
        use_dueling=use_dueling,
        use_per=use_per,
        reward_version=reward_version,
        log_freq=num_episodes // 10,
        save_freq=num_episodes,  # Only save at end
    )
    history = train(train_cfg=cfg)
    return history


def compute_statistics(scores: list[float]) -> dict:
    """Compute summary statistics from score list."""
    arr = np.array(scores)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "success_rate_100": float((arr > 100).mean()),
        "success_rate_200": float((arr > 200).mean()),
        "success_rate_500": float((arr > 500).mean()),
    }


def run_experiments(
    experiment_ids: list[int] | None = None,
    num_seeds: int = 3,
    num_episodes: int = 1500,
    output_dir: str = "results/ablation",
) -> dict:
    """Run ablation study across experiments and seeds.

    Args:
        experiment_ids: Which experiments to run (None = all).
        num_seeds: Number of random seeds per experiment.
        num_episodes: Training episodes per run.
        output_dir: Directory for saving results.

    Returns:
        Complete results dictionary.
    """
    if experiment_ids is None:
        experiment_ids = list(EXPERIMENTS.keys())

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_results = {}
    seeds = [42 + i * 100 for i in range(num_seeds)]

    total_runs = len(experiment_ids) * num_seeds
    run_count = 0

    for exp_id in experiment_ids:
        exp = EXPERIMENTS[exp_id]
        exp_name = exp["name"]
        logger.info("=" * 60)
        logger.info("Experiment %d: %s", exp_id, exp_name)
        logger.info("=" * 60)

        seed_results = []

        for seed in seeds:
            run_count += 1
            logger.info(
                "[%d/%d] %s — seed=%d", run_count, total_runs, exp_name, seed
            )

            start = time.time()

            if exp["agent_type"] == "tabular":
                history = run_tabular_experiment(seed, num_episodes)
            else:
                history = run_dqn_experiment(
                    seed=seed,
                    num_episodes=num_episodes,
                    use_double=exp["use_double"],
                    use_dueling=exp["use_dueling"],
                    use_per=exp["use_per"],
                    reward_version=exp["reward_version"],
                )

            elapsed = time.time() - start

            scores = history["episode_scores"]
            last_100 = scores[-100:] if len(scores) >= 100 else scores
            stats = compute_statistics(last_100)

            seed_results.append({
                "seed": seed,
                "wall_time": elapsed,
                "scores": scores,
                "last_100_stats": stats,
            })

            logger.info(
                "  → last100: mean=%.1f, max=%d, wall=%.0fs",
                stats["mean"], stats["max"], elapsed,
            )

        # Aggregate across seeds
        all_last100_scores = []
        for sr in seed_results:
            all_last100_scores.extend(sr["scores"][-100:])

        exp_result = {
            "experiment_id": exp_id,
            "name": exp_name,
            "config": {k: v for k, v in exp.items() if k != "name"},
            "num_seeds": num_seeds,
            "num_episodes": num_episodes,
            "seeds": seed_results,
            "aggregate_stats": compute_statistics(all_last100_scores),
            "total_wall_time": sum(sr["wall_time"] for sr in seed_results),
        }

        all_results[exp_name] = exp_result

        # Save individual result
        with open(out_path / f"exp{exp_id}_{exp_name.replace(' ', '_').lower()}.json", "w") as f:
            # Don't save full score lists to keep file size down
            save_result = {**exp_result}
            save_result["seeds"] = [
                {**sr, "scores": sr["scores"][-200:]}  # Only last 200
                for sr in seed_results
            ]
            json.dump(save_result, f, indent=2, default=str)

    # Save combined summary
    summary = {}
    for name, res in all_results.items():
        summary[name] = {
            "aggregate_stats": res["aggregate_stats"],
            "total_wall_time": res["total_wall_time"],
            "num_seeds": res["num_seeds"],
        }

    with open(out_path / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Print comparison table
    _print_comparison_table(all_results)

    return all_results


def _print_comparison_table(results: dict) -> None:
    """Print a formatted comparison table to console."""
    logger.info("\n" + "=" * 90)
    logger.info("ABLATION STUDY RESULTS — Last 100 Episodes (aggregated across seeds)")
    logger.info("=" * 90)
    logger.info(
        "%-25s %7s %7s %7s %7s %7s %8s %8s",
        "Algorithm", "Mean", "Std", "Max", "Q25", "Q75", ">200", "Time(s)",
    )
    logger.info("-" * 90)

    for name, res in results.items():
        s = res["aggregate_stats"]
        logger.info(
            "%-25s %7.1f %7.1f %7d %7.0f %7.0f %7.0f%% %8.0f",
            name,
            s["mean"], s["std"], s["max"], s["q25"], s["q75"],
            s["success_rate_200"] * 100,
            res["total_wall_time"],
        )

    logger.info("=" * 90)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ablation experiments")
    parser.add_argument(
        "--experiments", nargs="*", type=int, default=None,
        help="Experiment IDs to run (default: all)",
    )
    parser.add_argument("--seeds", type=int, default=3, help="Seeds per experiment")
    parser.add_argument("--episodes", type=int, default=1500, help="Episodes per run")
    parser.add_argument("--output-dir", type=str, default="results/ablation")
    args = parser.parse_args()

    run_experiments(
        experiment_ids=args.experiments,
        num_seeds=args.seeds,
        num_episodes=args.episodes,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

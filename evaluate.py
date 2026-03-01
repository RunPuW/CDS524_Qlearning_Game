from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agent import DQNAgent
from config import GameConfig, TrainConfig
from environment import DinoGameEnv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save JSON with numpy-safe conversion."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable: dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, list):
            serializable[k] = [convert(x) for x in v]
        elif isinstance(v, dict):
            serializable[k] = {kk: convert(vv) for kk, vv in v.items()}
        else:
            serializable[k] = convert(v)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    logger.info("Saved JSON to %s", path)


def resolve_checkpoint_path(model: str | Path, which: str = "best") -> Path:
    """Accept either a checkpoint file or a run directory."""
    model_path = Path(model)

    if model_path.is_dir():
        ckpt_name = "best_model.pth" if which == "best" else "final_model.pth"
        model_path = model_path / ckpt_name

    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    if model_path.suffix != ".pth":
        raise ValueError(
            f"This evaluator is for DQN .pth checkpoints. Got: {model_path}"
        )

    return model_path


def infer_run_name(model: str | Path) -> str:
    p = Path(model)
    if p.is_dir():
        return p.name
    if p.suffix == ".pth":
        return p.parent.name if p.parent.name else p.stem
    return p.stem


def load_train_config_from_checkpoint(model_path: str | Path) -> TrainConfig:
    """Rebuild TrainConfig from saved checkpoint metadata.

    Important:
    We only restore the architecture/algorithm flags needed to instantiate
    the correct network and agent type for evaluation.
    """
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    saved_cfg = checkpoint.get("config", {})

    return TrainConfig(
        use_double=bool(saved_cfg.get("use_double", False)),
        use_dueling=bool(saved_cfg.get("use_dueling", False)),
        use_per=bool(saved_cfg.get("use_per", False)),
    )


def evaluate_one_seed(
    model_path: str | Path,
    seed: int,
    episodes: int,
    game_cfg: GameConfig | None = None,
) -> dict[str, Any]:
    """Evaluate one checkpoint on one environment seed."""
    ckpt_path = Path(model_path)
    cfg = load_train_config_from_checkpoint(ckpt_path)
    game_cfg = game_cfg or GameConfig()

    env = DinoGameEnv(config=game_cfg, seed=seed)
    agent = DQNAgent(config=cfg)
    agent.load(ckpt_path)
    agent.epsilon = 0.0  # Greedy evaluation only

    scores: list[int] = []
    steps_list: list[int] = []
    rewards: list[float] = []

    for _ in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0.0
        info = {"score": 0, "steps": 0}

        while not done:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            total_reward += reward

        scores.append(int(info["score"]))
        steps_list.append(int(info["steps"]))
        rewards.append(float(total_reward))

    scores_arr = np.array(scores, dtype=np.float64)
    steps_arr = np.array(steps_list, dtype=np.float64)
    rewards_arr = np.array(rewards, dtype=np.float64)

    return {
        "seed": seed,
        "episodes": episodes,
        "mean_score": float(scores_arr.mean()),
        "std_score": float(scores_arr.std()),
        "min_score": float(scores_arr.min()),
        "max_score": float(scores_arr.max()),
        "median_score": float(np.median(scores_arr)),
        "q25_score": float(np.percentile(scores_arr, 25)),
        "q75_score": float(np.percentile(scores_arr, 75)),
        "success_rate_100": float((scores_arr > 100).mean() * 100.0),
        "success_rate_200": float((scores_arr > 200).mean() * 100.0),
        "success_rate_500": float((scores_arr > 500).mean() * 100.0),
        "mean_steps": float(steps_arr.mean()),
        "std_steps": float(steps_arr.std()),
        "mean_reward": float(rewards_arr.mean()),
        "scores": scores,
        "steps": steps_list,
        "rewards": rewards,
    }


def aggregate_seed_results(
    model_path: str | Path,
    which: str,
    per_seed_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate results across multiple seeds."""
    all_scores = np.array(
        [s for r in per_seed_results for s in r["scores"]], dtype=np.float64
    )
    all_steps = np.array(
        [s for r in per_seed_results for s in r["steps"]], dtype=np.float64
    )
    all_rewards = np.array(
        [rwd for r in per_seed_results for rwd in r["rewards"]], dtype=np.float64
    )
    seed_mean_scores = np.array(
        [r["mean_score"] for r in per_seed_results], dtype=np.float64
    )

    overall = {
        "mean_score": float(all_scores.mean()),
        "std_score": float(all_scores.std()),
        "min_score": float(all_scores.min()),
        "max_score": float(all_scores.max()),
        "median_score": float(np.median(all_scores)),
        "q25_score": float(np.percentile(all_scores, 25)),
        "q75_score": float(np.percentile(all_scores, 75)),
        "success_rate_100": float((all_scores > 100).mean() * 100.0),
        "success_rate_200": float((all_scores > 200).mean() * 100.0),
        "success_rate_500": float((all_scores > 500).mean() * 100.0),
        "mean_steps": float(all_steps.mean()),
        "std_steps": float(all_steps.std()),
        "mean_reward": float(all_rewards.mean()),
        # Variance across seeds in mean score is useful for report stability claims
        "seed_mean_score_mean": float(seed_mean_scores.mean()),
        "seed_mean_score_std": float(seed_mean_scores.std()),
    }

    return {
        "run_name": infer_run_name(model_path),
        "checkpoint": str(model_path),
        "checkpoint_type": which,
        "num_seeds": len(per_seed_results),
        "episodes_per_seed": int(per_seed_results[0]["episodes"]) if per_seed_results else 0,
        "total_episodes": int(sum(r["episodes"] for r in per_seed_results)),
        "seeds": [r["seed"] for r in per_seed_results],
        "overall": overall,
        "per_seed": per_seed_results,
    }


def evaluate_model(
    model: str | Path,
    which: str = "best",
    episodes: int = 100,
    seeds: list[int] | None = None,
    game_cfg: GameConfig | None = None,
) -> dict[str, Any]:
    """Evaluate one model/checkpoint across multiple seeds."""
    seeds = seeds or [0]
    ckpt_path = resolve_checkpoint_path(model, which=which)

    per_seed_results: list[dict[str, Any]] = []
    for seed in seeds:
        logger.info(
            "Evaluating %s | which=%s | seed=%d | episodes=%d",
            ckpt_path,
            which,
            seed,
            episodes,
        )
        result = evaluate_one_seed(
            model_path=ckpt_path,
            seed=seed,
            episodes=episodes,
            game_cfg=game_cfg,
        )
        per_seed_results.append(result)

    aggregated = aggregate_seed_results(
        model_path=ckpt_path,
        which=which,
        per_seed_results=per_seed_results,
    )

    o = aggregated["overall"]
    logger.info("=" * 72)
    logger.info(
        "%s | mean=%.1f std=%.1f median=%.1f max=%.0f | >100=%.1f%% >200=%.1f%% >500=%.1f%%",
        aggregated["run_name"],
        o["mean_score"],
        o["std_score"],
        o["median_score"],
        o["max_score"],
        o["success_rate_100"],
        o["success_rate_200"],
        o["success_rate_500"],
    )
    logger.info(
        "steps mean=%.1f std=%.1f | reward mean=%.1f | seed-mean std=%.1f",
        o["mean_steps"],
        o["std_steps"],
        o["mean_reward"],
        o["seed_mean_score_std"],
    )
    logger.info("=" * 72)

    return aggregated


def compare_models(
    models: list[str],
    which: str = "best",
    episodes: int = 100,
    seeds: list[int] | None = None,
    output: str | None = None,
) -> dict[str, Any]:
    """Evaluate and compare multiple models."""
    seeds = seeds or [0]
    comparisons: list[dict[str, Any]] = []

    for model in models:
        comparisons.append(
            evaluate_model(model=model, which=which, episodes=episodes, seeds=seeds)
        )

    summary_rows = []
    for comp in comparisons:
        o = comp["overall"]
        summary_rows.append(
            {
                "run_name": comp["run_name"],
                "checkpoint": comp["checkpoint"],
                "mean_score": o["mean_score"],
                "std_score": o["std_score"],
                "median_score": o["median_score"],
                "max_score": o["max_score"],
                "success_rate_100": o["success_rate_100"],
                "success_rate_200": o["success_rate_200"],
                "success_rate_500": o["success_rate_500"],
                "mean_steps": o["mean_steps"],
                "seed_mean_score_std": o["seed_mean_score_std"],
            }
        )

    summary_rows = sorted(summary_rows, key=lambda x: x["mean_score"], reverse=True)

    logger.info(
        "\n%-20s %10s %10s %10s %10s %10s",
        "run_name",
        "mean",
        "std",
        "median",
        ">200%",
        ">500%",
    )
    logger.info("%s", "-" * 76)
    for row in summary_rows:
        logger.info(
            "%-20s %10.1f %10.1f %10.1f %9.1f%% %9.1f%%",
            row["run_name"],
            row["mean_score"],
            row["std_score"],
            row["median_score"],
            row["success_rate_200"],
            row["success_rate_500"],
        )

    result = {
        "which": which,
        "episodes_per_seed": episodes,
        "seeds": seeds,
        "summary": summary_rows,
        "details": comparisons,
    }

    if output:
        save_json(result, Path(output))

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate trained Chrome Dino DQN models")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    p_single = subparsers.add_parser("single", help="Evaluate one model/checkpoint")
    p_single.add_argument("--model", type=str, required=True, help="Checkpoint path or run directory")
    p_single.add_argument("--which", choices=["best", "final"], default="best")
    p_single.add_argument("--episodes", type=int, default=100)
    p_single.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_single.add_argument("--output", type=str, default=None)

    p_compare = subparsers.add_parser("compare", help="Evaluate and compare multiple models")
    p_compare.add_argument("--models", type=str, nargs="+", required=True, help="Checkpoint paths or run directories")
    p_compare.add_argument("--which", choices=["best", "final"], default="best")
    p_compare.add_argument("--episodes", type=int, default=100)
    p_compare.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_compare.add_argument("--output", type=str, default="results/model_comparison.json")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "single":
        result = evaluate_model(
            model=args.model,
            which=args.which,
            episodes=args.episodes,
            seeds=args.seeds,
        )
        if args.output:
            save_json(result, Path(args.output))
    elif args.mode == "compare":
        compare_models(
            models=args.models,
            which=args.which,
            episodes=args.episodes,
            seeds=args.seeds,
            output=args.output,
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
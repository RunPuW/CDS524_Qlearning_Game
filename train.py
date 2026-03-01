"""
Training entry point for Chrome Dino DQN.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from agent import DQNAgent
from config import GameConfig, TrainConfig
from environment import DinoGameEnv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _seed_everything(seed: int) -> None:
    """Seed numpy + torch for reproducibility."""
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _save_json(data: dict[str, Any], path: Path) -> None:
    """Save JSON with conversion for numpy scalar/array types."""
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
    for key, val in data.items():
        if isinstance(val, list):
            serializable[key] = [convert(v) for v in val]
        elif isinstance(val, dict):
            serializable[key] = {k: convert(v) for k, v in val.items()}
        else:
            serializable[key] = convert(val)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    logger.info("Saved JSON to %s", path)


def evaluate(
    checkpoint_path: str | Path,
    train_cfg: TrainConfig | None = None,
    game_cfg: GameConfig | None = None,
    num_episodes: int | None = None,
) -> dict[str, float]:
    """Run greedy evaluation with epsilon forced to 0.

    Args:
        checkpoint_path: Path to saved checkpoint.
        train_cfg: Training config used to build the agent.
        game_cfg: Environment config.
        num_episodes: Number of evaluation episodes.

    Returns:
        Dict of evaluation metrics.
    """
    cfg = train_cfg or TrainConfig()
    game_cfg = game_cfg or GameConfig()
    eval_episodes = num_episodes or cfg.eval_episodes

    _seed_everything(cfg.seed)

    env = DinoGameEnv(config=game_cfg, seed=cfg.seed)
    agent = DQNAgent(config=cfg)
    agent.load(checkpoint_path)

    # Critical: pure greedy evaluation, no exploration noise
    agent.epsilon = 0.0

    scores: list[float] = []
    rewards: list[float] = []
    steps_list: list[float] = []

    logger.info(
        "Evaluating checkpoint=%s for %d episodes (greedy, epsilon=0.0)",
        checkpoint_path,
        eval_episodes,
    )

    for _ in range(eval_episodes):
        state = env.reset()
        total_reward = 0.0
        done = False
        info = {"score": 0, "steps": 0}

        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, done, info = env.step(action)
            total_reward += reward
            state = next_state

        scores.append(float(info["score"]))
        rewards.append(float(total_reward))
        steps_list.append(float(info["steps"]))

    scores_arr = np.array(scores, dtype=np.float64)
    rewards_arr = np.array(rewards, dtype=np.float64)
    steps_arr = np.array(steps_list, dtype=np.float64)

    metrics = {
        "mean_score": float(scores_arr.mean()),
        "std_score": float(scores_arr.std()),
        "median_score": float(np.median(scores_arr)),
        "max_score": float(scores_arr.max()),
        "score_gt_100_pct": float((scores_arr > 100).mean() * 100.0),
        "mean_reward": float(rewards_arr.mean()),
        "mean_steps": float(steps_arr.mean()),
    }

    logger.info("=" * 60)
    logger.info(
        "Eval results | mean=%.1f std=%.1f median=%.1f max=%.0f >100=%.1f%%",
        metrics["mean_score"],
        metrics["std_score"],
        metrics["median_score"],
        metrics["max_score"],
        metrics["score_gt_100_pct"],
    )
    logger.info("=" * 60)

    return metrics


def train(
    train_cfg: TrainConfig | None = None,
    game_cfg: GameConfig | None = None,
    run_name: str = "double_dqn",
) -> dict[str, Any]:
    """Run a full DQN training session.

    Args:
        train_cfg: Training configuration.
        game_cfg: Game environment configuration.
        run_name: Experiment name used for checkpoint/result paths.

    Returns:
        Dict containing train history, eval metrics, and checkpoint directory.
    """
    cfg = train_cfg or TrainConfig()
    game_cfg = game_cfg or GameConfig()

    _seed_everything(cfg.seed)

    env = DinoGameEnv(config=game_cfg, seed=cfg.seed)
    agent = DQNAgent(config=cfg)

    ckpt_dir = Path("checkpoints") / run_name
    results_dir = Path("results")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    history: dict[str, Any] = {
        "episode_rewards": [],
        "episode_scores": [],
        "episode_steps": [],
        "episode_losses": [],
        "episode_epsilons": [],
        "episode_wall_times": [],
        "config": {
            "run_name": run_name,
            "use_double": cfg.use_double,
            "use_dueling": cfg.use_dueling,
            "use_per": cfg.use_per,
            "reward_version": cfg.reward_version,
            "seed": cfg.seed,
            "num_episodes": cfg.num_episodes,
            "learning_rate": cfg.learning_rate,
            "batch_size": cfg.batch_size,
            "save_freq": cfg.save_freq,
            "log_freq": cfg.log_freq,
            "eval_episodes": cfg.eval_episodes,
        },
    }

    best_avg_score = -float("inf")
    total_start = time.time()

    logger.info(
        "Starting training | run=%s episodes=%d double=%s dueling=%s per=%s seed=%d",
        run_name,
        cfg.num_episodes,
        cfg.use_double,
        cfg.use_dueling,
        cfg.use_per,
        cfg.seed,
    )

    # ── Shaped reward: only used when reward_version != "simple" ──
    # When "simple", we use env's built-in _default_reward() unchanged,
    # guaranteeing experiments 0-5 are bit-for-bit identical.
    use_shaped_reward = (cfg.reward_version != "simple")
    if use_shaped_reward:
        from reward import get_reward_calculator
        reward_calc = get_reward_calculator(cfg.reward_version)
        logger.info("Using external reward calculator: %s", cfg.reward_version)

    for episode in range(cfg.num_episodes):
        ep_start = time.time()
        state = env.reset()
        if use_shaped_reward:
            reward_calc.reset()
        total_reward = 0.0
        ep_losses: list[float] = []
        done = False
        info = {"score": 0, "steps": 0}

        while not done:
            action = agent.select_action(state, training=True)
            next_state, env_reward, done, info = env.step(action)

            # Use shaped reward only for experiment 6; otherwise env default
            if use_shaped_reward:
                reward = reward_calc.compute(info)
            else:
                reward = env_reward

            agent.store_transition(state, action, reward, next_state, done)

            if agent.total_steps % cfg.train_freq == 0:
                loss = agent.train_step()
                if loss is not None:
                    ep_losses.append(float(loss))

            total_reward += reward
            state = next_state

        # Episode bookkeeping
        agent.decay_epsilon()
        agent.episodes += 1

        ep_score = int(info["score"])
        ep_steps = int(info["steps"])
        ep_wall = float(time.time() - ep_start)
        avg_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

        history["episode_rewards"].append(float(total_reward))
        history["episode_scores"].append(ep_score)
        history["episode_steps"].append(ep_steps)
        history["episode_losses"].append(avg_loss)
        history["episode_epsilons"].append(float(agent.epsilon))
        history["episode_wall_times"].append(ep_wall)

        if (episode + 1) % cfg.log_freq == 0:
            recent = min(50, episode + 1)
            avg_score = float(np.mean(history["episode_scores"][-recent:]))
            avg_reward = float(np.mean(history["episode_rewards"][-recent:]))
            total_elapsed = float(time.time() - total_start)

            logger.info(
                "Ep %4d/%d | Score %3d (avg50: %6.1f) | Reward %7.1f | "
                "Loss %.4f | ε %.4f | Buf %d | %.1fs",
                episode + 1,
                cfg.num_episodes,
                ep_score,
                avg_score,
                avg_reward,
                avg_loss,
                agent.epsilon,
                len(agent.memory),
                total_elapsed,
            )

            # Save best model based on rolling avg50
            if avg_score > best_avg_score and (episode + 1) >= 50:
                best_avg_score = avg_score
                agent.save(ckpt_dir / "best_model.pth")

        # Periodic checkpoint
        if (episode + 1) % cfg.save_freq == 0:
            agent.save(ckpt_dir / f"ep{episode + 1}.pth")

    total_elapsed = float(time.time() - total_start)
    agent.save(ckpt_dir / "final_model.pth")

    scores = np.array(history["episode_scores"], dtype=np.float64)

    logger.info("=" * 60)
    logger.info("Training complete in %.1fs", total_elapsed)
    logger.info(
        "Final 100 eps: mean=%.1f, std=%.1f, max=%.0f, >100: %d%%",
        float(scores[-100:].mean()),
        float(scores[-100:].std()),
        float(scores[-100:].max()),
        int((scores[-100:] > 100).mean() * 100),
    )
    logger.info("=" * 60)

    history_path = results_dir / f"{run_name}_train_history.json"
    _save_json(history, history_path)

    eval_metrics = evaluate(
        checkpoint_path=ckpt_dir / "final_model.pth",
        train_cfg=cfg,
        game_cfg=game_cfg,
        num_episodes=cfg.eval_episodes,
    )

    eval_path = results_dir / f"{run_name}_eval.json"
    _save_json(eval_metrics, eval_path)

    return {
        "history": history,
        "eval": eval_metrics,
        "checkpoint_dir": str(ckpt_dir),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate DQN on Chrome Dino")

    parser.add_argument("--episodes", type=int, default=1500, help="Training episodes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # Support both new and old flag styles
    parser.add_argument(
        "--use-double",
        "--double",
        dest="use_double",
        action="store_true",
        help="Use Double DQN",
    )
    parser.add_argument(
        "--use-dueling",
        "--dueling",
        dest="use_dueling",
        action="store_true",
        help="Use Dueling DQN",
    )
    parser.add_argument(
        "--use-per",
        "--per",
        dest="use_per",
        action="store_true",
        help="Use Prioritized Experience Replay",
    )

    # Keep default consistent with TrainConfig.learning_rate
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--log-freq", type=int, default=10, help="Log every N episodes")
    parser.add_argument("--save-freq", type=int, default=100, help="Save every N episodes")
    parser.add_argument("--eval-episodes", type=int, default=100, help="Greedy eval episodes")
    parser.add_argument("--name", type=str, default="double_dqn", help="Run name for checkpoints/results")

    # Reward version for experiment 6
    parser.add_argument(
        "--reward-version",
        type=str,
        default="simple",
        choices=["simple", "shaped"],
        help="Reward strategy: 'simple' (env default) or 'shaped' (multi-component)",
    )

    parser.add_argument("--eval-only", action="store_true", help="Only evaluate a saved checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/double_dqn/final_model.pth",
        help="Checkpoint path for eval-only",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = TrainConfig(
        num_episodes=args.episodes,
        seed=args.seed,
        use_double=args.use_double,
        use_dueling=args.use_dueling,
        use_per=args.use_per,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        eval_episodes=args.eval_episodes,
        reward_version=args.reward_version,
    )

    if args.eval_only:
        metrics = evaluate(
            checkpoint_path=args.checkpoint,
            train_cfg=cfg,
            num_episodes=args.eval_episodes,
        )
        results_dir = Path("results")
        results_dir.mkdir(parents=True, exist_ok=True)
        out_path = results_dir / f"{args.name}_eval.json"
        _save_json(metrics, out_path)
    else:
        train(train_cfg=cfg, run_name=args.name)


if __name__ == "__main__":
    main()
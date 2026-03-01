"""
Tabular Q-learning baseline for Chrome Dino game.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import GameConfig, TabularConfig
from environment import DinoGameEnv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class TabularQLearning:
    """Tabular Q-learning baseline for Chrome Dino.

    Discretization uses:
        - nearest obstacle distance bin
        - obstacle type
        - dino phase: ground / rising / falling / ducking
        - speed bin

    Total state count is computed dynamically from TabularConfig bins.
    """

    _OBS_TYPE_MAP = {"cactus_small": 0, "cactus_large": 1, "bird": 2, "none": 0}

    def __init__(self, config: TabularConfig | None = None) -> None:
        self.cfg = config or TabularConfig()
        self.rng = np.random.RandomState(self.cfg.seed)

        self.n_dist = len(self.cfg.distance_bins) + 1
        self.n_obs = 3
        self.n_dino = 4
        self.n_speed = len(self.cfg.speed_bins) + 1
        self.n_actions = 3

        self.q_table = np.zeros(
            (self.n_dist, self.n_obs, self.n_dino, self.n_speed, self.n_actions),
            dtype=np.float64,
        )

        self.epsilon = self.cfg.epsilon_start
        self.total_states = self.n_dist * self.n_obs * self.n_dino * self.n_speed
        logger.info(
            "Tabular agent: %d discrete states × %d actions = %d Q-values",
            self.total_states,
            self.n_actions,
            self.total_states * self.n_actions,
        )

    def discretize(
        self, state: np.ndarray, info: dict[str, Any]
    ) -> tuple[int, int, int, int]:
        """Convert continuous state + info dict to discrete Q-table indices."""
        dist = float(info.get("nearest_obstacle_dist", 999.0))
        distance_bin = np.searchsorted(self.cfg.distance_bins, dist)

        obs_type_str = info.get("nearest_obstacle_type", "none")
        obs_type = self._OBS_TYPE_MAP.get(obs_type_str, 0)

        is_jumping = state[2] > 0.5
        is_ducking = state[3] > 0.5
        dino_vy = float(info.get("dino_vy", 0.0))

        if is_ducking:
            dino_state = 3  # ducking
        elif is_jumping and dino_vy < 0:
            dino_state = 1  # rising
        elif is_jumping and dino_vy >= 0:
            dino_state = 2  # falling
        else:
            dino_state = 0  # ground

        speed = float(info.get("game_speed", 6.0))
        speed_bin = np.searchsorted(self.cfg.speed_bins, speed)

        return int(distance_bin), int(obs_type), int(dino_state), int(speed_bin)

    def select_action(
        self, disc_state: tuple[int, int, int, int], training: bool = True
    ) -> int:
        """Select an action with epsilon-greedy exploration."""
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.randint(0, self.n_actions))
        return int(np.argmax(self.q_table[disc_state]))

    def update(
        self,
        state: tuple[int, int, int, int],
        action: int,
        reward: float,
        next_state: tuple[int, int, int, int],
        done: bool,
    ) -> float:
        """Apply one tabular Q-learning update and return absolute TD error."""
        current_q = self.q_table[state + (action,)]
        next_max_q = 0.0 if done else float(np.max(self.q_table[next_state]))
        target = reward + self.cfg.gamma * next_max_q
        td_error = target - current_q
        self.q_table[state + (action,)] += self.cfg.learning_rate * td_error
        return float(abs(td_error))

    def decay_epsilon(self) -> None:
        """Decay exploration after each episode."""
        self.epsilon = max(self.cfg.epsilon_min, self.epsilon * self.cfg.epsilon_decay)

    def save(self, path: str | Path) -> None:
        """Save Q-table and epsilon."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, q_table=self.q_table, epsilon=self.epsilon)
        logger.info("Saved Q-table to %s", path)

    def load(self, path: str | Path) -> None:
        """Load Q-table and epsilon."""
        data = np.load(path)
        self.q_table = data["q_table"]
        self.epsilon = float(data["epsilon"])


def evaluate_tabular(
    checkpoint_path: str | Path = "checkpoints/tabular_final.npz",
    tab_cfg: TabularConfig | None = None,
    game_cfg: GameConfig | None = None,
    num_episodes: int = 100,
) -> dict[str, float]:
    """Evaluate a trained agent with epsilon=0 and no Q-table updates."""
    cfg = tab_cfg or TabularConfig()
    game_cfg = game_cfg or GameConfig()

    env = DinoGameEnv(config=game_cfg, seed=cfg.seed)
    agent = TabularQLearning(config=cfg)
    agent.load(checkpoint_path)
    agent.epsilon = 0.0

    scores: list[int] = []
    rewards: list[float] = []

    logger.info(
        "Evaluating tabular Q-learning: %d episodes, epsilon=0.0", num_episodes
    )

    for _ in range(num_episodes):
        state_vec = env.reset()
        info = {
            "nearest_obstacle_dist": float("inf"),
            "nearest_obstacle_type": "none",
            "game_speed": env.game_speed,
            "dino_vy": 0.0,
        }
        disc_state = agent.discretize(state_vec, info)

        done = False
        total_reward = 0.0

        while not done:
            action = agent.select_action(disc_state, training=False)
            next_state_vec, reward, done, info = env.step(action)
            disc_state = agent.discretize(next_state_vec, info)
            total_reward += reward

        scores.append(int(info["score"]))
        rewards.append(float(total_reward))

    scores_arr = np.array(scores, dtype=np.float64)
    rewards_arr = np.array(rewards, dtype=np.float64)

    metrics = {
        "mean_score": float(scores_arr.mean()),
        "std_score": float(scores_arr.std()),
        "max_score": float(scores_arr.max()),
        "median_score": float(np.median(scores_arr)),
        "score_gt_100_pct": float((scores_arr > 100).mean() * 100.0),
        "mean_reward": float(rewards_arr.mean()),
    }

    logger.info("=" * 60)
    logger.info("Greedy evaluation done")
    logger.info(
        "Mean=%.1f | Std=%.1f | Median=%.1f | Max=%.0f | >100=%.1f%%",
        metrics["mean_score"],
        metrics["std_score"],
        metrics["median_score"],
        metrics["max_score"],
        metrics["score_gt_100_pct"],
    )
    logger.info("=" * 60)

    Path("results").mkdir(exist_ok=True)
    with open("results/tabular_eval.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def train_tabular(
    tab_cfg: TabularConfig | None = None,
    game_cfg: GameConfig | None = None,
    log_freq: int = 500,
) -> dict[str, list[float]]:
    """Train tabular Q-learning and save both history and final checkpoint."""
    cfg = tab_cfg or TabularConfig()
    game_cfg = game_cfg or GameConfig()

    np.random.seed(cfg.seed)
    env = DinoGameEnv(config=game_cfg, seed=cfg.seed)
    agent = TabularQLearning(config=cfg)

    history: dict[str, list[float]] = {
        "episode_scores": [],
        "episode_rewards": [],
        "episode_td_errors": [],
        "episode_epsilons": [],
    }

    total_start = time.time()
    logger.info(
        "Training tabular Q-learning: %d episodes, seed=%d",
        cfg.num_episodes,
        cfg.seed,
    )

    for episode in range(cfg.num_episodes):
        state_vec = env.reset()
        info = {
            "nearest_obstacle_dist": float("inf"),
            "nearest_obstacle_type": "none",
            "game_speed": env.game_speed,
            "dino_vy": 0.0,
        }
        disc_state = agent.discretize(state_vec, info)

        total_reward = 0.0
        td_errors: list[float] = []
        done = False

        while not done:
            action = agent.select_action(disc_state, training=True)
            next_state_vec, reward, done, info = env.step(action)
            next_disc_state = agent.discretize(next_state_vec, info)

            td = agent.update(disc_state, action, reward, next_disc_state, done)
            td_errors.append(td)

            total_reward += reward
            disc_state = next_disc_state

        agent.decay_epsilon()

        ep_score = float(info["score"])
        history["episode_scores"].append(ep_score)
        history["episode_rewards"].append(float(total_reward))
        history["episode_td_errors"].append(float(np.mean(td_errors)))
        history["episode_epsilons"].append(float(agent.epsilon))

        if (episode + 1) % log_freq == 0:
            recent = min(100, episode + 1)
            avg_score = float(np.mean(history["episode_scores"][-recent:]))
            max_score = float(np.max(history["episode_scores"][-recent:]))
            avg_td = float(np.mean(td_errors))
            logger.info(
                "Ep %5d/%d | Score %3.0f (avg100: %6.1f, max: %3.0f) | "
                "ε %.4f | TD %.4f",
                episode + 1,
                cfg.num_episodes,
                ep_score,
                avg_score,
                max_score,
                agent.epsilon,
                avg_td,
            )

    elapsed = time.time() - total_start
    scores = np.array(history["episode_scores"], dtype=np.float64)
    visited_states = int(np.count_nonzero(np.any(agent.q_table != 0, axis=-1)))

    logger.info("=" * 60)
    logger.info("Tabular training done in %.1fs", elapsed)
    logger.info(
        "Last 100: mean=%.1f, std=%.1f, max=%.0f, >100: %d%%",
        float(scores[-100:].mean()),
        float(scores[-100:].std()),
        float(scores[-100:].max()),
        int((scores[-100:] > 100).mean() * 100),
    )
    logger.info(
        "States visited: %d / %d (%.1f%%)",
        visited_states,
        agent.total_states,
        visited_states / agent.total_states * 100.0,
    )
    logger.info("=" * 60)

    Path("checkpoints").mkdir(exist_ok=True)
    agent.save("checkpoints/tabular_final.npz")

    Path("results").mkdir(exist_ok=True)
    with open("results/tabular_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f)

    evaluate_tabular(
        checkpoint_path="checkpoints/tabular_final.npz",
        tab_cfg=cfg,
        game_cfg=game_cfg,
        num_episodes=100,
    )

    return history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate tabular Q-learning")
    parser.add_argument("--episodes", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.97)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.9995)
    parser.add_argument("--log-freq", type=int, default=500)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/tabular_final.npz"
    )
    parser.add_argument("--eval-episodes", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TabularConfig(
        num_episodes=args.episodes,
        seed=args.seed,
        learning_rate=args.lr,
        gamma=args.gamma,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        distance_bins=(0, 45, 80, 115, 160, 230, 330),
        speed_bins=(0, 7.0, 9.5),
    )

    if args.eval_only:
        evaluate_tabular(
            checkpoint_path=args.checkpoint,
            tab_cfg=cfg,
            num_episodes=args.eval_episodes,
        )
    else:
        train_tabular(tab_cfg=cfg, log_freq=args.log_freq)


if __name__ == "__main__":
    main()
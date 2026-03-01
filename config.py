"""Centralized configuration for Chrome Dino DQN project.

All hyperparameters and game constants are defined here as frozen dataclasses
to ensure reproducibility and prevent accidental mutation during training.
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class GameConfig:
    """Game environment constants.

    These mirror the Chrome Dino physics as closely as practical
    for a simplified Pygame-free recreation.
    """

    # Screen geometry (logical pixels, not rendered)
    screen_width: int = 600
    screen_height: int = 150

    # Dino dimensions and position
    dino_width: int = 44
    dino_height: int = 47
    dino_duck_height: int = 30
    dino_x: int = 80  # Fixed horizontal position
    ground_y: int = 110  # Ground level (top of dino feet)

    # Physics
    gravity: float = 1.2
    jump_velocity: float = -15.0

    # Speed progression
    initial_speed: float = 6.0
    max_speed: float = 13.0
    speed_increment: float = 0.5
    speed_increment_interval: int = 100  # Score interval for speed-up

    # Obstacle spawning
    min_obstacle_gap: int = 200  # Minimum pixel gap between obstacles
    max_obstacle_gap: int = 400
    bird_speed_threshold: float = 8.0  # Speed before birds can appear

    # Collision tolerance (shrink hitboxes for fairness)
    dino_hitbox_shrink: int = 5
    obstacle_hitbox_shrink: int = 3

    # Maximum steps per episode (prevents infinite runs during debug)
    max_steps_per_episode: int = 10000


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters.

    Defaults are tuned for the 17-dim structured state space.
    Based on yzheng51's tuning results, adapted for our controlled env.
    """

    # Core DQN
    learning_rate: float = 5e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 30000
    target_update_freq: int = 200
    train_freq: int = 2  # Train every N env steps

    # Epsilon schedule
    epsilon_start: float = 1.0
    epsilon_min: float = 0.02
    epsilon_decay: float = 0.995

    # Network architecture
    hidden_dim: int = 128
    state_dim: int = 17
    action_dim: int = 3

    # PER hyperparameters (from Howuhh/Schaul et al.)
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_increment: float = 0.001
    per_epsilon: float = 1e-5

    # Algorithm flags (single Agent class, toggled by config)
    use_double: bool = False
    use_dueling: bool = False
    use_per: bool = False

    # Reward strategy
    reward_version: Literal["simple", "shaped"] = "simple"

    # Training duration
    num_episodes: int = 1500
    eval_episodes: int = 100

    # Checkpointing
    save_freq: int = 100
    log_freq: int = 10

    # Reproducibility
    seed: int = 42

    # Gradient clipping
    max_grad_norm: float = 10.0


@dataclass(frozen=True)
class TabularConfig:
    """Tabular Q-learning baseline configuration.

    State is discretized into bins for a compact Q-table.
    Total states: 5 × 3 × 3 × 3 = 135, times 3 actions = 405 Q-values.
    """
    learning_rate: float = 0.05
    gamma: float = 0.97
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.9995
    num_episodes: int = 15000
    seed: int = 42

    # Discretization bins
    distance_bins: tuple = (0, 45, 80, 115, 160, 230, 330)
    speed_bins: tuple = (0, 7.0, 9.5)


# ── Preset experiment configurations ────────────────────────────────

EXPERIMENT_CONFIGS: dict[str, dict] = {
    "tabular": {
        "agent_type": "tabular",
    },
    "vanilla_dqn": {
        "use_double": False,
        "use_dueling": False,
        "use_per": False,
        "reward_version": "simple",
    },
    "double_dqn": {
        "use_double": True,
        "use_dueling": False,
        "use_per": False,
        "reward_version": "simple",
    },
    "dueling_dqn": {
        "use_double": False,
        "use_dueling": True,
        "use_per": False,
        "reward_version": "simple",
    },
    "dueling_double_dqn": {
        "use_double": True,
        "use_dueling": True,
        "use_per": False,
        "reward_version": "simple",
    },
    "full_dqn": {
        "use_double": True,
        "use_dueling": True,
        "use_per": True,
        "reward_version": "simple",
    },
    "full_dqn_shaped": {
        "use_double": True,
        "use_dueling": True,
        "use_per": True,
        "reward_version": "shaped",
    },
}

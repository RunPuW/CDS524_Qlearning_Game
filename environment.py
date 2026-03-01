"""Chrome Dino Game environment for reinforcement learning.

Pure-logic implementation with no rendering dependency.
Follows the Gymnasium-style reset/step interface.

Key design choices:
    - 17-dimensional structured state vector (not pixel-based)
    - 3 discrete actions: DO_NOTHING=0, JUMP=1, DUCK=2
    - AABB collision detection with forgiving hitbox shrinkage
    - Deterministic given a fixed seed (np.random.RandomState)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, NamedTuple

import numpy as np

from config import GameConfig

logger = logging.getLogger(__name__)


# ── Public types ────────────────────────────────────────────────────

class Action(IntEnum):
    """Discrete action space."""

    DO_NOTHING = 0
    JUMP = 1
    DUCK = 2


class StepResult(NamedTuple):
    """Return type of DinoGameEnv.step()."""

    state: np.ndarray
    reward: float
    done: bool
    info: dict[str, Any]


@dataclass
class Obstacle:
    """A single obstacle on the game field."""

    x: float
    y: float
    width: int
    height: int
    obstacle_type: str  # "cactus_small", "cactus_large", "bird"
    passed: bool = False  # Tracks whether the dino has passed this obstacle


# ── Internal helpers ────────────────────────────────────────────────

@dataclass(frozen=True)
class AABB:
    """Axis-Aligned Bounding Box for collision detection."""

    x: float
    y: float
    w: int
    h: int

    def shrink(self, dx: int, dy: int) -> AABB:
        """Return a box shrunken by dx,dy on each side."""
        return AABB(
            x=self.x + dx,
            y=self.y + dy,
            w=max(self.w - 2 * dx, 1),
            h=max(self.h - 2 * dy, 1),
        )

    def intersects(self, other: AABB) -> bool:
        """Check AABB overlap."""
        return (
            self.x < other.x + other.w
            and self.x + self.w > other.x
            and self.y < other.y + other.h
            and self.y + self.h > other.y
        )


# ── Obstacle templates ──────────────────────────────────────────────

_OBSTACLE_TEMPLATES = [
    {"type": "cactus_small", "width": 17, "height": 35, "y_offset": 0},
    {"type": "cactus_large", "width": 25, "height": 50, "y_offset": -15},
    {"type": "bird", "width": 46, "height": 40, "y_offset": -60},
]


# ── Main environment ────────────────────────────────────────────────

class DinoGameEnv:
    """Chrome Dino Game environment.

    Args:
        config: Game configuration parameters.
        seed: Random seed for reproducibility.

    Example:
        >>> env = DinoGameEnv(seed=42)
        >>> state = env.reset()
        >>> next_state, reward, done, info = env.step(Action.JUMP)
    """

    def __init__(self, config: GameConfig | None = None, seed: int = 42) -> None:
        self.cfg = config or GameConfig()
        self._rng = np.random.RandomState(seed)

        # Mutable game state (set in reset)
        self._dino_y: float = 0.0
        self._dino_vy: float = 0.0
        self._is_jumping: bool = False
        self._is_ducking: bool = False
        self._obstacles: list[Obstacle] = []
        self._score: int = 0
        self._game_speed: float = 0.0
        self._steps: int = 0
        self._gap_counter: float = 0.0  # Pixels until next spawn allowed
        self._obstacles_passed_this_step: int = 0  # Track newly passed obstacles

        self._initialized = False

    # ── Public interface ────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        """Reset environment to initial state.

        Returns:
            Initial 17-dim state vector.
        """
        self._dino_y = float(self.cfg.ground_y)
        self._dino_vy = 0.0
        self._is_jumping = False
        self._is_ducking = False
        self._obstacles = []
        self._score = 0
        self._game_speed = self.cfg.initial_speed
        self._steps = 0
        self._gap_counter = 0.0
        self._obstacles_passed_this_step = 0

        # Spawn one obstacle so the agent always has something to react to
        self._spawn_obstacle()

        self._initialized = True
        return self._get_state()

    def step(self, action: int) -> StepResult:
        """Execute one environment step.

        Args:
            action: 0=DO_NOTHING, 1=JUMP, 2=DUCK.

        Returns:
            StepResult(state, reward, done, info).

        Raises:
            RuntimeError: If called before reset().
            ValueError: If action not in {0, 1, 2}.
        """
        if not self._initialized:
            raise RuntimeError("Must call reset() before step().")
        if action not in (0, 1, 2):
            raise ValueError(f"Invalid action {action}. Must be 0, 1, or 2.")

        # 1. Execute action
        self._execute_action(Action(action))

        # 2. Update physics
        self._update_physics()

        # 3. Move and spawn obstacles (includes passing detection)
        self._update_obstacles()

        # 4. Check collisions
        collision = self._check_collision()

        # 5. Update score and speed
        self._update_score()
        self._steps += 1

        # 6. Check episode termination
        done = collision or self._steps >= self.cfg.max_steps_per_episode

        # 7. Build info dict (raw game state for reward calculation / logging)
        info = self._build_info(action, collision)

        # 8. Simple default reward (reward shaping is in reward.py)
        reward = self._default_reward(collision)

        return StepResult(
            state=self._get_state(),
            reward=reward,
            done=done,
            info=info,
        )

    # ── Game state accessors (read-only, for external use) ──────────

    @property
    def score(self) -> int:
        return self._score

    @property
    def game_speed(self) -> float:
        return self._game_speed

    @property
    def obstacles(self) -> list[Obstacle]:
        return list(self._obstacles)

    @property
    def dino_y(self) -> float:
        return self._dino_y

    @property
    def is_jumping(self) -> bool:
        return self._is_jumping

    @property
    def is_ducking(self) -> bool:
        return self._is_ducking

    # ── Internal logic ──────────────────────────────────────────────

    def _execute_action(self, action: Action) -> None:
        """Apply action to dino state with physical constraints."""
        if action == Action.JUMP and not self._is_jumping:
            self._dino_vy = self.cfg.jump_velocity
            self._is_jumping = True
            self._is_ducking = False
        elif action == Action.DUCK and not self._is_jumping:
            self._is_ducking = True
        elif action == Action.DO_NOTHING:
            # On ground: stop ducking. In air: continue trajectory.
            if not self._is_jumping:
                self._is_ducking = False

    def _update_physics(self) -> None:
        """Apply gravity and landing detection."""
        if self._is_jumping:
            self._dino_vy += self.cfg.gravity
            self._dino_y += self._dino_vy

            if self._dino_y >= self.cfg.ground_y:
                self._dino_y = float(self.cfg.ground_y)
                self._dino_vy = 0.0
                self._is_jumping = False

    def _update_obstacles(self) -> None:
        """Move existing obstacles and spawn new ones.

        FIXED: Now correctly tracks newly passed obstacles per step.
        """
        # Reset counter at the start of each step
        self._obstacles_passed_this_step = 0

        # Move all obstacles leftward
        for obs in self._obstacles:
            obs.x -= self._game_speed

            # Mark as passed when dino clears the right edge
            if not obs.passed and obs.x + obs.width < self.cfg.dino_x:
                obs.passed = True
                self._obstacles_passed_this_step += 1  # ✅ Count this step

        # Remove off-screen obstacles
        self._obstacles = [o for o in self._obstacles if o.x > -60]

        # Decrease gap counter
        self._gap_counter -= self._game_speed

        # Spawn new obstacle if gap is satisfied
        if self._gap_counter <= 0 and self._should_spawn():
            self._spawn_obstacle()
            gap_pixels = self._rng.randint(
                self.cfg.min_obstacle_gap, self.cfg.max_obstacle_gap + 1
            )
            self._gap_counter = float(gap_pixels)

    def _should_spawn(self) -> bool:
        """Decide whether to spawn based on current obstacles."""
        if not self._obstacles:
            return True
        rightmost_x = max(o.x for o in self._obstacles)
        return rightmost_x < self.cfg.screen_width - self.cfg.min_obstacle_gap

    def _spawn_obstacle(self) -> None:
        """Add a random obstacle at the right edge of the screen."""
        # Filter templates by current speed
        if self._game_speed < self.cfg.bird_speed_threshold:
            candidates = _OBSTACLE_TEMPLATES[:2]  # Cactus only
        else:
            candidates = _OBSTACLE_TEMPLATES  # Cactus + bird

        idx = self._rng.randint(0, len(candidates))
        tmpl = candidates[idx]

        obs = Obstacle(
            x=float(self.cfg.screen_width),
            y=float(self.cfg.ground_y + tmpl["y_offset"]),
            width=tmpl["width"],
            height=tmpl["height"],
            obstacle_type=tmpl["type"],
        )
        self._obstacles.append(obs)

    def _check_collision(self) -> bool:
        """AABB collision between dino and obstacles."""
        dino_h = (
            self.cfg.dino_duck_height if self._is_ducking else self.cfg.dino_height
        )
        dino_top = (
            self._dino_y + (self.cfg.dino_height - self.cfg.dino_duck_height)
            if self._is_ducking
            else self._dino_y
        )

        dino_box = AABB(
            x=float(self.cfg.dino_x),
            y=dino_top,
            w=self.cfg.dino_width,
            h=dino_h,
        ).shrink(self.cfg.dino_hitbox_shrink, self.cfg.dino_hitbox_shrink)

        for obs in self._obstacles:
            obs_box = AABB(
                x=obs.x, y=obs.y, w=obs.width, h=obs.height
            ).shrink(self.cfg.obstacle_hitbox_shrink, self.cfg.obstacle_hitbox_shrink)
            if dino_box.intersects(obs_box):
                return True

        return False

    def _update_score(self) -> None:
        """Increment score and adjust speed at milestones."""
        self._score += 1
        if (
            self._score % self.cfg.speed_increment_interval == 0
            and self._game_speed < self.cfg.max_speed
        ):
            self._game_speed += self.cfg.speed_increment

    def _default_reward(self, collision: bool) -> float:
        """Minimal reward signal. See reward.py for shaped versions.

        FIXED: Now uses _obstacles_passed_this_step counter for accurate tracking.

        - Collision: -10.0
        - Alive: +0.1
        - Passed an obstacle this step: +5.0 per obstacle
        """
        if collision:
            return -10.0

        # Base survival reward + bonus for passing obstacles
        reward = 0.1 + (5.0 * self._obstacles_passed_this_step)
        return reward

    # ── State representation ────────────────────────────────────────

    def _get_state(self) -> np.ndarray:
        """Build the 17-dimensional state vector.

        Layout:
            [0]  dino_y / screen_height           (normalized height)
            [1]  dino_vy / 20                      (normalized velocity)
            [2]  is_jumping                        (binary)
            [3]  is_ducking                        (binary)
            [4]  game_speed / max_speed            (normalized speed)
            [5..8]   obstacle_1: dist, y, width, is_bird
            [9..12]  obstacle_2: dist, y, width, is_bird
            [13..16] obstacle_3: dist, y, width, is_bird
        """
        # Sort obstacles by x position (leftmost first = nearest)
        sorted_obs = sorted(self._obstacles, key=lambda o: o.x)

        obs_features: list[float] = []
        for i in range(3):
            if i < len(sorted_obs):
                o = sorted_obs[i]
                obs_features.extend([
                    (o.x - self.cfg.dino_x) / self.cfg.screen_width,
                    o.y / self.cfg.screen_height,
                    o.width / 50.0,
                    1.0 if o.obstacle_type == "bird" else 0.0,
                ])
            else:
                # No obstacle: large distance, neutral values
                obs_features.extend([2.0, 0.0, 0.0, 0.0])

        state = np.array(
            [
                self._dino_y / self.cfg.screen_height,
                np.clip(self._dino_vy / 20.0, -1.0, 1.0),
                1.0 if self._is_jumping else 0.0,
                1.0 if self._is_ducking else 0.0,
                self._game_speed / self.cfg.max_speed,
                *obs_features,
            ],
            dtype=np.float32,
        )

        assert state.shape == (17,), f"State shape mismatch: {state.shape}"
        return state

    def _build_info(self, action: int, collision: bool) -> dict[str, Any]:
        """Build info dict for logging and external reward calculators."""
        sorted_obs = sorted(self._obstacles, key=lambda o: o.x)
        nearest = sorted_obs[0] if sorted_obs else None

        return {
            "score": self._score,
            "game_speed": self._game_speed,
            "steps": self._steps,
            "collision": collision,
            "action": action,
            "dino_y": self._dino_y,
            "dino_vy": self._dino_vy,
            "is_jumping": self._is_jumping,
            "is_ducking": self._is_ducking,
            "nearest_obstacle_dist": (
                nearest.x - self.cfg.dino_x if nearest else float("inf")
            ),
            "nearest_obstacle_type": (
                nearest.obstacle_type if nearest else "none"
            ),
            "num_obstacles": len(self._obstacles),
            "obstacles_passed": sum(1 for o in self._obstacles if o.passed),
            "obstacles_passed_this_step": self._obstacles_passed_this_step,  # New!
        }

    # ── Utility ─────────────────────────────────────────────────────

    def seed(self, seed: int) -> None:
        """Re-seed the RNG (useful for evaluation reproducibility)."""
        self._rng = np.random.RandomState(seed)

    def get_raw_state(self) -> dict[str, Any]:
        """Return full internal state as a dict (for debugging / rendering)."""
        return {
            "dino_y": self._dino_y,
            "dino_vy": self._dino_vy,
            "is_jumping": self._is_jumping,
            "is_ducking": self._is_ducking,
            "game_speed": self._game_speed,
            "score": self._score,
            "steps": self._steps,
            "obstacles": [
                {
                    "x": o.x,
                    "y": o.y,
                    "width": o.width,
                    "height": o.height,
                    "type": o.obstacle_type,
                    "passed": o.passed,
                }
                for o in self._obstacles
            ],
        }
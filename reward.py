from __future__ import annotations

from typing import Any, Protocol


class RewardCalculator(Protocol):
    """Protocol for reward calculators (duck-typed interface)."""

    def compute(self, info: dict[str, Any]) -> float:
        """Compute reward from environment info dict."""
        ...

    def reset(self) -> None:
        """Reset internal state between episodes."""
        ...


class SimpleReward:
    """V1: Minimal reward — survival bonus + death penalty.

    This tests whether DQN can learn from sparse signal alone.

    Rewards:
        - Each step alive: +0.1
        - Collision (death): -10.0
        - Passed an obstacle: +5.0
    """

    def __init__(self) -> None:
        self._prev_obstacles_passed = 0

    def compute(self, info: dict[str, Any]) -> float:
        if info["collision"]:
            return -10.0

        reward = 0.1  # Survival bonus

        # Obstacle-passing bonus
        current_passed = info.get("obstacles_passed", 0)
        newly_passed = current_passed - self._prev_obstacles_passed
        if newly_passed > 0:
            reward += 5.0 * newly_passed
        self._prev_obstacles_passed = current_passed

        return reward

    def reset(self) -> None:
        self._prev_obstacles_passed = 0


class ShapedReward:

    def __init__(self) -> None:
        self._prev_obstacles_passed = 0
        self._prev_score = 0

    def compute(self, info: dict[str, Any]) -> float:
        if info["collision"]:
            # Scale death penalty by speed — dying at high speed is
            # more informative than dying at low speed
            speed_factor = info.get("game_speed", 6.0) / 13.0
            return -10.0 * (1.0 + speed_factor)

        reward = 0.0

        # ── Component 1: Survival bonus ──
        reward += 0.1

        # ── Component 2: Obstacle-passing bonus (higher than v1) ──
        current_passed = info.get("obstacles_passed", 0)
        newly_passed = current_passed - self._prev_obstacles_passed
        if newly_passed > 0:
            reward += 10.0 * newly_passed
        self._prev_obstacles_passed = current_passed

        # ── Component 3: Proximity shaping ──
        dist = info.get("nearest_obstacle_dist", 999)
        if dist < 200:
            # Small negative that increases as obstacle gets closer
            # Range: 0 (far) to -0.3 (very close)
            proximity_penalty = -0.3 * (1.0 - dist / 200.0)
            reward += proximity_penalty

        # ── Component 4: Speed bonus ──
        speed = info.get("game_speed", 6.0)
        speed_bonus = 0.02 * (speed - 6.0) / 7.0  # 0 at min speed, 0.02 at max
        reward += max(0.0, speed_bonus)

        # ── Component 5: Action appropriateness ──
        action = info.get("action", 0)
        obs_type = info.get("nearest_obstacle_type", "none")

        if dist < 120:  # Only shape near obstacles
            if action == 1 and obs_type in ("cactus_small", "cactus_large"):
                # Good: jumping near a cactus
                reward += 0.5
            elif action == 2 and obs_type == "bird":
                # Good: ducking near a bird
                reward += 0.5
            elif action == 1 and obs_type == "bird" and not info.get("is_jumping", False):
                # Risky: jumping at a bird (might collide mid-air)
                reward -= 0.2

        # Penalize unnecessary jumping when no obstacle is near
        if action == 1 and dist > 250:
            reward -= 0.1  # Wasteful jump

        return reward

    def reset(self) -> None:
        self._prev_obstacles_passed = 0
        self._prev_score = 0



_REWARD_MAP = {
    "simple": SimpleReward,
    "shaped": ShapedReward,
}


def get_reward_calculator(name: str = "simple") -> RewardCalculator:

    if name not in _REWARD_MAP:
        raise KeyError(
            f"Unknown reward '{name}'. Available: {list(_REWARD_MAP.keys())}"
        )
    return _REWARD_MAP[name]()
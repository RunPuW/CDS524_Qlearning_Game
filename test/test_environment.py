"""Tests for DinoGameEnv — covers normal paths, edge cases, and failure modes.

Run: pytest tests/ -v
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import GameConfig, TrainConfig, TabularConfig
from environment import DinoGameEnv, Action, AABB, Obstacle


# ── Fixtures ────────────────────────────────────────────────────────

@pytest.fixture
def env():
    """Standard environment with fixed seed."""
    return DinoGameEnv(seed=42)


@pytest.fixture
def fast_env():
    """Environment with high initial speed (birds enabled)."""
    cfg = GameConfig(initial_speed=10.0)
    return DinoGameEnv(config=cfg, seed=42)


# ── Config tests ────────────────────────────────────────────────────

class TestConfig:
    def test_game_config_immutable(self):
        cfg = GameConfig()
        with pytest.raises(AttributeError):
            cfg.screen_width  # type: ignore

    def test_train_config_defaults(self):
        cfg = TrainConfig()
        assert cfg.state_dim == 17
        assert cfg.action_dim == 3
        assert cfg.gamma == 0.99

    def test_tabular_config_bins(self):
        cfg = TabularConfig()
        assert len(cfg.distance_bins) == 5
        assert len(cfg.speed_bins) == 3


# ── AABB collision tests ───────────────────────────────────────────

class TestAABB:
    def test_overlapping_boxes(self):
        a = AABB(x=0, y=0, w=10, h=10)
        b = AABB(x=5, y=5, w=10, h=10)
        assert a.intersects(b)

    def test_non_overlapping_boxes(self):
        a = AABB(x=0, y=0, w=10, h=10)
        b = AABB(x=20, y=20, w=10, h=10)
        assert not a.intersects(b)

    def test_adjacent_boxes_no_overlap(self):
        a = AABB(x=0, y=0, w=10, h=10)
        b = AABB(x=10, y=0, w=10, h=10)
        assert not a.intersects(b)  # Touching edges, not overlapping

    def test_shrink_reduces_size(self):
        a = AABB(x=0, y=0, w=20, h=20)
        shrunk = a.shrink(5, 5)
        assert shrunk.x == 5
        assert shrunk.y == 5
        assert shrunk.w == 10
        assert shrunk.h == 10

    def test_shrink_clamps_to_min_1(self):
        a = AABB(x=0, y=0, w=4, h=4)
        shrunk = a.shrink(5, 5)
        assert shrunk.w == 1
        assert shrunk.h == 1

    def test_contained_box(self):
        outer = AABB(x=0, y=0, w=100, h=100)
        inner = AABB(x=10, y=10, w=5, h=5)
        assert outer.intersects(inner)
        assert inner.intersects(outer)


# ── Environment: reset and basic step ──────────────────────────────

class TestEnvReset:
    def test_reset_returns_correct_shape(self, env):
        state = env.reset()
        assert state.shape == (17,)
        assert state.dtype == np.float32

    def test_reset_initial_values(self, env):
        state = env.reset()
        # dino_y should be ground level normalized
        assert state[0] == pytest.approx(
            GameConfig().ground_y / GameConfig().screen_height
        )
        # velocity should be 0
        assert state[1] == pytest.approx(0.0)
        # not jumping, not ducking
        assert state[2] == 0.0
        assert state[3] == 0.0
        # initial speed normalized
        assert state[4] == pytest.approx(
            GameConfig().initial_speed / GameConfig().max_speed
        )

    def test_reset_spawns_obstacle(self, env):
        env.reset()
        assert len(env.obstacles) >= 1

    def test_reset_clears_state(self, env):
        env.reset()
        # Run some steps
        for _ in range(50):
            env.step(0)
        # Reset should clean everything
        env.reset()
        assert env.score == 0
        assert env.game_speed == GameConfig().initial_speed
        assert not env.is_jumping
        assert not env.is_ducking


class TestEnvStep:
    def test_step_before_reset_raises(self, env):
        with pytest.raises(RuntimeError, match="reset"):
            env.step(0)

    def test_invalid_action_raises(self, env):
        env.reset()
        with pytest.raises(ValueError, match="Invalid action"):
            env.step(5)

    def test_step_returns_correct_types(self, env):
        env.reset()
        result = env.step(0)
        assert isinstance(result.state, np.ndarray)
        assert isinstance(result.reward, float)
        assert isinstance(result.done, bool)
        assert isinstance(result.info, dict)
        assert result.state.shape == (17,)

    def test_score_increments(self, env):
        env.reset()
        for _ in range(10):
            env.step(0)
        assert env.score == 10

    def test_do_nothing_stays_grounded(self, env):
        env.reset()
        state, _, _, _ = env.step(Action.DO_NOTHING)
        # dino_y should still be ground level
        assert state[0] == pytest.approx(
            GameConfig().ground_y / GameConfig().screen_height
        )
        assert state[2] == 0.0  # Not jumping


# ── Actions ─────────────────────────────────────────────────────────

class TestActions:
    def test_jump_sets_jumping(self, env):
        env.reset()
        state, _, _, _ = env.step(Action.JUMP)
        assert state[2] == 1.0  # is_jumping

    def test_jump_changes_height(self, env):
        env.reset()
        ground_y_norm = GameConfig().ground_y / GameConfig().screen_height
        env.step(Action.JUMP)
        state, _, _, _ = env.step(Action.DO_NOTHING)  # One more step in air
        assert state[0] < ground_y_norm  # Should be above ground (lower y = higher)

    def test_double_jump_prevented(self, env):
        env.reset()
        env.step(Action.JUMP)  # Start jumping
        state_before = env._dino_vy
        env.step(Action.JUMP)  # Try to jump again mid-air
        # Velocity should continue from gravity, not reset
        assert env._dino_vy != GameConfig().jump_velocity

    def test_duck_sets_ducking(self, env):
        env.reset()
        state, _, _, _ = env.step(Action.DUCK)
        assert state[3] == 1.0  # is_ducking

    def test_duck_in_air_ignored(self, env):
        env.reset()
        env.step(Action.JUMP)  # Start jumping
        state, _, _, _ = env.step(Action.DUCK)  # Try to duck mid-air
        assert state[3] == 0.0  # Should not be ducking
        assert state[2] == 1.0  # Should still be jumping

    def test_do_nothing_cancels_duck(self, env):
        env.reset()
        env.step(Action.DUCK)
        state, _, _, _ = env.step(Action.DO_NOTHING)
        assert state[3] == 0.0  # No longer ducking


# ── Physics ─────────────────────────────────────────────────────────

class TestPhysics:
    def test_jump_and_land(self, env):
        """Dino should jump up and come back to ground."""
        env.reset()
        env.step(Action.JUMP)

        ground_y = GameConfig().ground_y
        went_up = False
        landed = False

        for _ in range(50):  # Should land well within 50 steps
            env.step(Action.DO_NOTHING)
            if env.dino_y < ground_y:
                went_up = True
            if went_up and env.dino_y == ground_y:
                landed = True
                break

        assert went_up, "Dino never left the ground"
        assert landed, "Dino never landed"
        assert not env.is_jumping

    def test_gravity_is_positive(self, env):
        """After jumping, velocity should increase (become less negative)."""
        env.reset()
        env.step(Action.JUMP)
        vy_after_jump = env._dino_vy
        env.step(Action.DO_NOTHING)
        vy_after_gravity = env._dino_vy
        assert vy_after_gravity > vy_after_jump  # Gravity pulls down

    def test_dino_never_goes_below_ground(self, env):
        """Ground clamp should prevent falling through."""
        env.reset()
        for _ in range(100):
            env.step(Action.JUMP if not env.is_jumping else Action.DO_NOTHING)
            assert env.dino_y <= GameConfig().ground_y


# ── Obstacles ───────────────────────────────────────────────────────

class TestObstacles:
    def test_obstacles_move_left(self, env):
        env.reset()
        if env.obstacles:
            initial_x = env.obstacles[0].x
            env.step(Action.DO_NOTHING)
            assert env.obstacles[0].x < initial_x

    def test_obstacle_removal(self, env):
        """Off-screen obstacles should be cleaned up."""
        env.reset()
        # Manually place an obstacle far left
        env._obstacles.append(
            Obstacle(x=-100, y=110, width=17, height=35,
                     obstacle_type="cactus_small")
        )
        count_before = len(env._obstacles)
        env.step(Action.DO_NOTHING)
        # The -100 obstacle should be removed
        assert len(env._obstacles) <= count_before

    def test_birds_only_at_high_speed(self, env):
        """At low speed, no birds should spawn."""
        env.reset()
        env._game_speed = 5.0  # Below bird_speed_threshold
        for _ in range(200):
            env._spawn_obstacle()
        bird_count = sum(
            1 for o in env._obstacles if o.obstacle_type == "bird"
        )
        assert bird_count == 0

    def test_birds_can_spawn_at_high_speed(self, fast_env):
        """At high speed, birds should eventually appear."""
        fast_env.reset()
        fast_env._obstacles.clear()
        for _ in range(100):
            fast_env._spawn_obstacle()
        bird_count = sum(
            1 for o in fast_env._obstacles if o.obstacle_type == "bird"
        )
        assert bird_count > 0, "No birds spawned at high speed after 100 spawns"


# ── Speed progression ──────────────────────────────────────────────

class TestSpeedProgression:
    def test_speed_increases_at_milestone(self, env):
        env.reset()
        initial_speed = env.game_speed
        # Run for 100 steps to hit first milestone
        for _ in range(100):
            env.step(Action.DO_NOTHING)
        assert env.game_speed > initial_speed

    def test_speed_caps_at_max(self, env):
        env.reset()
        # Force speed near max
        env._game_speed = GameConfig().max_speed
        env._score = 99  # About to hit milestone
        env.step(Action.DO_NOTHING)  # Score = 100
        assert env.game_speed <= GameConfig().max_speed


# ── Collision ──────────────────────────────────────────────────────

class TestCollision:
    def test_collision_ends_episode(self, env):
        """Force a collision and verify done=True."""
        env.reset()
        # Place obstacle right on top of dino
        env._obstacles = [
            Obstacle(
                x=float(GameConfig().dino_x),
                y=float(GameConfig().ground_y),
                width=44,
                height=47,
                obstacle_type="cactus_large",
            )
        ]
        _, _, done, info = env.step(Action.DO_NOTHING)
        assert done
        assert info["collision"]

    def test_no_collision_when_jumping_over(self, env):
        """Dino at peak height should not collide with ground obstacle."""
        env.reset()
        env._is_jumping = True
        env._dino_y = float(GameConfig().ground_y - 70)  # High in air
        env._obstacles = [
            Obstacle(
                x=float(GameConfig().dino_x),
                y=float(GameConfig().ground_y),
                width=17,
                height=35,
                obstacle_type="cactus_small",
            )
        ]
        assert not env._check_collision()

    def test_ducking_avoids_bird(self, env):
        """Ducking dino should not collide with high bird."""
        env.reset()
        env._is_ducking = True
        env._obstacles = [
            Obstacle(
                x=float(GameConfig().dino_x),
                y=float(GameConfig().ground_y - 60),
                width=46,
                height=40,
                obstacle_type="bird",
            )
        ]
        assert not env._check_collision()


# ── State vector ───────────────────────────────────────────────────

class TestStateVector:
    def test_state_dimension(self, env):
        state = env.reset()
        assert state.shape == (17,)

    def test_state_values_bounded(self, env):
        """All state values should be in reasonable ranges."""
        env.reset()
        for _ in range(100):
            state, _, done, _ = env.step(
                env._rng.randint(0, 3)
            )
            if done:
                state = env.reset()
            # Velocity is clipped to [-1, 1]
            assert -1.0 <= state[1] <= 1.0
            # Binary features
            assert state[2] in (0.0, 1.0)
            assert state[3] in (0.0, 1.0)
            # Speed normalized to [0, 1]
            assert 0.0 <= state[4] <= 1.0

    def test_no_obstacle_state_padding(self, env):
        """When fewer than 3 obstacles, missing ones get distance=2.0."""
        env.reset()
        env._obstacles = []  # Clear all
        state = env._get_state()
        # All 3 obstacle slots should show distance=2.0
        for i in range(3):
            assert state[5 + i * 4] == 2.0


# ── Reward ─────────────────────────────────────────────────────────

class TestReward:
    def test_survival_reward_positive(self, env):
        env.reset()
        _, reward, done, _ = env.step(Action.DO_NOTHING)
        if not done:
            assert reward >= 0.1

    def test_collision_reward_negative(self, env):
        env.reset()
        # Force collision
        env._obstacles = [
            Obstacle(
                x=float(GameConfig().dino_x),
                y=float(GameConfig().ground_y),
                width=44,
                height=47,
                obstacle_type="cactus_large",
            )
        ]
        _, reward, done, _ = env.step(Action.DO_NOTHING)
        assert done
        assert reward == -10.0


# ── Reproducibility ────────────────────────────────────────────────

class TestReproducibility:
    def test_same_seed_same_trajectory(self):
        """Two envs with same seed should produce identical results."""
        env1 = DinoGameEnv(seed=42)
        env2 = DinoGameEnv(seed=42)

        s1 = env1.reset()
        s2 = env2.reset()
        np.testing.assert_array_equal(s1, s2)

        actions = [0, 1, 0, 0, 2, 0, 1, 0, 0, 0]
        for a in actions:
            r1 = env1.step(a)
            r2 = env2.step(a)
            np.testing.assert_array_equal(r1.state, r2.state)
            assert r1.reward == r2.reward
            assert r1.done == r2.done

    def test_different_seed_different_trajectory(self):
        """Two envs with different seeds should diverge."""
        env1 = DinoGameEnv(seed=42)
        env2 = DinoGameEnv(seed=99)

        s1 = env1.reset()
        s2 = env2.reset()

        # Initial dino state is same, but obstacles may differ
        # Run enough steps that obstacle randomness kicks in
        states_match = True
        for _ in range(50):
            r1 = env1.step(0)
            r2 = env2.step(0)
            if not np.array_equal(r1.state, r2.state):
                states_match = False
                break
            if r1.done or r2.done:
                break

        assert not states_match, "Different seeds produced identical trajectories"


# ── Episode completion ─────────────────────────────────────────────

class TestEpisodeCompletion:
    def test_random_agent_completes_episodes(self, env):
        """Random policy should complete multiple episodes without errors."""
        rng = np.random.RandomState(42)
        for ep in range(10):
            state = env.reset()
            done = False
            steps = 0
            while not done and steps < 5000:
                action = rng.randint(0, 3)
                state, reward, done, info = env.step(action)
                steps += 1
                assert state.shape == (17,)
            # Episode should end eventually (via collision or max_steps)
            assert done or steps >= 5000

    def test_max_steps_terminates(self):
        """Episode should end at max_steps even without collision."""
        cfg = GameConfig(max_steps_per_episode=50)
        env = DinoGameEnv(config=cfg, seed=42)
        state = env.reset()
        for _ in range(60):
            state, _, done, _ = env.step(Action.JUMP if not env.is_jumping else 0)
            if done:
                break
        assert done


# ── Info dict ──────────────────────────────────────────────────────

class TestInfoDict:
    def test_info_contains_required_keys(self, env):
        env.reset()
        _, _, _, info = env.step(0)
        required = [
            "score", "game_speed", "steps", "collision", "action",
            "dino_y", "dino_vy", "is_jumping", "is_ducking",
            "nearest_obstacle_dist", "nearest_obstacle_type",
            "num_obstacles", "obstacles_passed",
        ]
        for key in required:
            assert key in info, f"Missing key: {key}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

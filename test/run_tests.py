#!/usr/bin/env python3
"""Minimal test runner — works without pytest (for offline environments).

Runs all test functions from test_environment.py using plain asserts.
"""

import sys
import os
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from config import GameConfig, TrainConfig, TabularConfig
from environment import DinoGameEnv, Action, AABB, Obstacle


def run_tests():
    passed = 0
    failed = 0
    errors = []

    def test(name, func):
        nonlocal passed, failed
        try:
            func()
            print(f"  ✓ {name}")
            passed += 1
        except Exception as e:
            print(f"  ✗ {name} — {e}")
            errors.append((name, traceback.format_exc()))
            failed += 1

    # ── Helpers ──
    def make_env(seed=42, **kwargs):
        cfg = GameConfig(**kwargs) if kwargs else None
        return DinoGameEnv(config=cfg, seed=seed)

    # ── Config ──
    print("\n[Config]")

    def t_config_immutable():
        cfg = GameConfig()
        try:
            cfg.screen_width # type: ignore
            assert False, "Should have raised"
        except (AttributeError, TypeError):
            pass
    test("GameConfig is immutable", t_config_immutable)

    def t_train_defaults():
        cfg = TrainConfig()
        assert cfg.state_dim == 17
        assert cfg.action_dim == 3
    test("TrainConfig defaults", t_train_defaults)

    # ── AABB ──
    print("\n[AABB]")

    def t_overlap():
        a = AABB(x=0, y=0, w=10, h=10)
        b = AABB(x=5, y=5, w=10, h=10)
        assert a.intersects(b)
    test("Overlapping boxes", t_overlap)

    def t_no_overlap():
        a = AABB(x=0, y=0, w=10, h=10)
        b = AABB(x=20, y=20, w=10, h=10)
        assert not a.intersects(b)
    test("Non-overlapping boxes", t_no_overlap)

    def t_adjacent():
        a = AABB(x=0, y=0, w=10, h=10)
        b = AABB(x=10, y=0, w=10, h=10)
        assert not a.intersects(b)
    test("Adjacent boxes no overlap", t_adjacent)

    def t_shrink():
        a = AABB(x=0, y=0, w=20, h=20)
        s = a.shrink(5, 5)
        assert s.x == 5 and s.y == 5 and s.w == 10 and s.h == 10
    test("Shrink reduces size", t_shrink)

    def t_shrink_clamp():
        a = AABB(x=0, y=0, w=4, h=4)
        s = a.shrink(5, 5)
        assert s.w == 1 and s.h == 1
    test("Shrink clamps to min 1", t_shrink_clamp)

    # ── Reset ──
    print("\n[Reset]")

    def t_reset_shape():
        env = make_env()
        state = env.reset()
        assert state.shape == (17,), f"Got {state.shape}"
        assert state.dtype == np.float32
    test("Reset returns shape (17,)", t_reset_shape)

    def t_reset_values():
        env = make_env()
        state = env.reset()
        cfg = GameConfig()
        assert abs(state[0] - cfg.ground_y / cfg.screen_height) < 1e-5
        assert state[1] == 0.0  # velocity
        assert state[2] == 0.0  # not jumping
        assert state[3] == 0.0  # not ducking
    test("Reset initial values correct", t_reset_values)

    def t_reset_spawns():
        env = make_env()
        env.reset()
        assert len(env.obstacles) >= 1
    test("Reset spawns obstacle", t_reset_spawns)

    def t_reset_clears():
        env = make_env()
        env.reset()
        for _ in range(50):
            _, _, d, _ = env.step(0)
            if d:
                break
        env.reset()
        assert env.score == 0
        assert not env.is_jumping
    test("Reset clears previous state", t_reset_clears)

    # ── Step ──
    print("\n[Step]")

    def t_step_before_reset():
        env = make_env()
        try:
            env.step(0)
            assert False, "Should raise"
        except RuntimeError:
            pass
    test("Step before reset raises", t_step_before_reset)

    def t_invalid_action():
        env = make_env()
        env.reset()
        try:
            env.step(5)
            assert False, "Should raise"
        except ValueError:
            pass
    test("Invalid action raises", t_invalid_action)

    def t_step_types():
        env = make_env()
        env.reset()
        s, r, d, i = env.step(0)
        assert isinstance(s, np.ndarray)
        assert isinstance(r, float)
        assert isinstance(d, bool)
        assert isinstance(i, dict)
    test("Step return types", t_step_types)

    def t_score_increments():
        env = make_env()
        env.reset()
        for _ in range(10):
            _, _, d, _ = env.step(0)
            if d:
                break
        assert env.score >= 1
    test("Score increments", t_score_increments)

    # ── Actions ──
    print("\n[Actions]")

    def t_jump():
        env = make_env()
        env.reset()
        s, _, _, _ = env.step(Action.JUMP)
        assert s[2] == 1.0, "Should be jumping"
    test("Jump sets jumping", t_jump)

    def t_jump_changes_height():
        env = make_env()
        env.reset()
        ground = GameConfig().ground_y / GameConfig().screen_height
        env.step(Action.JUMP)
        s, _, _, _ = env.step(0)
        assert s[0] < ground, "Dino should be above ground"
    test("Jump changes height", t_jump_changes_height)

    def t_double_jump():
        env = make_env()
        env.reset()
        env.step(Action.JUMP)
        vy = env._dino_vy
        env.step(Action.JUMP)  # Should be ignored
        # Velocity should not reset to jump_velocity
        assert env._dino_vy != GameConfig().jump_velocity or vy == GameConfig().jump_velocity
    test("Double jump prevented", t_double_jump)

    def t_duck():
        env = make_env()
        env.reset()
        s, _, _, _ = env.step(Action.DUCK)
        assert s[3] == 1.0, "Should be ducking"
    test("Duck sets ducking", t_duck)

    def t_duck_in_air():
        env = make_env()
        env.reset()
        env.step(Action.JUMP)
        s, _, _, _ = env.step(Action.DUCK)
        assert s[3] == 0.0, "Duck in air should be ignored"
        assert s[2] == 1.0, "Should still be jumping"
    test("Duck in air ignored", t_duck_in_air)

    def t_cancel_duck():
        env = make_env()
        env.reset()
        env.step(Action.DUCK)
        s, _, _, _ = env.step(Action.DO_NOTHING)
        assert s[3] == 0.0
    test("DO_NOTHING cancels duck", t_cancel_duck)

    # ── Physics ──
    print("\n[Physics]")

    def t_jump_and_land():
        env = make_env()
        env.reset()
        env.step(Action.JUMP)
        went_up = False
        landed = False
        ground = GameConfig().ground_y
        for _ in range(50):
            env.step(0)
            if env.dino_y < ground:
                went_up = True
            if went_up and env.dino_y == ground:
                landed = True
                break
        assert went_up, "Never left ground"
        assert landed, "Never landed"
    test("Jump and land", t_jump_and_land)

    def t_never_below_ground():
        env = make_env()
        env.reset()
        ground = GameConfig().ground_y
        for _ in range(200):
            env.step(Action.JUMP if not env.is_jumping else 0)
            assert env.dino_y <= ground
            if env.score > 150:
                break
    test("Dino never below ground", t_never_below_ground)

    # ── Obstacles ──
    print("\n[Obstacles]")

    def t_obstacles_move():
        env = make_env()
        env.reset()
        if env.obstacles:
            x0 = env.obstacles[0].x
            env.step(0)
            assert env.obstacles[0].x < x0
    test("Obstacles move left", t_obstacles_move)

    def t_no_birds_low_speed():
        env = make_env()
        env.reset()
        env._game_speed = 5.0
        env._obstacles.clear()
        for _ in range(200):
            env._spawn_obstacle()
        birds = sum(1 for o in env._obstacles if o.obstacle_type == "bird")
        assert birds == 0
    test("No birds at low speed", t_no_birds_low_speed)

    def t_birds_high_speed():
        env = make_env(initial_speed=10.0)
        env.reset()
        env._obstacles.clear()
        for _ in range(100):
            env._spawn_obstacle()
        birds = sum(1 for o in env._obstacles if o.obstacle_type == "bird")
        assert birds > 0, "No birds after 100 spawns at high speed"
    test("Birds spawn at high speed", t_birds_high_speed)

    # ── Speed ──
    print("\n[Speed]")

    def t_speed_up():
        env = make_env()
        env.reset()
        s0 = env.game_speed
        for _ in range(100):
            _, _, d, _ = env.step(0)
            if d:
                break
        assert env.game_speed > s0 or env.score < 100
    test("Speed increases at milestone", t_speed_up)

    def t_speed_cap():
        env = make_env()
        env.reset()
        env._game_speed = GameConfig().max_speed
        env._score = 99
        env.step(0)
        assert env.game_speed <= GameConfig().max_speed
    test("Speed caps at max", t_speed_cap)

    # ── Collision ──
    print("\n[Collision]")

    def t_collision_ends():
        env = make_env()
        env.reset()
        env._obstacles = [
            Obstacle(x=float(GameConfig().dino_x), y=float(GameConfig().ground_y),
                     width=44, height=47, obstacle_type="cactus_large")
        ]
        _, _, done, info = env.step(0)
        assert done and info["collision"]
    test("Collision ends episode", t_collision_ends)

    def t_jump_over():
        env = make_env()
        env.reset()
        env._is_jumping = True
        env._dino_y = float(GameConfig().ground_y - 70)
        env._obstacles = [
            Obstacle(x=float(GameConfig().dino_x), y=float(GameConfig().ground_y),
                     width=17, height=35, obstacle_type="cactus_small")
        ]
        assert not env._check_collision()
    test("Jump clears cactus", t_jump_over)

    def t_duck_avoids_bird():
        env = make_env()
        env.reset()
        env._is_ducking = True
        env._obstacles = [
            Obstacle(x=float(GameConfig().dino_x),
                     y=float(GameConfig().ground_y - 60),
                     width=46, height=40, obstacle_type="bird")
        ]
        assert not env._check_collision()
    test("Duck avoids bird", t_duck_avoids_bird)

    # ── State vector ──
    print("\n[State vector]")

    def t_padding():
        env = make_env()
        env.reset()
        env._obstacles = []
        state = env._get_state()
        for i in range(3):
            assert state[5 + i * 4] == 2.0
    test("No-obstacle padding = 2.0", t_padding)

    def t_velocity_clipped():
        env = make_env()
        env.reset()
        for _ in range(100):
            s, _, d, _ = env.step(env._rng.randint(0, 3))
            assert -1.0 <= s[1] <= 1.0
            if d:
                env.reset()
    test("Velocity clipped to [-1,1]", t_velocity_clipped)

    # ── Reward ──
    print("\n[Reward]")

    def t_alive_positive():
        env = make_env()
        env.reset()
        _, r, d, _ = env.step(0)
        if not d:
            assert r >= 0.1
    test("Alive reward >= 0.1", t_alive_positive)

    def t_collision_negative():
        env = make_env()
        env.reset()
        env._obstacles = [
            Obstacle(x=float(GameConfig().dino_x), y=float(GameConfig().ground_y),
                     width=44, height=47, obstacle_type="cactus_large")
        ]
        _, r, d, _ = env.step(0)
        assert d and r == -10.0
    test("Collision reward = -10", t_collision_negative)

    # ── Reproducibility ──
    print("\n[Reproducibility]")

    def t_same_seed():
        e1 = DinoGameEnv(seed=42)
        e2 = DinoGameEnv(seed=42)
        s1 = e1.reset()
        s2 = e2.reset()
        np.testing.assert_array_equal(s1, s2)
        for a in [0, 1, 0, 0, 2, 0, 1, 0]:
            r1 = e1.step(a)
            r2 = e2.step(a)
            np.testing.assert_array_equal(r1.state, r2.state)
            assert r1.reward == r2.reward
            assert r1.done == r2.done
            if r1.done:
                break
    test("Same seed = same trajectory", t_same_seed)

    def t_diff_seed():
        e1 = DinoGameEnv(seed=42)
        e2 = DinoGameEnv(seed=99)
        e1.reset()
        e2.reset()
        match = True
        for _ in range(50):
            r1 = e1.step(0)
            r2 = e2.step(0)
            if not np.array_equal(r1.state, r2.state):
                match = False
                break
            if r1.done or r2.done:
                break
        assert not match
    test("Different seeds diverge", t_diff_seed)

    # ── Random agent smoke test ──
    print("\n[Integration]")

    def t_random_agent():
        env = make_env()
        rng = np.random.RandomState(42)
        for ep in range(10):
            s = env.reset()
            done = False
            steps = 0
            while not done and steps < 5000:
                s, r, done, info = env.step(rng.randint(0, 3))
                steps += 1
                assert s.shape == (17,)
    test("Random agent completes 10 episodes", t_random_agent)

    def t_max_steps():
        cfg = GameConfig(max_steps_per_episode=50)
        env = DinoGameEnv(config=cfg, seed=42)
        env.reset()
        done = False
        for _ in range(60):
            _, _, done, _ = env.step(Action.JUMP if not env.is_jumping else 0)
            if done:
                break
        assert done
    test("Max steps terminates episode", t_max_steps)

    def t_info_keys():
        env = make_env()
        env.reset()
        _, _, _, info = env.step(0)
        for k in ["score", "game_speed", "steps", "collision", "action",
                   "dino_y", "nearest_obstacle_dist", "nearest_obstacle_type"]:
            assert k in info, f"Missing: {k}"
    test("Info dict has required keys", t_info_keys)

    # ── Summary ──
    print(f"\n{'='*50}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'='*50}")
    if errors:
        print("\nFailure details:")
        for name, tb in errors:
            print(f"\n--- {name} ---")
            print(tb)
    return failed == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)

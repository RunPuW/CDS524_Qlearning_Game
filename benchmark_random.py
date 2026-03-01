#!/usr/bin/env python3
"""Quick random-agent benchmark — validates the environment produces
sensible score distributions before any RL training.

Usage: python3 benchmark_random.py
"""

import numpy as np
import time
from environment import DinoGameEnv

NUM_EPISODES = 500
SEED = 42


def main():
    env = DinoGameEnv(seed=SEED)
    rng = np.random.RandomState(SEED)

    scores = []
    steps_list = []
    start = time.time()

    for ep in range(NUM_EPISODES):
        state = env.reset()
        done = False
        ep_steps = 0

        while not done:
            action = rng.randint(0, 3)
            state, reward, done, info = env.step(action)
            ep_steps += 1

        scores.append(info["score"])
        steps_list.append(ep_steps)

    elapsed = time.time() - start
    scores = np.array(scores)
    steps_arr = np.array(steps_list)

    print(f"Random Agent Benchmark ({NUM_EPISODES} episodes)")
    print(f"{'=' * 45}")
    print(f"  Wall time:  {elapsed:.2f}s ({NUM_EPISODES / elapsed:.0f} eps/sec)")
    print(f"  Score  — mean: {scores.mean():.1f}  std: {scores.std():.1f}  "
          f"median: {np.median(scores):.0f}  max: {scores.max()}")
    print(f"  Steps  — mean: {steps_arr.mean():.1f}  std: {steps_arr.std():.1f}  "
          f"max: {steps_arr.max()}")
    print(f"  Score > 100: {(scores > 100).sum()} / {NUM_EPISODES} "
          f"({(scores > 100).mean() * 100:.1f}%)")
    print(f"  Score > 200: {(scores > 200).sum()} / {NUM_EPISODES} "
          f"({(scores > 200).mean() * 100:.1f}%)")


if __name__ == "__main__":
    main()
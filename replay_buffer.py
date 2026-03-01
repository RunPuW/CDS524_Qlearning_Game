"""Experience replay buffers for DQN training.

Provides:
    - UniformReplayBuffer: Standard random sampling (Mnih et al., 2013).
    - PrioritizedReplayBuffer: Proportional prioritization with SumTree
      (Schaul et al., 2016).

The two buffers share a common interface so the agent can swap them via config.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from sum_tree import SumTree


class Transition(NamedTuple):
    """A single experience tuple."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class SampleBatch(NamedTuple):
    """Batched result from buffer.sample().

    For uniform replay, weights are all 1.0 and indices are None.
    For PER, weights are importance-sampling corrections and
    indices are used to update priorities after training.
    """

    states: np.ndarray       # (batch, state_dim)
    actions: np.ndarray      # (batch,) int64
    rewards: np.ndarray      # (batch,)
    next_states: np.ndarray  # (batch, state_dim)
    dones: np.ndarray        # (batch,) float32 (0 or 1)
    weights: np.ndarray      # (batch,) importance sampling weights
    indices: np.ndarray | None  # tree indices for PER priority update


class UniformReplayBuffer:
    """Standard experience replay with uniform random sampling.

    Uses a circular numpy array for memory-efficient storage.

    Args:
        capacity: Maximum number of transitions to store.
        seed: Random seed for reproducible sampling.
    """

    def __init__(self, capacity: int = 50000, seed: int = 42) -> None:
        if capacity <= 0:
            raise ValueError(f"Capacity must be positive, got {capacity}")

        self._capacity = capacity
        self._rng = np.random.RandomState(seed)

        self._states: list[np.ndarray] = []
        self._actions: list[int] = []
        self._rewards: list[float] = []
        self._next_states: list[np.ndarray] = []
        self._dones: list[bool] = []
        self._pos = 0
        self._full = False

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return self._capacity if self._full else self._pos

    def push(self, transition: Transition) -> None:
        """Store a transition, overwriting oldest if at capacity."""
        if self._full:
            self._states[self._pos] = transition.state
            self._actions[self._pos] = transition.action
            self._rewards[self._pos] = transition.reward
            self._next_states[self._pos] = transition.next_state
            self._dones[self._pos] = transition.done
        else:
            self._states.append(transition.state)
            self._actions.append(transition.action)
            self._rewards.append(transition.reward)
            self._next_states.append(transition.next_state)
            self._dones.append(transition.done)

        self._pos += 1
        if self._pos >= self._capacity:
            self._pos = 0
            self._full = True

    def sample(self, batch_size: int) -> SampleBatch:
        """Sample a random batch of transitions."""
        size = len(self)
        if size < batch_size:
            raise ValueError(
                f"Not enough samples ({size}) for batch_size={batch_size}"
            )

        idxs = self._rng.choice(size, size=batch_size, replace=False)

        return SampleBatch(
            states=np.array([self._states[i] for i in idxs], dtype=np.float32),
            actions=np.array([self._actions[i] for i in idxs], dtype=np.int64),
            rewards=np.array([self._rewards[i] for i in idxs], dtype=np.float32),
            next_states=np.array(
                [self._next_states[i] for i in idxs], dtype=np.float32
            ),
            dones=np.array(
                [float(self._dones[i]) for i in idxs], dtype=np.float32
            ),
            weights=np.ones(batch_size, dtype=np.float32),
            indices=None,
        )

    def can_sample(self, batch_size: int) -> bool:
        return len(self) >= batch_size


class PrioritizedReplayBuffer:
    """Proportional Prioritized Experience Replay using SumTree.

    Sampling probability:
        P(i) = p_i / sum_j p_j

    Priority from TD error:
        p_i = (|td_error_i| + epsilon) ** alpha

    Importance-sampling weight:
        w_i = (N * P(i)) ** (-beta)
        normalized by max weight in the sampled range.
    """

    def __init__(
        self,
        capacity: int = 50000,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
        epsilon: float = 1e-5,
        seed: int = 42,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"Capacity must be positive, got {capacity}")
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if beta < 0:
            raise ValueError(f"beta must be >= 0, got {beta}")
        if beta_increment < 0:
            raise ValueError(
                f"beta_increment must be >= 0, got {beta_increment}"
            )
        if epsilon <= 0:
            raise ValueError(f"epsilon must be > 0, got {epsilon}")

        self._capacity = capacity
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.beta_increment = float(beta_increment)
        self.epsilon = float(epsilon)
        self._rng = np.random.RandomState(seed)

        self._tree = SumTree(capacity=capacity)
        self._max_priority = 1.0

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return self._tree.size

    def can_sample(self, batch_size: int) -> bool:
        return len(self) >= batch_size

    def push(self, transition: Transition) -> None:
        """Insert new transition with current max priority.

        This ensures newly seen samples are likely to be replayed at least once.
        """
        priority = max(self._max_priority, self.epsilon)
        self._tree.add(priority=priority, data=transition)

    def sample(self, batch_size: int) -> SampleBatch:
        """Sample a batch using proportional prioritization + IS weights."""
        size = len(self)
        if size < batch_size:
            raise ValueError(
                f"Not enough samples ({size}) for batch_size={batch_size}"
            )

        total_priority = self._tree.total
        if total_priority <= 0:
            raise ValueError("SumTree total priority must be positive for sampling")

        # Anneal beta toward 1.0 over time
        self.beta = min(1.0, self.beta + self.beta_increment)

        segment = total_priority / batch_size
        samples: list[Transition] = []
        priorities = np.empty(batch_size, dtype=np.float64)
        indices = np.empty(batch_size, dtype=np.int64)

        # Small floor for numerical safety
        min_prob = max(self._tree.min_priority / total_priority, 1e-12)
        max_weight = (size * min_prob) ** (-self.beta)

        for i in range(batch_size):
            start = segment * i
            end = segment * (i + 1)
            value = self._rng.uniform(start, end)

            idx, priority, data = self._tree.get(value)
            if data is None:
                raise RuntimeError("Sampled empty transition from SumTree")

            samples.append(data)
            priorities[i] = priority
            indices[i] = idx

        probs = np.maximum(priorities / total_priority, 1e-12)
        weights = (size * probs) ** (-self.beta)
        weights = (weights / max_weight).astype(np.float32)

        return SampleBatch(
            states=np.array([t.state for t in samples], dtype=np.float32),
            actions=np.array([t.action for t in samples], dtype=np.int64),
            rewards=np.array([t.reward for t in samples], dtype=np.float32),
            next_states=np.array([t.next_state for t in samples], dtype=np.float32),
            dones=np.array([float(t.done) for t in samples], dtype=np.float32),
            weights=weights,
            indices=indices,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """Update priorities after a training step."""
        if len(indices) != len(td_errors):
            raise ValueError("indices and td_errors must have the same length")

        for idx, td_error in zip(indices, td_errors):
            priority = (abs(float(td_error)) + self.epsilon) ** self.alpha
            self._tree.update(int(idx), priority)

            if priority > self._max_priority:
                self._max_priority = priority
from __future__ import annotations

import numpy as np


class SumTree:
    """Non-recursive SumTree for O(log n) priority-based sampling.

    Args:
        capacity: Maximum number of leaf nodes (transitions).

    Example:
        >>> tree = SumTree(capacity=1000)
        >>> tree.add(priority=1.5, data=transition)
        >>> idx, priority, data = tree.get(value=0.7)
        >>> tree.update(idx, new_priority=2.0)
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = [None] * capacity
        self._write_pos = 0
        self._size = 0

    @property
    def total(self) -> float:
        """Total sum of all priorities (root node value)."""
        return float(self.tree[0])

    @property
    def size(self) -> int:
        """Number of stored transitions."""
        return self._size

    @property
    def max_priority(self) -> float:
        """Maximum priority among leaf nodes."""
        if self._size == 0:
            return 1.0
        leaves = self.tree[self.capacity - 1: self.capacity - 1 + self._size]
        return float(np.max(leaves))

    @property
    def min_priority(self) -> float:
        """Minimum non-zero priority among leaf nodes."""
        if self._size == 0:
            return 1.0
        leaves = self.tree[self.capacity - 1: self.capacity - 1 + self._size]
        nonzero = leaves[leaves > 0]
        if len(nonzero) == 0:
            return 1.0
        return float(np.min(nonzero))

    def add(self, priority: float, data: object) -> None:
        """Add a new transition with given priority.

        Overwrites oldest entry when buffer is full (circular).

        Args:
            priority: Priority value (must be > 0).
            data: Transition data to store.
        """
        tree_idx = self._write_pos + self.capacity - 1
        self.data[self._write_pos] = data
        self.update(tree_idx, priority)

        self._write_pos = (self._write_pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def update(self, tree_idx: int, priority: float) -> None:
        """Update priority at a specific tree index.

        Propagates the change up to the root (non-recursive).

        Args:
            tree_idx: Index in the tree array (leaf index).
            priority: New priority value.
        """
        delta = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority

        # Propagate up to root
        while tree_idx > 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += delta

    def get(self, value: float) -> tuple[int, float, object]:
        """Retrieve transition corresponding to a priority value.

        Traverses from root to leaf (non-recursive, O(log n)).

        Args:
            value: Random value in [0, total_priority).

        Returns:
            Tuple of (tree_index, priority, data).
        """
        idx = 0  # Start at root

        while True:
            left = 2 * idx + 1
            right = left + 1

            # Reached a leaf
            if left >= len(self.tree):
                break

            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right

        data_idx = idx - (self.capacity - 1)
        return idx, self.tree[idx], self.data[data_idx]

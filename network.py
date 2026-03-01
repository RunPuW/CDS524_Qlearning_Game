"""Neural network architectures for DQN variants.

Provides two architectures:
    - SimpleDQN: Standard MLP for vanilla/double DQN.
    - DuelingDQN: Separate value and advantage streams (Wang et al., 2016).

Design choices:
    - LayerNorm instead of BatchNorm (works at any batch size, no train/eval mode issues).
    - No Dropout (generally harmful in RL due to non-stationary targets).
    - Xavier initialization for stable early training.
    - Compact architecture (~50k params) — sufficient for 17-dim input.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SimpleDQN(nn.Module):
    """Standard MLP Q-network.

    Architecture: input → 128 → LayerNorm → ReLU → 128 → LayerNorm → ReLU → action_dim

    Args:
        state_dim: Dimension of state vector (default 17).
        action_dim: Number of discrete actions (default 3).
        hidden_dim: Width of hidden layers (default 128).
    """

    def __init__(
        self, state_dim: int = 17, action_dim: int = 3, hidden_dim: int = 128
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: State tensor of shape (batch, state_dim).

        Returns:
            Q-values of shape (batch, action_dim).
        """
        return self.net(x)


class DuelingDQN(nn.Module):
    """Dueling DQN architecture (Wang et al., 2016).

    Separates Q(s,a) into V(s) + A(s,a) - mean(A).
    This helps the network learn which states are valuable
    regardless of action choice — especially useful in states
    where the action doesn't matter much (e.g., obstacle is far away).

    Args:
        state_dim: Dimension of state vector (default 17).
        action_dim: Number of discrete actions (default 3).
        hidden_dim: Width of shared feature layers (default 128).
    """

    def __init__(
        self, state_dim: int = 17, action_dim: int = 3, hidden_dim: int = 128
    ) -> None:
        super().__init__()

        # Shared feature extractor
        self.features = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Value stream: V(s) — scalar
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        # Advantage stream: A(s, a) — one per action
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with dueling aggregation.

        Q(s,a) = V(s) + (A(s,a) - mean_a(A(s,a')))

        Args:
            x: State tensor of shape (batch, state_dim).

        Returns:
            Q-values of shape (batch, action_dim).
        """
        features = self.features(x)
        value = self.value_stream(features)  # (batch, 1)
        advantage = self.advantage_stream(features)  # (batch, action_dim)
        # Subtract mean advantage for identifiability
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values


def build_network(
    state_dim: int = 17,
    action_dim: int = 3,
    hidden_dim: int = 128,
    dueling: bool = False,
) -> nn.Module:
    """Factory function to build the appropriate network.

    Args:
        state_dim: Input dimension.
        action_dim: Output dimension.
        hidden_dim: Hidden layer width.
        dueling: If True, use DuelingDQN; otherwise SimpleDQN.

    Returns:
        Instantiated network.
    """
    cls = DuelingDQN if dueling else SimpleDQN
    return cls(state_dim=state_dim, action_dim=action_dim, hidden_dim=hidden_dim)

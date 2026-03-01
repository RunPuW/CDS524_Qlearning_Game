"""Unified DQN Agent with configurable algorithm variants.

A single agent class handles all DQN variants via config flags:
    - use_double: Double DQN update rule (van Hasselt et al., 2016)
    - use_dueling: Dueling network architecture (Wang et al., 2016)
    - use_per: Prioritized Experience Replay (Schaul et al., 2016)

This avoids code duplication across variant classes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from config import TrainConfig
from network import build_network
from replay_buffer import (
    PrioritizedReplayBuffer,
    SampleBatch,
    Transition,
    UniformReplayBuffer,
)

logger = logging.getLogger(__name__)


class DQNAgent:
    """Configurable DQN agent.

    Args:
        config: Training configuration (hyperparameters + algorithm flags).

    Example:
        >>> cfg = TrainConfig(use_double=True, use_dueling=True)
        >>> agent = DQNAgent(cfg)
        >>> action = agent.select_action(state, training=True)
        >>> loss = agent.train_step()
    """

    def __init__(self, config: TrainConfig | None = None) -> None:
        self.cfg = config or TrainConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── Networks ──
        self.policy_net = build_network(
            state_dim=self.cfg.state_dim,
            action_dim=self.cfg.action_dim,
            hidden_dim=self.cfg.hidden_dim,
            dueling=self.cfg.use_dueling,
        ).to(self.device)

        self.target_net = build_network(
            state_dim=self.cfg.state_dim,
            action_dim=self.cfg.action_dim,
            hidden_dim=self.cfg.hidden_dim,
            dueling=self.cfg.use_dueling,
        ).to(self.device)

        # Sync target with policy
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # ── Optimizer ──
        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=1e-5,
        )

        # ── Replay buffer ──
        if self.cfg.use_per:
            self.memory: UniformReplayBuffer | PrioritizedReplayBuffer = (
                PrioritizedReplayBuffer(
                    capacity=self.cfg.buffer_size,
                    alpha=self.cfg.per_alpha,
                    beta=self.cfg.per_beta_start,
                    beta_increment=self.cfg.per_beta_increment,
                    epsilon=self.cfg.per_epsilon,
                    seed=self.cfg.seed,
                )
            )
        else:
            self.memory = UniformReplayBuffer(
                capacity=self.cfg.buffer_size, seed=self.cfg.seed
            )

        # ── Exploration ──
        self.epsilon = self.cfg.epsilon_start

        # ── Counters ──
        self.total_steps = 0
        self.train_steps = 0
        self.episodes = 0

        param_count = sum(p.numel() for p in self.policy_net.parameters())
        logger.info(
            "Agent initialized: device=%s, params=%d, double=%s, dueling=%s, per=%s",
            self.device, param_count,
            self.cfg.use_double, self.cfg.use_dueling, self.cfg.use_per,
        )

    # ── Action selection ────────────────────────────────────────────

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using epsilon-greedy policy.

        Args:
            state: Current state vector (17-dim).
            training: If True, use epsilon-greedy; if False, pure greedy.

        Returns:
            Action index (0, 1, or 2).
        """
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, self.cfg.action_dim)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_t)
            return q_values.argmax(dim=1).item()

    # ── Experience storage ──────────────────────────────────────────

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a transition in replay buffer."""
        self.memory.push(Transition(state, action, reward, next_state, done))
        self.total_steps += 1

    # ── Training ────────────────────────────────────────────────────

    def train_step(self) -> float | None:
        """Perform one gradient step if enough samples are available.

        Implements:
            - Standard DQN or Double DQN update (via cfg.use_double)
            - Importance sampling weights from PER (via cfg.use_per)

        Returns:
            Loss value, or None if buffer is too small.
        """
        if not self.memory.can_sample(self.cfg.batch_size):
            return None

        batch = self.memory.sample(self.cfg.batch_size)
        loss, td_errors = self._compute_loss(batch)

        # Gradient step
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.policy_net.parameters(), self.cfg.max_grad_norm
        )
        self.optimizer.step()

        # Update PER priorities if applicable
        if self.cfg.use_per and batch.indices is not None:
            self.memory.update_priorities(batch.indices, td_errors)

        # Update target network periodically
        self.train_steps += 1
        if self.train_steps % self.cfg.target_update_freq == 0:
            self._sync_target()
            logger.debug("Target network synced at train_step=%d", self.train_steps)

        return loss.item()

    def _compute_loss(
        self, batch: SampleBatch
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Compute TD loss with optional Double DQN.

        Standard DQN:
            target = r + γ * max_a' Q_target(s', a')

        Double DQN:
            a* = argmax_a' Q_policy(s', a')
            target = r + γ * Q_target(s', a*)

        Args:
            batch: Sampled batch from replay buffer.

        Returns:
            (loss_tensor, td_errors_numpy) — td_errors are for PER update.
        """
        states = torch.FloatTensor(batch.states).to(self.device)
        actions = torch.LongTensor(batch.actions).to(self.device)
        rewards = torch.FloatTensor(batch.rewards).to(self.device)
        next_states = torch.FloatTensor(batch.next_states).to(self.device)
        dones = torch.FloatTensor(batch.dones).to(self.device)
        weights = torch.FloatTensor(batch.weights).to(self.device)

        # Current Q(s, a)
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.cfg.use_double:
                # Double DQN: policy selects action, target evaluates
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                # Standard DQN: target selects and evaluates
                next_q = self.target_net(next_states).max(dim=1)[0]

            target_q = rewards + self.cfg.gamma * next_q * (1.0 - dones)

        # TD errors (for PER)
        td_errors = (target_q - current_q).detach().cpu().numpy()

        # Weighted MSE loss (weights=1 for uniform, IS weights for PER)
        element_loss = F.mse_loss(current_q, target_q, reduction="none")
        loss = (weights * element_loss).mean()

        return loss, td_errors

    def _sync_target(self) -> None:
        """Hard-copy policy weights to target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    # ── Epsilon decay ───────────────────────────────────────────────

    def decay_epsilon(self) -> None:
        """Multiplicative epsilon decay after each episode."""
        self.epsilon = max(self.cfg.epsilon_min, self.epsilon * self.cfg.epsilon_decay)

    # ── Persistence ─────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save model checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "total_steps": self.total_steps,
                "train_steps": self.train_steps,
                "episodes": self.episodes,
                "config": {
                    "use_double": self.cfg.use_double,
                    "use_dueling": self.cfg.use_dueling,
                    "use_per": self.cfg.use_per,
                },
            },
            path,
        )
        logger.info("Saved checkpoint to %s", path)

    def load(self, path: str | Path) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]
        self.total_steps = checkpoint["total_steps"]
        self.train_steps = checkpoint["train_steps"]
        self.episodes = checkpoint["episodes"]
        logger.info("Loaded checkpoint from %s (ep=%d)", path, self.episodes)

    # ── Diagnostics ─────────────────────────────────────────────────

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values for a state (for visualization/debugging)."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return self.policy_net(state_t).cpu().numpy().flatten()

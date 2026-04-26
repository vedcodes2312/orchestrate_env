"""
Trajectory: Data structures for collecting agent experience.

Each interaction produces a Transition (state, action, reward, next_state, done).
Transitions are grouped into Trajectories (one per episode) for training.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Transition:
    """A single (s, a, r, s', done) transition."""
    step: int
    agent_id: str
    observation: Dict[str, Any]
    action: Dict[str, Any]
    reward: float
    next_observation: Dict[str, Any]
    done: bool


@dataclass
class Trajectory:
    """A sequence of transitions forming one episode."""
    episode_id: str = ""
    transitions: List[Transition] = field(default_factory=list)
    total_reward: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add(self, transition: Transition) -> None:
        self.transitions.append(transition)
        self.total_reward += transition.reward

    @property
    def length(self) -> int:
        return len(self.transitions)

    def get_rewards(self) -> List[float]:
        return [t.reward for t in self.transitions]

    def get_discounted_returns(self, gamma: float = 0.99) -> List[float]:
        """Compute discounted returns from the end of the episode."""
        rewards = self.get_rewards()
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        return returns


class TrajectoryBuffer:
    """Rolling buffer of trajectories for batch training."""

    def __init__(self, max_size: int = 1000) -> None:
        self._buffer: List[Trajectory] = []
        self._max_size = max_size

    def add(self, trajectory: Trajectory) -> None:
        self._buffer.append(trajectory)
        if len(self._buffer) > self._max_size:
            self._buffer.pop(0)

    def sample(self, n: int) -> List[Trajectory]:
        import random
        return random.sample(self._buffer, min(n, len(self._buffer)))

    @property
    def size(self) -> int:
        return len(self._buffer)

    def clear(self) -> None:
        self._buffer.clear()

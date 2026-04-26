"""
Base Agent: Abstract interface for all agents in Orchestrate-AI.

Every agent must implement decide() which takes an observation and
returns an action. Agents can optionally implement learn() to update
their internal policy from collected trajectories.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, List, Optional
from orchestrate_env.models import OrchestrateAction, OrchestrateObservation


class AgentRole(str, Enum):
    PLANNER = "planner"
    EXECUTOR = "executor"
    VALIDATOR = "validator"
    OPTIMIZER = "optimizer"


class BaseAgent(ABC):
    """Abstract base class for all Orchestrate-AI agents."""

    def __init__(self, agent_id: str, role: AgentRole, model_name: Optional[str] = None):
        self._agent_id = agent_id
        self._role = role
        self._model_name = model_name or "rule-based"
        self._history: List[Dict[str, Any]] = []

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def role(self) -> AgentRole:
        return self._role

    @property
    def model_name(self) -> str:
        return self._model_name

    @abstractmethod
    def decide(self, observation: OrchestrateObservation) -> OrchestrateAction:
        """Given the current observation, decide what action to take."""
        ...

    def learn(self, trajectories: List[Dict[str, Any]]) -> Dict[str, float]:
        """Update internal policy from trajectories. Returns training metrics."""
        return {}

    def record(self, obs: OrchestrateObservation, action: OrchestrateAction, reward: float) -> None:
        """Record a transition for later learning."""
        self._history.append({
            "observation_step": obs.step_count,
            "action_type": action.action_type.value,
            "reward": reward,
        })

    def reset(self) -> None:
        """Reset agent state for a new episode."""
        self._history.clear()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self._agent_id}, role={self._role.value})"

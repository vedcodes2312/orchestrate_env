"""
Scheduler: Determines agent execution order based on scheduling mode.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List
from orchestrate_ai.agents.base_agent import BaseAgent
from orchestrate_env.models import OrchestrateObservation


class BaseScheduler(ABC):
    @abstractmethod
    def select(self, agents: List[BaseAgent], obs: OrchestrateObservation) -> List[BaseAgent]:
        ...


class SequentialScheduler(BaseScheduler):
    """Round-robin: one agent per step."""
    def select(self, agents: List[BaseAgent], obs: OrchestrateObservation) -> List[BaseAgent]:
        if not agents:
            return []
        idx = obs.step_count % len(agents)
        return [agents[idx]]


class ParallelScheduler(BaseScheduler):
    """All agents act simultaneously."""
    def select(self, agents: List[BaseAgent], obs: OrchestrateObservation) -> List[BaseAgent]:
        return list(agents)


class CollaborativeScheduler(BaseScheduler):
    """All agents act and share information."""
    def select(self, agents: List[BaseAgent], obs: OrchestrateObservation) -> List[BaseAgent]:
        return list(agents)


class CompetitiveScheduler(BaseScheduler):
    """All agents compete — best action wins."""
    def select(self, agents: List[BaseAgent], obs: OrchestrateObservation) -> List[BaseAgent]:
        return list(agents)

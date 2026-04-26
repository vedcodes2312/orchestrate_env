"""
Typed client wrapper for the Orchestrate-AI environment.
Provides programmatic access to the environment via direct instantiation.
"""

from __future__ import annotations
from typing import Optional
from orchestrate_env.models import OrchestrateAction, OrchestrateObservation, OrchestrateState
from orchestrate_env.server.environment import OrchestrateEnvironment
from orchestrate_ai.core.config import OrchestrateConfig


class OrchestrateClient:
    """Typed client for interacting with the Orchestrate environment."""

    def __init__(self, config: Optional[OrchestrateConfig] = None) -> None:
        self._env = OrchestrateEnvironment(config=config)

    def reset(self, goal: str = "Solve a complex multi-step problem", seed: Optional[int] = None) -> OrchestrateObservation:
        return self._env.reset(seed=seed, goal=goal)

    def step(self, action: OrchestrateAction) -> OrchestrateObservation:
        return self._env.step(action)

    @property
    def state(self) -> OrchestrateState:
        return self._env.state

    def close(self) -> None:
        self._env.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

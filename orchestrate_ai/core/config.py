"""
System Configuration for Orchestrate-AI.

Centralized configuration for all system parameters including
environment settings, agent configuration, reward weights,
training hyperparameters, and observability options.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class SchedulingMode(str, Enum):
    """How agents are scheduled to interact with the environment."""

    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    COLLABORATIVE = "collaborative"
    COMPETITIVE = "competitive"


class ModelTier(str, Enum):
    """Model scaling tiers from lightweight to heavy."""

    TINY = "tiny"          # TinyLlama, rule-based
    SMALL = "small"        # Phi-2
    MEDIUM = "medium"      # Mistral 7B
    LARGE = "large"        # LLaMA 2 7B+


@dataclass
class RewardConfig:
    """Weights for composite reward computation."""

    correctness_weight: float = 0.4
    efficiency_weight: float = 0.2
    coherence_weight: float = 0.2
    collaboration_weight: float = 0.2
    task_completion_bonus: float = 1.0
    failure_penalty: float = -0.5
    step_penalty: float = -0.01


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    num_episodes: int = 100
    max_steps_per_episode: int = 50
    learning_rate: float = 1e-4
    discount_factor: float = 0.99
    batch_size: int = 16
    trajectory_buffer_size: int = 1000
    save_interval: int = 10


@dataclass
class AgentConfig:
    """Configuration for a single agent."""

    agent_id: str = ""
    role: str = "executor"
    model_tier: ModelTier = ModelTier.TINY
    model_name: Optional[str] = None
    temperature: float = 0.7
    max_output_tokens: int = 512


@dataclass
class OrchestrateConfig:
    """
    Master configuration for the Orchestrate-AI system.

    Controls all aspects of the system: environment parameters,
    agent setup, reward engineering, training, and observability.
    """

    # Environment
    max_steps: int = 50
    max_tasks: int = 20
    min_value: int = 1
    max_value: int = 100

    # Agents
    scheduling_mode: SchedulingMode = SchedulingMode.SEQUENTIAL
    agents: List[AgentConfig] = field(default_factory=lambda: [
        AgentConfig(agent_id="planner-01", role="planner"),
        AgentConfig(agent_id="executor-01", role="executor"),
        AgentConfig(agent_id="validator-01", role="validator"),
    ])

    # Rewards
    rewards: RewardConfig = field(default_factory=RewardConfig)

    # Training
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # Model scaling
    current_tier: ModelTier = ModelTier.TINY

    # Observability
    log_level: str = "INFO"
    log_to_file: bool = True
    log_dir: str = "logs"
    metrics_export_format: str = "json"  # json or csv

    # Server
    server_host: str = "0.0.0.0"
    server_port: int = 8000

    def get_agent_config(self, agent_id: str) -> Optional[AgentConfig]:
        """Get config for a specific agent."""
        for agent in self.agents:
            if agent.agent_id == agent_id:
                return agent
        return None

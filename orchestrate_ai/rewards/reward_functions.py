"""
Reward Functions for Orchestrate-AI.

Implements composite reward computation with multiple dimensions:
correctness, efficiency, coherence, and collaboration. Careful reward
design prevents misalignment and encourages adaptive agent behavior.
"""

from __future__ import annotations
from typing import Optional
from orchestrate_ai.core.config import RewardConfig


def correctness_reward(score: float) -> float:
    """Reward based on output correctness (0.0 to 1.0)."""
    return max(0.0, min(1.0, score))


def efficiency_reward(steps_used: int, max_steps: int) -> float:
    """Reward for solving efficiently (fewer steps = higher reward)."""
    if max_steps <= 0:
        return 0.0
    return max(0.0, 1.0 - (steps_used / max_steps))


def coherence_reward(score: float) -> float:
    """Reward for logical consistency of outputs (0.0 to 1.0)."""
    return max(0.0, min(1.0, score))


def collaboration_reward(score: float) -> float:
    """Reward for effective multi-agent collaboration (0.0 to 1.0)."""
    return max(0.0, min(1.0, score))


def compute_composite_reward(
    correctness: float = 0.0,
    efficiency: float = 0.0,
    coherence: float = 0.0,
    collaboration: float = 0.0,
    config: Optional[RewardConfig] = None,
) -> float:
    """
    Compute weighted composite reward from multiple dimensions.

    Each dimension is weighted according to the RewardConfig.
    The result reflects how well the agent's action aligns with
    desired system behavior.
    """
    if config is None:
        config = RewardConfig()

    reward = (
        config.correctness_weight * correctness_reward(correctness)
        + config.efficiency_weight * efficiency_reward(int(efficiency * 100), 100)
        + config.coherence_weight * coherence_reward(coherence)
        + config.collaboration_weight * collaboration_reward(collaboration)
    )
    return round(reward, 4)

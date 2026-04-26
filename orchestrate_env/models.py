"""
Pydantic Models for the Orchestrate-AI Environment.

Defines the type-safe Action, Observation, and State classes
that flow through the OpenEnv step() / reset() / state() API.
These models are serialized over HTTP/WebSocket by the OpenEnv server.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------

class ActionType(str, Enum):
    """Types of actions an agent can take in the environment."""

    PLAN = "plan"              # Decompose a goal into sub-tasks
    EXECUTE = "execute"        # Execute a specific task
    VALIDATE = "validate"      # Validate another agent's output
    DELEGATE = "delegate"      # Assign a task to another agent
    SKIP = "skip"              # Skip the current turn
    SUBMIT = "submit"          # Submit final answer / mark task done


class OrchestrateAction(BaseModel):
    """
    An agent's action within the orchestration environment.

    This is what an agent sends to the environment via step().
    """

    agent_id: str = Field(
        ..., description="ID of the agent taking this action"
    )
    action_type: ActionType = Field(
        ..., description="Type of action being performed"
    )
    target_task_id: Optional[str] = Field(
        None, description="ID of the task this action targets"
    )
    payload: Dict[str, Any] = Field(
        default_factory=dict,
        description="Action-specific data (e.g., plan structure, execution output, validation score)",
    )
    reasoning: str = Field(
        default="",
        description="Agent's reasoning for choosing this action",
    )

    model_config = {"extra": "allow"}


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

class TaskSummary(BaseModel):
    """Compact summary of a single task for inclusion in observations."""

    id: str
    description: str
    status: str
    assigned_agent: Optional[str] = None
    output_preview: Optional[str] = None


class OrchestrateObservation(BaseModel):
    """
    The observation returned to agents after each step.

    Contains everything an agent needs to decide its next action.
    """

    # Current task graph state
    task_summaries: List[TaskSummary] = Field(
        default_factory=list,
        description="Summary of all tasks in the current graph",
    )
    ready_task_ids: List[str] = Field(
        default_factory=list,
        description="IDs of tasks ready for execution (dependencies met)",
    )
    current_task_id: Optional[str] = Field(
        None, description="ID of the task currently being addressed"
    )

    # Agent context
    agent_outputs: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Recent outputs from all agents (shared context)",
    )
    available_actions: List[str] = Field(
        default_factory=list,
        description="Action types available in the current state",
    )

    # Goal
    goal: str = Field(
        default="", description="The original user goal"
    )

    # Episode signals
    done: bool = Field(
        default=False, description="Whether the episode has ended"
    )
    reward: float = Field(
        default=0.0, description="Reward signal for this step"
    )

    # Metrics
    step_count: int = Field(
        default=0, description="Number of steps taken so far"
    )
    completion_ratio: float = Field(
        default=0.0, description="Fraction of tasks completed (0.0 - 1.0)"
    )
    metrics: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metrics"
    )

    # Feedback
    message: str = Field(
        default="", description="Human-readable status message"
    )

    model_config = {"extra": "allow"}


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class OrchestrateState(BaseModel):
    """
    Full internal state of the environment.

    This is richer than the observation — it includes information
    not visible to agents (like the full task graph with outputs).
    Accessible via the state() API for debugging and training.
    """

    episode_id: str = Field(
        default="", description="Unique episode identifier"
    )
    step_count: int = Field(
        default=0, description="Total steps taken in this episode"
    )
    goal: str = Field(
        default="", description="The original user goal"
    )

    # Full task graph (serialized)
    task_graph: Dict[str, Any] = Field(
        default_factory=dict, description="Complete task graph with all details"
    )

    # Agent tracking
    active_agents: List[str] = Field(
        default_factory=list, description="IDs of agents currently active"
    )
    agent_step_counts: Dict[str, int] = Field(
        default_factory=dict, description="Steps taken by each agent"
    )

    # Cumulative metrics
    cumulative_reward: float = Field(
        default=0.0, description="Total reward accumulated in this episode"
    )
    completed_tasks: int = Field(
        default=0, description="Number of tasks completed"
    )
    total_tasks: int = Field(
        default=0, description="Total number of tasks"
    )

    # History
    action_history: List[Dict[str, Any]] = Field(
        default_factory=list, description="Full history of actions taken"
    )

    model_config = {"extra": "allow"}

"""
OrchestrateEnvironment: The core OpenEnv environment.

This is where tasks become states, agent outputs become actions,
and rewards drive learning. Implements the Gymnasium-compatible
step() / reset() / state() interface required by OpenEnv.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from orchestrate_ai.core.config import OrchestrateConfig, RewardConfig
from orchestrate_ai.core.task_graph import TaskGraph, TaskNode, TaskStatus
from orchestrate_ai.rewards.reward_functions import compute_composite_reward
from orchestrate_env.models import (
    ActionType,
    OrchestrateAction,
    OrchestrateObservation,
    OrchestrateState,
    TaskSummary,
)


class OrchestrateEnvironment:
    """
    Multi-Agent Task Orchestration Environment.

    Transforms user goals into task graphs and provides the interaction
    surface where agents learn through step-by-step decision making.
    The environment follows the OpenEnv contract:
      - reset()  → initial observation
      - step()   → observation after action
      - state    → full internal state
      - close()  → cleanup
    """

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self, config: Optional[OrchestrateConfig] = None) -> None:
        self._config = config or OrchestrateConfig()
        self._task_graph = TaskGraph()
        self._episode_id = ""
        self._step_count = 0
        self._goal = ""
        self._action_history: List[Dict[str, Any]] = []
        self._agent_step_counts: Dict[str, int] = {}
        self._cumulative_reward = 0.0
        self._done = False
        self._agent_outputs: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # OpenEnv API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        goal: str = "Solve a complex multi-step problem",
    ) -> OrchestrateObservation:
        """
        Reset the environment with a new goal.

        The goal is decomposed into a task graph that defines the
        state space for agent interaction.
        """
        if seed is not None:
            import random
            random.seed(seed)

        self._episode_id = str(uuid.uuid4())[:8]
        self._step_count = 0
        self._goal = goal
        self._action_history = []
        self._agent_step_counts = {}
        self._cumulative_reward = 0.0
        self._done = False
        self._agent_outputs = []

        # Decompose goal into task graph
        self._task_graph = self._decompose_goal(goal)

        return self._build_observation(
            reward=0.0,
            message=f"Episode {self._episode_id} started. Goal: {goal}",
        )

    def step(self, action: OrchestrateAction) -> OrchestrateObservation:
        """
        Process an agent action and return the resulting observation.

        The environment updates the task graph based on the action,
        computes a reward, and checks for termination.
        """
        if self._done:
            return self._build_observation(
                reward=0.0,
                message="Episode already finished. Call reset().",
            )

        self._step_count += 1
        self._agent_step_counts[action.agent_id] = (
            self._agent_step_counts.get(action.agent_id, 0) + 1
        )

        # Record action
        action_record = {
            "step": self._step_count,
            "agent_id": action.agent_id,
            "action_type": action.action_type.value,
            "target_task_id": action.target_task_id,
            "payload": action.payload,
            "reasoning": action.reasoning,
        }
        self._action_history.append(action_record)

        # Process the action
        reward, message = self._process_action(action)

        # Check termination
        if self._task_graph.is_complete():
            self._done = True
            reward += self._config.rewards.task_completion_bonus
            message = f"All tasks completed! Final reward bonus: {self._config.rewards.task_completion_bonus}"
        elif self._task_graph.has_failed():
            self._done = True
            reward += self._config.rewards.failure_penalty
            message = "A task has failed. Episode terminated."
        elif self._step_count >= self._config.max_steps:
            self._done = True
            message = f"Max steps ({self._config.max_steps}) reached."

        # Apply step penalty
        reward += self._config.rewards.step_penalty
        self._cumulative_reward += reward

        return self._build_observation(reward=reward, message=message)

    @property
    def state(self) -> OrchestrateState:
        """Get the full internal state (richer than observation)."""
        return OrchestrateState(
            episode_id=self._episode_id,
            step_count=self._step_count,
            goal=self._goal,
            task_graph=self._task_graph.to_dict(),
            active_agents=list(self._agent_step_counts.keys()),
            agent_step_counts=self._agent_step_counts.copy(),
            cumulative_reward=self._cumulative_reward,
            completed_tasks=len(self._task_graph.get_completed_tasks()),
            total_tasks=self._task_graph.size,
            action_history=self._action_history.copy(),
        )

    def close(self) -> None:
        """Clean up resources."""
        self._task_graph = TaskGraph()
        self._action_history.clear()
        self._agent_outputs.clear()

    def get_metadata(self) -> Dict[str, Any]:
        """Return environment metadata for OpenEnv discovery."""
        return {
            "name": "orchestrate-env",
            "version": "0.1.0",
            "description": "Multi-Agent Task Orchestration RL Environment",
            "author": "Orchestrate-AI Team",
        }

    # ------------------------------------------------------------------
    # Internal Logic
    # ------------------------------------------------------------------

    def _decompose_goal(self, goal: str) -> TaskGraph:
        """
        Decompose a user goal into a task graph.

        Initially, we only create a single analysis task.
        The PlannerAgent will then expand this into a full DAG.
        """
        graph = TaskGraph()

        # Create the initial entry-point task
        node = TaskNode(
            id="analyze-goal",
            description=f"Analyze and decompose goal: {goal}",
            priority=10,
        )
        graph.add_task(node)

        return graph

    def _process_action(self, action: OrchestrateAction) -> tuple[float, str]:
        """
        Process an action and return (reward, message).

        Updates the task graph based on the action type.
        """
        reward = 0.0
        message = ""

        if action.action_type == ActionType.PLAN:
            reward, message = self._handle_plan(action)
        elif action.action_type == ActionType.EXECUTE:
            reward, message = self._handle_execute(action)
        elif action.action_type == ActionType.VALIDATE:
            reward, message = self._handle_validate(action)
        elif action.action_type == ActionType.DELEGATE:
            reward, message = self._handle_delegate(action)
        elif action.action_type == ActionType.SUBMIT:
            reward, message = self._handle_submit(action)
        elif action.action_type == ActionType.SKIP:
            reward = self._config.rewards.step_penalty
            message = f"Agent {action.agent_id} skipped."
        else:
            message = f"Unknown action type: {action.action_type}"

        # Store agent output
        self._agent_outputs.append({
            "step": self._step_count,
            "agent_id": action.agent_id,
            "action_type": action.action_type.value,
            "result": message,
            "reward": reward,
        })

        return reward, message

    def _handle_plan(self, action: OrchestrateAction) -> tuple[float, str]:
        """Handle a PLAN action — agent proposes task decomposition."""
        plan_data = action.payload.get("plan", [])
        if plan_data:
            # Add new tasks from the plan
            for task_data in plan_data:
                node = TaskNode(
                    id=task_data.get("id", str(uuid.uuid4())[:8]),
                    description=task_data.get("description", ""),
                    dependencies=task_data.get("dependencies", []),
                    priority=task_data.get("priority", 0),
                )
                self._task_graph.add_task(node)
            return 0.2, f"Agent {action.agent_id} created {len(plan_data)} tasks."
        return 0.05, f"Agent {action.agent_id} submitted a plan (no new tasks)."

    def _handle_execute(self, action: OrchestrateAction) -> tuple[float, str]:
        """Handle an EXECUTE action — agent produces output for a task."""
        task_id = action.target_task_id
        if not task_id:
            return -0.1, "EXECUTE requires a target_task_id."

        task = self._task_graph.get_task(task_id)
        if task is None:
            return -0.1, f"Task {task_id} not found."

        if task.status == TaskStatus.COMPLETED:
            return -0.05, f"Task {task_id} already completed."

        # Check if dependencies are met
        ready_ids = [t.id for t in self._task_graph.get_ready_tasks()]
        in_progress_ids = [t.id for t in self._task_graph.get_in_progress_tasks()]

        if task_id not in ready_ids and task_id not in in_progress_ids:
            return -0.1, f"Task {task_id} dependencies not met."

        # Execute: mark task as completed with output
        output = action.payload.get("output", "Task completed successfully.")
        quality = action.payload.get("quality", 0.7)  # 0.0 - 1.0

        self._task_graph.update_task(
            task_id,
            status=TaskStatus.COMPLETED,
            output=output,
            assigned_agent=action.agent_id,
        )

        reward = compute_composite_reward(
            correctness=quality,
            efficiency=max(0, 1.0 - (self._step_count / self._config.max_steps)),
            coherence=0.8,
            collaboration=0.5,
            config=self._config.rewards,
        )

        return reward, f"Agent {action.agent_id} completed task '{task_id}'."

    def _handle_validate(self, action: OrchestrateAction) -> tuple[float, str]:
        """Handle a VALIDATE action — agent checks another agent's output."""
        task_id = action.target_task_id
        if not task_id:
            return -0.1, "VALIDATE requires a target_task_id."

        task = self._task_graph.get_task(task_id)
        if task is None:
            return -0.1, f"Task {task_id} not found."

        if task.status != TaskStatus.COMPLETED:
            return -0.05, f"Task {task_id} not yet completed — nothing to validate."

        validation_score = action.payload.get("score", 0.8)
        is_approved = action.payload.get("approved", True)

        if is_approved:
            return 0.1, f"Agent {action.agent_id} validated task '{task_id}' (score={validation_score})."
        else:
            # Reject: reset task to pending for re-execution
            task.rejection_count += 1
            task.hallucination_detected = True
            self._task_graph.update_task(task_id, status=TaskStatus.PENDING, output=None)
            return 0.05, f"Agent {action.agent_id} rejected task '{task_id}' (hallucination detected) — reset to pending."

    def _handle_delegate(self, action: OrchestrateAction) -> tuple[float, str]:
        """Handle a DELEGATE action — assign a task to a specific agent."""
        task_id = action.target_task_id
        target_agent = action.payload.get("target_agent")

        if not task_id or not target_agent:
            return -0.1, "DELEGATE requires target_task_id and payload.target_agent."

        task = self._task_graph.get_task(task_id)
        if task is None:
            return -0.1, f"Task {task_id} not found."

        self._task_graph.update_task(
            task_id,
            status=TaskStatus.IN_PROGRESS,
            assigned_agent=target_agent,
        )
        return 0.05, f"Agent {action.agent_id} delegated task '{task_id}' to {target_agent}."

    def _handle_submit(self, action: OrchestrateAction) -> tuple[float, str]:
        """Handle a SUBMIT action — agent marks a task as definitively done."""
        task_id = action.target_task_id
        if task_id:
            task = self._task_graph.get_task(task_id)
            if task and task.status != TaskStatus.COMPLETED:
                self._task_graph.update_task(task_id, status=TaskStatus.COMPLETED)
                return 0.15, f"Agent {action.agent_id} submitted task '{task_id}'."
        return 0.0, f"Agent {action.agent_id} submitted (no effect)."

    # ------------------------------------------------------------------
    # Observation Builder
    # ------------------------------------------------------------------

    def _build_observation(
        self,
        reward: float = 0.0,
        message: str = "",
    ) -> OrchestrateObservation:
        """Construct an observation from the current environment state."""
        task_summaries = []
        for node in self._task_graph.nodes.values():
            output_preview = None
            if node.output:
                output_preview = str(node.output)[:100]
            task_summaries.append(
                TaskSummary(
                    id=node.id,
                    description=node.description,
                    status=node.status.value,
                    assigned_agent=node.assigned_agent,
                    output_preview=output_preview,
                )
            )

        ready_tasks = self._task_graph.get_ready_tasks()
        available_actions = [at.value for at in ActionType]

        return OrchestrateObservation(
            task_summaries=task_summaries,
            ready_task_ids=[t.id for t in ready_tasks],
            current_task_id=ready_tasks[0].id if ready_tasks else None,
            agent_outputs=self._agent_outputs[-10:],  # Last 10 outputs
            available_actions=available_actions,
            goal=self._goal,
            done=self._done,
            reward=reward,
            step_count=self._step_count,
            completion_ratio=self._task_graph.completion_ratio(),
            message=message,
        )

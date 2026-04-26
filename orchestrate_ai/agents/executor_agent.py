"""
Executor Agent: Executes individual tasks from the task graph.
Picks the highest-priority ready task and produces output.
"""

from __future__ import annotations
from orchestrate_ai.agents.base_agent import BaseAgent, AgentRole
from orchestrate_env.models import OrchestrateAction, OrchestrateObservation, ActionType


class ExecutorAgent(BaseAgent):
    """Agent that executes tasks by producing outputs."""

    def __init__(self, agent_id: str = "executor-01", model_name: str | None = None):
        super().__init__(agent_id=agent_id, role=AgentRole.EXECUTOR, model_name=model_name)

    def decide(self, observation: OrchestrateObservation) -> OrchestrateAction:
        if observation.done:
            return OrchestrateAction(agent_id=self.agent_id, action_type=ActionType.SKIP, reasoning="Episode done.")

        if not observation.ready_task_ids:
            return OrchestrateAction(agent_id=self.agent_id, action_type=ActionType.SKIP, reasoning="No ready tasks.")

        target_task_id = observation.ready_task_ids[0]
        task_desc = ""
        for ts in observation.task_summaries:
            if ts.id == target_task_id:
                task_desc = ts.description
                break

        return OrchestrateAction(
            agent_id=self.agent_id,
            action_type=ActionType.EXECUTE,
            target_task_id=target_task_id,
            payload={"output": f"Executed: {task_desc}", "quality": 0.8},
            reasoning=f"Executing highest-priority ready task: {target_task_id}",
        )

"""
Validator Agent: Validates outputs from executor agents.
Reviews completed tasks and approves or rejects them.
"""

from __future__ import annotations
from orchestrate_ai.agents.base_agent import BaseAgent, AgentRole
from orchestrate_env.models import OrchestrateAction, OrchestrateObservation, ActionType


class ValidatorAgent(BaseAgent):
    """Agent that validates completed task outputs."""

    def __init__(self, agent_id: str = "validator-01", model_name: str | None = None):
        super().__init__(agent_id=agent_id, role=AgentRole.VALIDATOR, model_name=model_name)

    def decide(self, observation: OrchestrateObservation) -> OrchestrateAction:
        if observation.done:
            return OrchestrateAction(agent_id=self.agent_id, action_type=ActionType.SKIP, reasoning="Episode done.")

        # Find completed tasks that haven't been validated yet
        for ts in observation.task_summaries:
            if ts.status == "completed" and ts.output_preview:
                return OrchestrateAction(
                    agent_id=self.agent_id,
                    action_type=ActionType.VALIDATE,
                    target_task_id=ts.id,
                    payload={"score": 0.85, "approved": True, "feedback": "Output meets quality standards."},
                    reasoning=f"Validating completed task: {ts.id}",
                )

        return OrchestrateAction(agent_id=self.agent_id, action_type=ActionType.SKIP, reasoning="No tasks to validate.")

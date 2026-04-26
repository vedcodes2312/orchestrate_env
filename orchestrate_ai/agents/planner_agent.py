"""
Planner Agent: Decomposes goals into task graphs.

Analyzes the current observation and creates structured plans
by emitting PLAN actions with sub-task definitions.
"""

from __future__ import annotations
from orchestrate_ai.agents.base_agent import BaseAgent, AgentRole
from orchestrate_env.models import OrchestrateAction, OrchestrateObservation, ActionType


class PlannerAgent(BaseAgent):
    """Agent that creates and refines task decompositions."""

    def __init__(self, agent_id: str = "planner-01", model_name: str | None = None):
        super().__init__(agent_id=agent_id, role=AgentRole.PLANNER, model_name=model_name)

    def decide(self, observation: OrchestrateObservation) -> OrchestrateAction:
        """Analyze observation and emit a PLAN action if needed."""
        # 1. Check if the initial analysis task is completed but no sub-tasks exist
        has_analysis = any(t.id == "analyze-goal" for t in observation.task_summaries)
        has_subtasks = len(observation.task_summaries) > 1
        
        # If we have only the analyze-goal task, we must plan the expansion
        if has_analysis and not has_subtasks:
            return OrchestrateAction(
                agent_id=self.agent_id,
                action_type=ActionType.PLAN,
                payload={"plan": self._generate_plan(observation.goal)},
                reasoning=f"Decomposing complex goal '{observation.goal}' into actionable sub-tasks.",
            )

        # If all tasks are done or no ready tasks, skip
        if observation.done or not observation.ready_task_ids:
            return OrchestrateAction(
                agent_id=self.agent_id,
                action_type=ActionType.SKIP,
                reasoning="No planning needed at this stage.",
            )

        return OrchestrateAction(
            agent_id=self.agent_id,
            action_type=ActionType.SKIP,
            reasoning="Plan expansion completed. Deferring to executors.",
        )

    def _generate_plan(self, goal: str) -> list:
        """
        Generate a dynamic task plan based on goal keywords.
        Simulates an LLM's decomposition capabilities.
        """
        g_lower = goal.lower()
        
        # Scenario: Math / Equation / Formula
        if any(w in g_lower for w in ["math", "equation", "formula", "regression", "calc"]):
            return [
                {"id": "define-vars", "description": "Identify and define all mathematical variables", "dependencies": ["analyze-goal"], "priority": 5},
                {"id": "write-formula", "description": "Construct the formal mathematical equation", "dependencies": ["define-vars"], "priority": 4},
                {"id": "validate-math", "description": "Verify formula correctness and constraints", "dependencies": ["write-formula"], "priority": 3},
                {"id": "synthesize-result", "description": "Finalize result with explanations", "dependencies": ["validate-math"], "priority": 2},
            ]
        
        # Scenario: Research / Report / Document
        if any(w in g_lower for w in ["research", "report", "write", "document", "article"]):
            return [
                {"id": "gather-data", "description": "Search and collect relevant information", "dependencies": ["analyze-goal"], "priority": 5},
                {"id": "outline", "description": "Create a structured outline of the report", "dependencies": ["gather-data"], "priority": 4},
                {"id": "draft-sections", "description": "Write the initial draft of all sections", "dependencies": ["outline"], "priority": 3},
                {"id": "fact-check", "description": "Validate claims and citations", "dependencies": ["draft-sections"], "priority": 2},
                {"id": "finalize", "description": "Format and export the final document", "dependencies": ["fact-check"], "priority": 1},
            ]

        # Default Generic Plan
        return [
            {"id": "setup", "description": "Prepare the workspace and dependencies", "dependencies": ["analyze-goal"], "priority": 5},
            {"id": "execute-core", "description": "Perform the primary task logic", "dependencies": ["setup"], "priority": 4},
            {"id": "verify", "description": "Validate results against requirements", "dependencies": ["execute-core"], "priority": 3},
            {"id": "submit-final", "description": "Submit the finalized work", "dependencies": ["verify"], "priority": 2},
        ]

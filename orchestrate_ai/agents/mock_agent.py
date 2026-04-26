"""
Mock Agents: Simple rule-based agents for local testing without GPU.
These demonstrate the agent interface and can run the full step loop.
"""

from __future__ import annotations
from orchestrate_ai.agents.planner_agent import PlannerAgent
from orchestrate_ai.agents.executor_agent import ExecutorAgent
from orchestrate_ai.agents.validator_agent import ValidatorAgent
from orchestrate_env.models import ActionType


class MockPlannerAgent(PlannerAgent):
    """Rule-based planner for testing."""
    def __init__(self, agent_id: str = "mock-planner"):
        super().__init__(agent_id=agent_id, model_name="rule-based")


class MockExecutorAgent(ExecutorAgent):
    """Rule-based executor for testing."""
    def __init__(self, agent_id: str = "mock-executor"):
        super().__init__(agent_id=agent_id, model_name="rule-based")


class MockValidatorAgent(ValidatorAgent):
    """Rule-based validator for testing with simulated hallucinations."""
    def __init__(self, agent_id: str = "mock-validator"):
        super().__init__(agent_id=agent_id, model_name="rule-based")

    def decide(self, observation: OrchestrateObservation) -> OrchestrateAction:
        import random
        action = super().decide(observation)
        
        # Simulate a hallucination rejection 20% of the time for 'execute' tasks
        if action.action_type == ActionType.VALIDATE and random.random() < 0.2:
            action.payload["approved"] = False
            action.payload["score"] = 0.3
            action.payload["feedback"] = "Hallucination detected: Output contains inconsistent facts."
            action.reasoning = "Rejecting due to simulated hallucination for demo purposes."
            
        return action

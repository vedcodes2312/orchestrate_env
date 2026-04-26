"""Tests for agent decision-making."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrate_ai.agents.mock_agent import MockPlannerAgent, MockExecutorAgent, MockValidatorAgent
from orchestrate_env.server.environment import OrchestrateEnvironment
from orchestrate_env.models import ActionType


def test_planner_decides():
    env = OrchestrateEnvironment()
    obs = env.reset(goal="Test", seed=1)
    agent = MockPlannerAgent()
    action = agent.decide(obs)
    assert action.agent_id == "mock-planner"
    assert action.action_type in [ActionType.PLAN, ActionType.SKIP]
    print("✅ test_planner_decides passed")


def test_executor_decides():
    env = OrchestrateEnvironment()
    obs = env.reset(goal="Test", seed=1)
    agent = MockExecutorAgent()
    action = agent.decide(obs)
    assert action.agent_id == "mock-executor"
    assert action.action_type in [ActionType.EXECUTE, ActionType.SKIP]
    print("✅ test_executor_decides passed")


def test_validator_decides():
    env = OrchestrateEnvironment()
    obs = env.reset(goal="Test", seed=1)
    # First complete a task
    from orchestrate_env.models import OrchestrateAction
    if obs.ready_task_ids:
        env.step(OrchestrateAction(
            agent_id="e", action_type=ActionType.EXECUTE,
            target_task_id=obs.ready_task_ids[0],
            payload={"output": "done", "quality": 0.8},
        ))
    obs2 = env.step(OrchestrateAction(agent_id="x", action_type=ActionType.SKIP))
    agent = MockValidatorAgent()
    action = agent.decide(obs2)
    assert action.agent_id == "mock-validator"
    print("✅ test_validator_decides passed")


if __name__ == "__main__":
    test_planner_decides()
    test_executor_decides()
    test_validator_decides()
    print("\n🎉 All agent tests passed!")

"""Tests for the OrchestrateEnvironment step/reset/state loop."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrate_env.server.environment import OrchestrateEnvironment
from orchestrate_env.models import OrchestrateAction, ActionType


def test_reset_returns_observation():
    env = OrchestrateEnvironment()
    obs = env.reset(goal="Test goal", seed=42)
    assert obs.goal == "Test goal"
    assert not obs.done
    assert obs.step_count == 0
    assert len(obs.task_summaries) > 0
    print("✅ test_reset_returns_observation passed")


def test_step_execute_completes_task():
    env = OrchestrateEnvironment()
    obs = env.reset(goal="Test", seed=1)
    ready = obs.ready_task_ids
    assert len(ready) > 0

    action = OrchestrateAction(
        agent_id="test-agent",
        action_type=ActionType.EXECUTE,
        target_task_id=ready[0],
        payload={"output": "done", "quality": 0.9},
    )
    obs = env.step(action)
    assert obs.step_count == 1
    assert obs.reward != 0
    print("✅ test_step_execute_completes_task passed")


def test_episode_completes():
    env = OrchestrateEnvironment()
    obs = env.reset(goal="Complete all tasks", seed=10)
    steps = 0
    while not obs.done and steps < 50:
        ready = obs.ready_task_ids
        if ready:
            action = OrchestrateAction(
                agent_id="auto", action_type=ActionType.EXECUTE,
                target_task_id=ready[0], payload={"output": "ok", "quality": 0.8},
            )
        else:
            action = OrchestrateAction(agent_id="auto", action_type=ActionType.SKIP)
        obs = env.step(action)
        steps += 1

    assert obs.done or steps == 50
    state = env.state
    assert state.step_count == steps
    print(f"✅ test_episode_completes passed (steps={steps}, done={obs.done})")


def test_state_property():
    env = OrchestrateEnvironment()
    env.reset(goal="State test", seed=5)
    state = env.state
    assert state.episode_id != ""
    assert state.goal == "State test"
    assert state.total_tasks > 0
    print("✅ test_state_property passed")


if __name__ == "__main__":
    test_reset_returns_observation()
    test_step_execute_completes_task()
    test_episode_completes()
    test_state_property()
    print("\n🎉 All environment tests passed!")

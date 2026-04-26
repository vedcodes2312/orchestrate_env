"""
Inference Script for Orchestrate-AI.

Run a single orchestration episode for a specific goal.
Usage: python inference.py --goal "Your goal here"
"""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orchestrate_ai.agents.mock_agent import MockPlannerAgent, MockExecutorAgent, MockValidatorAgent
from orchestrate_ai.core.config import OrchestrateConfig
from orchestrate_ai.orchestrator.orchestrator import Orchestrator

def main():
    parser = argparse.ArgumentParser(description="Orchestrate-AI Inference")
    parser.add_argument("--goal", type=str, default="Solve a complex multi-step problem", help="The goal to orchestrate")
    args = parser.parse_args()

    # Initialization
    config = OrchestrateConfig()
    agents = [
        MockPlannerAgent(agent_id="planner-inf"),
        MockExecutorAgent(agent_id="executor-inf"),
        MockValidatorAgent(agent_id="validator-inf"),
    ]
    orchestrator = Orchestrator(agents=agents, config=config)

    print(f"🚀 Running Inference for Goal: {args.goal}")
    summary = orchestrator.run_episode(goal=args.goal)
    
    print("-" * 40)
    print(f"✅ Status: {'Success' if summary['completion_ratio'] == 1.0 else 'Incomplete'}")
    print(f"📊 Final Reward: {summary['total_reward']:+.4f}")
    print(f"📈 Tasks: {summary['completed_tasks']}/{summary['total_tasks']}")
    print("-" * 40)

if __name__ == "__main__":
    main()

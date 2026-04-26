"""
Suite of diverse orchestration examples to test the environment and agents.
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from orchestrate_ai.agents.mock_agent import MockPlannerAgent, MockExecutorAgent, MockValidatorAgent
from orchestrate_ai.core.config import OrchestrateConfig
from orchestrate_ai.orchestrator.orchestrator import Orchestrator

EXAMPLES = [
    "Security Audit for Cloud Infrastructure",
    "Automated Software Release Pipeline",
    "Market Research Report on Generative AI",
    "Onboarding Process for New Employees",
    "Crisis Management Response for Data Breach",
    "Plan a 3-Day Technical Hackathon",
    "Deploy a Multi-Agent RL Environment"
]

def run_test(goal: str):
    print(f"\n{'='*60}")
    print(f"🎯 TESTING GOAL: {goal}")
    print(f"{'='*60}")
    
    config = OrchestrateConfig()
    agents = [
        MockPlannerAgent(agent_id="planner"),
        MockExecutorAgent(agent_id="executor"),
        MockValidatorAgent(agent_id="validator"),
    ]
    orchestrator = Orchestrator(agents=agents, config=config)
    
    summary = orchestrator.run_episode(goal=goal)
    
    print(f"\n📊 RESULTS for '{goal}':")
    print(f"   Status:      {'✅ SUCCESS' if summary['completion_ratio'] == 1.0 else '❌ INCOMPLETE'}")
    print(f"   Tasks:       {summary['completed_tasks']}/{summary['total_tasks']}")
    print(f"   Total Steps: {summary['total_steps']}")
    print(f"   Total Reward: {summary['total_reward']:+.2f}")
    print(f"   Agents Used: {', '.join(summary['agents_used'])}")

def main():
    print("🚀 Starting Diverse Scenario Test Suite...")
    for goal in EXAMPLES:
        run_test(goal)
    print("\n✅ All test scenarios completed!")

if __name__ == "__main__":
    main()

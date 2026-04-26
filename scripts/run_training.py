"""
Run Training: Extended training loop runner for Orchestrate-AI.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrate_ai.agents.mock_agent import MockPlannerAgent, MockExecutorAgent, MockValidatorAgent
from orchestrate_ai.core.config import OrchestrateConfig
from orchestrate_ai.orchestrator.orchestrator import Orchestrator
from orchestrate_ai.training.trainer import Trainer


def main():
    config = OrchestrateConfig(max_steps=30)
    config.training.num_episodes = 20

    agents = [
        MockPlannerAgent(agent_id="planner-01"),
        MockExecutorAgent(agent_id="executor-01"),
        MockValidatorAgent(agent_id="validator-01"),
    ]

    orchestrator = Orchestrator(agents=agents, config=config)
    trainer = Trainer(orchestrator=orchestrator, config=config)

    result = trainer.train(
        goal="Develop a REST API with authentication and database integration",
        verbose=True,
    )

    # Export
    os.makedirs("output", exist_ok=True)
    orchestrator.metrics.export_json("output/training_metrics.json")
    orchestrator.metrics.export_csv("output/training_metrics.csv")
    print(f"\nMetrics exported to output/")

    orchestrator.close()


if __name__ == "__main__":
    main()

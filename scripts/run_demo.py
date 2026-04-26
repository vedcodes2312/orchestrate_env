"""
Run Demo: End-to-end demonstration of Orchestrate-AI.

Creates the environment, spawns agents, runs an orchestration
episode, and displays results with the rich dashboard.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrate_ai.agents.mock_agent import MockPlannerAgent, MockExecutorAgent, MockValidatorAgent
from orchestrate_ai.core.config import OrchestrateConfig
from orchestrate_ai.orchestrator.orchestrator import Orchestrator
from orchestrate_ai.observability.dashboard import (
    display_episode_summary,
    display_task_graph,
    display_training_summary,
    display_reward_curve,
    console,
)
from rich.panel import Panel


def main():
    console.print(Panel(
        "[bold cyan]ORCHESTRATE-AI[/bold cyan]\n"
        "[dim]Multi-Agent Reinforcement Learning System using OpenEnv[/dim]",
        title="🚀 Demo",
        border_style="bright_blue",
    ))

    # Configure
    config = OrchestrateConfig(max_steps=30)

    # Create agents
    agents = [
        MockPlannerAgent(agent_id="planner-01"),
        MockExecutorAgent(agent_id="executor-01"),
        MockValidatorAgent(agent_id="validator-01"),
    ]

    console.print(f"\n[bold]Agents:[/bold]")
    for agent in agents:
        console.print(f"  • {agent}")

    # Create orchestrator
    orchestrator = Orchestrator(agents=agents, config=config)

    # Run a single episode
    console.print(f"\n[bold yellow]▶ Running Episode...[/bold yellow]\n")
    goal = "Build a machine learning pipeline for sentiment analysis"
    summary = orchestrator.run_episode(goal=goal, seed=42)

    # Display results
    display_episode_summary(summary)

    # Show task graph
    state = orchestrator._client.state
    display_task_graph(state.task_graph)

    # Run a small training loop
    console.print(f"\n[bold yellow]▶ Running Training (5 episodes)...[/bold yellow]\n")
    summaries = orchestrator.run_training(goal=goal, num_episodes=5)

    # Display training metrics
    display_training_summary(orchestrator.metrics)
    display_reward_curve(orchestrator.metrics.reward_curve)

    # Export metrics
    os.makedirs("output", exist_ok=True)
    orchestrator.metrics.export_json("output/metrics.json")
    console.print(f"\n[green]✅ Metrics exported to output/metrics.json[/green]")

    orchestrator.close()
    console.print(f"\n[bold green]Demo complete![/bold green]")


if __name__ == "__main__":
    main()

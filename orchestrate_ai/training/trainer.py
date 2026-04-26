"""
Trainer: RL training loop that collects trajectories and updates policies.

Runs the orchestrator for multiple episodes, collects experience data,
and feeds it back to agents for policy improvement.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from orchestrate_ai.agents.base_agent import BaseAgent
from orchestrate_ai.core.config import OrchestrateConfig
from orchestrate_ai.orchestrator.orchestrator import Orchestrator
from orchestrate_ai.observability.metrics import MetricsCollector


class Trainer:
    """RL trainer for multi-agent orchestration."""

    def __init__(
        self,
        orchestrator: Orchestrator,
        config: Optional[OrchestrateConfig] = None,
    ) -> None:
        self._orchestrator = orchestrator
        self._config = config or OrchestrateConfig()
        self._training_history: List[Dict[str, Any]] = []

    def train(
        self,
        goal: str = "Solve a complex multi-step problem",
        num_episodes: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Run the full training loop.

        Returns training summary with reward curves and performance metrics.
        """
        n_episodes = num_episodes or self._config.training.num_episodes

        if verbose:
            print(f"🚀 Starting training: {n_episodes} episodes")
            print(f"   Goal: {goal}")
            print(f"   Agents: {[a.agent_id for a in self._orchestrator.agents]}")
            print("-" * 60)

        episode_summaries = []
        for ep in range(n_episodes):
            summary = self._orchestrator.run_episode(goal=goal, seed=ep)
            episode_summaries.append(summary)
            self._training_history.append(summary)

            if verbose and (ep + 1) % max(1, n_episodes // 10) == 0:
                avg_reward = sum(s["total_reward"] for s in episode_summaries[-10:]) / min(10, len(episode_summaries))
                completion = summary["completion_ratio"]
                print(f"  Episode {ep+1:4d}/{n_episodes} | Reward: {summary['total_reward']:+.3f} | "
                      f"Avg(10): {avg_reward:+.3f} | Completion: {completion:.0%}")

        # Training summary
        rewards = [s["total_reward"] for s in episode_summaries]
        result = {
            "total_episodes": n_episodes,
            "avg_reward": round(sum(rewards) / len(rewards), 4) if rewards else 0,
            "max_reward": round(max(rewards), 4) if rewards else 0,
            "min_reward": round(min(rewards), 4) if rewards else 0,
            "final_10_avg": round(sum(rewards[-10:]) / min(10, len(rewards)), 4) if rewards else 0,
            "avg_completion": round(
                sum(s["completion_ratio"] for s in episode_summaries) / len(episode_summaries), 2
            ) if episode_summaries else 0,
        }

        if verbose:
            print("-" * 60)
            print(f"✅ Training complete!")
            print(f"   Avg Reward:  {result['avg_reward']:+.4f}")
            print(f"   Max Reward:  {result['max_reward']:+.4f}")
            print(f"   Avg Completion: {result['avg_completion']:.0%}")

        return result

    @property
    def history(self) -> List[Dict[str, Any]]:
        return self._training_history

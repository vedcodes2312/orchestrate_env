"""
Orchestrator: Main engine that coordinates agents and the environment.

Manages the end-to-end loop:
  1. Receive user goal
  2. Reset environment
  3. Schedule agents to interact with the environment
  4. Collect trajectories
  5. Report results
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from orchestrate_ai.agents.base_agent import BaseAgent
from orchestrate_ai.core.config import OrchestrateConfig, SchedulingMode
from orchestrate_ai.observability.logger import OrchestrateLogger
from orchestrate_ai.observability.metrics import MetricsCollector
from orchestrate_env.client import OrchestrateClient
from orchestrate_env.models import OrchestrateObservation


class Orchestrator:
    """
    Main orchestration engine for Orchestrate-AI.

    Coordinates multiple agents interacting with the OpenEnv
    environment through configurable scheduling modes.
    """

    def __init__(
        self,
        agents: List[BaseAgent],
        config: Optional[OrchestrateConfig] = None,
    ) -> None:
        self._agents = agents
        self._config = config or OrchestrateConfig()
        self._client = OrchestrateClient(config=self._config)
        self._logger = OrchestrateLogger(config=self._config)
        self._metrics = MetricsCollector()
        self._trajectories: List[Dict[str, Any]] = []

    @property
    def agents(self) -> List[BaseAgent]:
        return self._agents

    @property
    def metrics(self) -> MetricsCollector:
        return self._metrics

    def run_episode(
        self,
        goal: str = "Solve a complex multi-step problem",
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run a single episode: reset → step loop → results.

        Returns episode summary with metrics and trajectory data.
        """
        # Reset
        obs = self._client.reset(goal=goal, seed=seed)
        self._logger.log_reset(goal, obs)
        for agent in self._agents:
            agent.reset()

        episode_rewards: List[float] = []
        episode_trajectory: List[Dict[str, Any]] = []
        step = 0

        # Step loop
        while not obs.done and step < self._config.max_steps:
            # Schedule agents based on mode
            agents_to_run = self._schedule_agents(obs)

            for agent in agents_to_run:
                if obs.done:
                    break

                # Agent decides
                action = agent.decide(obs)
                prev_obs = obs

                # Environment step
                obs = self._client.step(action)
                step += 1

                # Record
                agent.record(prev_obs, action, obs.reward)
                episode_rewards.append(obs.reward)
                episode_trajectory.append({
                    "step": step,
                    "agent_id": agent.agent_id,
                    "action_type": action.action_type.value,
                    "reward": obs.reward,
                    "done": obs.done,
                    "completion": obs.completion_ratio,
                })

                self._logger.log_step(step, agent.agent_id, action, obs)

        # Collect final state
        final_state = self._client.state
        self._trajectories.append({
            "episode_id": final_state.episode_id,
            "goal": goal,
            "trajectory": episode_trajectory,
        })

        # Record metrics
        total_reward = sum(episode_rewards)
        self._metrics.record_episode(
            episode_id=final_state.episode_id,
            total_reward=total_reward,
            steps=step,
            completed_tasks=final_state.completed_tasks,
            total_tasks=final_state.total_tasks,
        )

        summary = {
            "episode_id": final_state.episode_id,
            "goal": goal,
            "total_steps": step,
            "total_reward": round(total_reward, 4),
            "cumulative_reward": round(final_state.cumulative_reward, 4),
            "completed_tasks": final_state.completed_tasks,
            "total_tasks": final_state.total_tasks,
            "completion_ratio": round(final_state.completed_tasks / max(final_state.total_tasks, 1), 2),
            "agents_used": list(final_state.agent_step_counts.keys()),
        }

        self._logger.log_episode_summary(summary)
        return summary

    def run_training(
        self,
        goal: str = "Solve a complex multi-step problem",
        num_episodes: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Run multiple episodes for training."""
        n = num_episodes or self._config.training.num_episodes
        summaries = []
        for ep in range(n):
            summary = self.run_episode(goal=goal, seed=ep)
            summaries.append(summary)

            # Periodic learning
            if (ep + 1) % 10 == 0:
                for agent in self._agents:
                    agent.learn(self._trajectories[-10:])

        return summaries

    def _schedule_agents(self, obs: OrchestrateObservation) -> List[BaseAgent]:
        """Select which agents run based on scheduling mode."""
        mode = self._config.scheduling_mode

        if mode == SchedulingMode.SEQUENTIAL:
            # Round-robin through agents
            idx = obs.step_count % len(self._agents)
            return [self._agents[idx]]

        elif mode == SchedulingMode.PARALLEL:
            return list(self._agents)

        elif mode == SchedulingMode.COLLABORATIVE:
            return list(self._agents)

        elif mode == SchedulingMode.COMPETITIVE:
            return list(self._agents)

        return [self._agents[0]]

    def close(self) -> None:
        """Clean up resources."""
        self._client.close()

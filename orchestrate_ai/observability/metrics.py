"""
Metrics Collector: Tracks reward curves, learning progress, and agent efficiency.
"""

from __future__ import annotations
import json
import csv
import os
from typing import Any, Dict, List, Optional


class MetricsCollector:
    """Collects and exports training metrics across episodes."""

    def __init__(self) -> None:
        self._episodes: List[Dict[str, Any]] = []

    def record_episode(
        self,
        episode_id: str,
        total_reward: float,
        steps: int,
        completed_tasks: int,
        total_tasks: int,
    ) -> None:
        self._episodes.append({
            "episode_id": episode_id,
            "total_reward": round(total_reward, 4),
            "steps": steps,
            "completed_tasks": completed_tasks,
            "total_tasks": total_tasks,
            "completion_ratio": round(completed_tasks / max(total_tasks, 1), 4),
        })

    @property
    def reward_curve(self) -> List[float]:
        return [e["total_reward"] for e in self._episodes]

    @property
    def completion_curve(self) -> List[float]:
        return [e["completion_ratio"] for e in self._episodes]

    @property
    def step_curve(self) -> List[int]:
        return [e["steps"] for e in self._episodes]

    def summary(self) -> Dict[str, Any]:
        if not self._episodes:
            return {"total_episodes": 0}
        rewards = self.reward_curve
        return {
            "total_episodes": len(self._episodes),
            "avg_reward": round(sum(rewards) / len(rewards), 4),
            "max_reward": round(max(rewards), 4),
            "min_reward": round(min(rewards), 4),
            "avg_steps": round(sum(self.step_curve) / len(self.step_curve), 1),
            "avg_completion": round(sum(self.completion_curve) / len(self.completion_curve), 4),
        }

    def export_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"episodes": self._episodes, "summary": self.summary()}, f, indent=2)

    def export_csv(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not self._episodes:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._episodes[0].keys())
            writer.writeheader()
            writer.writerows(self._episodes)

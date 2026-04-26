"""
Rubrics: Structured evaluation criteria for agent outputs.
Integrates with the OpenEnv Transform/Rubric pattern.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class OrchestrateRubric:
    """Evaluation rubric for multi-agent task completion."""

    name: str = "orchestrate-rubric"
    last_score: float = 0.0
    criteria: Dict[str, float] = field(default_factory=lambda: {
        "task_completion": 0.0,
        "output_quality": 0.0,
        "efficiency": 0.0,
        "collaboration": 0.0,
    })

    def evaluate(self, state: Dict[str, Any]) -> float:
        """Evaluate the current state against the rubric criteria."""
        completed = state.get("completed_tasks", 0)
        total = state.get("total_tasks", 1)
        steps = state.get("step_count", 0)
        max_steps = state.get("max_steps", 50)

        self.criteria["task_completion"] = completed / max(total, 1)
        self.criteria["efficiency"] = max(0, 1.0 - steps / max(max_steps, 1))
        self.criteria["output_quality"] = state.get("avg_quality", 0.7)
        self.criteria["collaboration"] = state.get("collaboration_score", 0.5)

        self.last_score = sum(self.criteria.values()) / len(self.criteria)
        return self.last_score

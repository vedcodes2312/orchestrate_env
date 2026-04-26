"""
Structured Logger for Orchestrate-AI.

Logs all environment interactions as structured JSON entries
for debugging, analysis, and reproducibility.
"""

from __future__ import annotations
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional
from orchestrate_ai.core.config import OrchestrateConfig
from orchestrate_env.models import OrchestrateAction, OrchestrateObservation


class OrchestrateLogger:
    """Structured JSON logger for all system interactions."""

    def __init__(self, config: Optional[OrchestrateConfig] = None) -> None:
        self._config = config or OrchestrateConfig()
        self._logger = logging.getLogger("orchestrate-ai")
        self._logger.setLevel(getattr(logging, self._config.log_level, logging.INFO))

        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)

        if self._config.log_to_file:
            os.makedirs(self._config.log_dir, exist_ok=True)
            fh = logging.FileHandler(
                os.path.join(self._config.log_dir, f"orchestrate_{datetime.now():%Y%m%d_%H%M%S}.log")
            )
            fh.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(fh)

    def log_reset(self, goal: str, obs: OrchestrateObservation) -> None:
        self._log("RESET", {"goal": goal, "tasks": len(obs.task_summaries)})

    def log_step(self, step: int, agent_id: str, action: OrchestrateAction, obs: OrchestrateObservation) -> None:
        self._log("STEP", {
            "step": step,
            "agent": agent_id,
            "action": action.action_type.value,
            "target": action.target_task_id,
            "reward": obs.reward,
            "completion": obs.completion_ratio,
            "done": obs.done,
        })

    def log_episode_summary(self, summary: Dict[str, Any]) -> None:
        self._log("EPISODE_DONE", summary)

    def _log(self, event: str, data: Dict[str, Any]) -> None:
        entry = {"timestamp": datetime.now().isoformat(), "event": event, **data}
        self._logger.info(json.dumps(entry, default=str))

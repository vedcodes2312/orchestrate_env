"""
OpenEnv Server Entry Point.

This is the standard server/app.py expected by `openenv validate`.
It re-exports the FastAPI app from the orchestrate_env package.
"""

from __future__ import annotations

import sys
import os

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uvicorn
from fastapi import FastAPI

from orchestrate_env.models import OrchestrateAction, OrchestrateObservation
from orchestrate_env.server.environment import OrchestrateEnvironment


def create_app() -> FastAPI:
    """Create the OpenEnv-compatible FastAPI application."""
    app = FastAPI(
        title="Orchestrate-AI Environment",
        description="Multi-Agent Task Orchestration RL Environment powered by OpenEnv",
        version="0.1.0",
    )

    env = OrchestrateEnvironment()

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    @app.get("/metadata")
    async def metadata():
        return env.get_metadata()

    @app.post("/reset")
    async def reset(goal: str = "Solve a complex multi-step problem", seed: int | None = None):
        return env.reset(seed=seed, goal=goal).model_dump()

    @app.post("/step")
    async def step(action: OrchestrateAction):
        return env.step(action).model_dump()

    @app.get("/state")
    async def state():
        return env.state.model_dump()

    @app.get("/schema")
    async def schema():
        return {
            "action": OrchestrateAction.model_json_schema(),
            "observation": OrchestrateObservation.model_json_schema(),
        }

    return app


app = create_app()


def main():
    """Entry point for `orchestrate-server` command."""
    uvicorn.run("server.app:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()

"""
FastAPI Server for the Orchestrate-AI Environment.

Wraps OrchestrateEnvironment as an HTTP service following OpenEnv patterns.
"""

from __future__ import annotations
import uvicorn
import gradio as gr
from fastapi import FastAPI
from orchestrate_env.models import OrchestrateAction, OrchestrateObservation
from orchestrate_env.server.environment import OrchestrateEnvironment
from orchestrate_ai.observability.ui import OrchestrateUI
ui_demo = OrchestrateUI().create_interface()


def create_orchestrate_app() -> FastAPI:
    app = FastAPI(title="Orchestrate-AI Environment", version="0.1.0")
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

    # Mount the Gradio UI at the root at the VERY end
    app = gr.mount_gradio_app(app, ui_demo, path="/")
    
    return app

app = create_orchestrate_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)

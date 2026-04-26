import gradio as gr
import torch
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orchestrate_ai.agents.llm_agent import LLMAgent, AgentRole
from orchestrate_ai.orchestrator.orchestrator import Orchestrator
from orchestrate_ai.core.config import OrchestrateConfig

# Initialize Configuration
config = OrchestrateConfig(max_steps=20)

def run_orchestration(goal, model_id, adapter_id, use_mock):
    if not goal:
        return "Please enter a goal.", None
    
    # Initialize Agents
    try:
        if use_mock:
            from orchestrate_ai.agents.mock_agent import MockPlannerAgent, MockExecutorAgent, MockValidatorAgent
            agents = [
                MockPlannerAgent("planner-demo"),
                MockExecutorAgent("executor-demo"),
                MockValidatorAgent("validator-demo"),
            ]
            mode = "Mock"
        else:
            agents = [
                LLMAgent("planner", AgentRole.PLANNER, model_id, adapter_id),
                LLMAgent("executor", AgentRole.EXECUTOR, model_id, adapter_id),
                LLMAgent("validator", AgentRole.VALIDATOR, model_id, adapter_id),
            ]
            mode = "LLM (Fine-tuned)"
        
        orchestrator = Orchestrator(agents=agents, config=config)
        
        summary = orchestrator.run_episode(goal=goal)
        
        # Format results for the UI
        result_text = (
            f"### Results ({mode} Mode) for: {goal}\n"
            f"- **Status**: {'✅ Success' if summary['completion_ratio'] == 1.0 else '⚠️ Incomplete'}\n"
            f"- **Final Reward**: {summary['total_reward']:+.4f}\n"
            f"- **Tasks Completed**: {summary['completed_tasks']}/{summary['total_tasks']}\n"
            f"- **Total Steps**: {summary['total_steps']}"
        )
        
        # In a real space, we would return a plot of the DAG here
        return result_text, None
    except Exception as e:
        return f"Error loading model: {str(e)}", None

# Build the Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 Orchestrate-AI: SLM Multi-Agent Coordination")
    gr.Markdown("### Test our fine-tuned Phi-2 model's ability to orchestrate complex tasks.")
    
    with gr.Row():
        with gr.Column():
            goal_input = gr.Textbox(label="Goal", placeholder="e.g., Build a sentiment analysis pipeline", lines=2)
            use_mock = gr.Checkbox(label="🚀 Use Demo Mode (Mock Agents)", value=True)
            with gr.Accordion("Advanced: LLM Settings", open=False):
                model_input = gr.Textbox(label="Base Model", value="microsoft/phi-2")
                adapter_input = gr.Textbox(label="LoRA Adapter", placeholder="e.g., developerved2312/orchestrate-phi2-final")
            run_btn = gr.Button("🚀 Run Orchestration", variant="primary")
            
        with gr.Column():
            output_text = gr.Markdown(label="Execution Summary")
            # Placeholder for DAG visualization
            gr.Image(label="Task Graph (DAG) Visualization", interactive=False)

    run_btn.click(
        fn=run_orchestration,
        inputs=[goal_input, model_input, adapter_input, use_mock],
        outputs=[output_text]
    )

if __name__ == "__main__":
    demo.launch()

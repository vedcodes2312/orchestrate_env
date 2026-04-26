"""
Gradio UI for Orchestrate-AI.

Provides an interactive web interface to view model statistics,
training progress, and run live multi-agent simulations.
"""

from __future__ import annotations
import os
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr
from typing import Dict, List, Any

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from orchestrate_ai.training.model_registry import MODEL_REGISTRY, get_scaling_plan
from orchestrate_ai.core.config import OrchestrateConfig, ModelTier
from orchestrate_ai.agents.mock_agent import MockPlannerAgent, MockExecutorAgent, MockValidatorAgent
from orchestrate_ai.orchestrator.orchestrator import Orchestrator
from orchestrate_ai.training.hf_integration import HFIntegration


class OrchestrateUI:
    """Gradio-based UI for monitoring and interacting with Orchestrate-AI."""

    def __init__(self):
        self.config = OrchestrateConfig()
        self.agents = [
            MockPlannerAgent(agent_id="planner-ui"),
            MockExecutorAgent(agent_id="executor-ui"),
            MockValidatorAgent(agent_id="validator-ui"),
        ]
        self.orchestrator = Orchestrator(agents=self.agents, config=self.config)
        self.hf = HFIntegration()

    def get_model_stats(self) -> pd.DataFrame:
        """Fetch model registry data as a DataFrame."""
        data = []
        for tier, spec in MODEL_REGISTRY.items():
            data.append({
                "Tier": tier.value.upper(),
                "Model Name": spec.name,
                "Parameters": spec.parameters,
                "HuggingFace ID": spec.hf_id or "N/A",
                "Notes": spec.notes
            })
        return pd.DataFrame(data)

    def run_simulation(self, goal: str, steps: int) -> tuple[str, Any, Any]:
        """Run a single episode and return results for the UI."""
        self.config.max_steps = steps
        summary = self.orchestrator.run_episode(goal=goal)
        
        # Format results
        result_text = f"""
        ### Episode Summary
        - **Status**: {'✅ Success' if summary['completion_ratio'] == 1.0 else '⏳ Incomplete'}
        - **Total Reward**: {summary['total_reward']:+.4f}
        - **Steps Taken**: {summary['total_steps']}
        - **Tasks Completed**: {summary['completed_tasks']}/{summary['total_tasks']}
        """
        
        # Task Graph DataFrame
        state = self.orchestrator._client.state
        tasks_data = []
        for tid, task in state.task_graph['tasks'].items():
            tasks_data.append({
                "ID": tid,
                "Description": task['description'],
                "Status": task['status'],
                "Agent": task['assigned_agent'] or "None"
            })
        tasks_df = pd.DataFrame(tasks_data)
        
        # Reward Plot (Matplotlib)
        metrics = self.orchestrator.metrics
        rewards = metrics.reward_curve
        if not rewards:
            rewards = [summary['total_reward']]
        
        plt.rcParams['figure.facecolor'] = '#1f2937' # Dark background
        plt.rcParams['axes.facecolor'] = '#111827'
        plt.rcParams['text.color'] = 'white'
        plt.rcParams['axes.labelcolor'] = 'white'
        plt.rcParams['xtick.color'] = 'white'
        plt.rcParams['ytick.color'] = 'white'
        plt.rcParams['axes.edgecolor'] = '#4b5563'

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(range(1, len(rewards) + 1), rewards, color='#3b82f6', linewidth=2, marker='o', markersize=4)
        ax.set_title("Reward Trajectory", fontsize=12, fontweight='bold', pad=15)
        ax.set_xlabel("Episode Step", fontsize=10)
        ax.set_ylabel("Reward", fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.3, color='#4b5563')
        plt.tight_layout()
        
        return result_text, tasks_df, fig, self.generate_dag_plot()

    def parse_training_metrics(self) -> tuple[Any, Any]:
        """Parse training_metrics.json and generate plots."""
        import json
        import pandas as pd
        import matplotlib.pyplot as plt
        import os

        metrics_path = os.path.join("logs", "training_metrics.json")
        if not os.path.exists(metrics_path):
            fig_l, ax_l = plt.subplots()
            ax_l.text(0.5, 0.5, "No training logs found", ha='center', va='center')
            return fig_l, fig_l

        with open(metrics_path, 'r') as f:
            data = json.load(f)
        
        df = pd.DataFrame(data)
        
        # Loss Plot
        plt.rcParams['figure.facecolor'] = '#1f2937'
        fig_l, ax_l = plt.subplots(figsize=(8, 4))
        ax_l.plot(df['step'], df['loss'], color='#ef4444', linewidth=2)
        ax_l.set_title("Training Loss", color='white')
        ax_l.set_xlabel("Steps", color='white')
        ax_l.set_ylabel("Loss", color='white')
        ax_l.tick_params(colors='white')
        ax_l.grid(True, alpha=0.2)
        plt.tight_layout()

        # Accuracy Plot
        fig_a, ax_a = plt.subplots(figsize=(8, 4))
        if 'mean_token_accuracy' in df.columns:
            ax_a.plot(df['step'], df['mean_token_accuracy'], color='#10b981', linewidth=2)
            ax_a.set_title("Mean Token Accuracy", color='white')
        else:
            ax_a.text(0.5, 0.5, "Accuracy data missing", ha='center', va='center', color='white')
        
        ax_a.set_xlabel("Steps", color='white')
        ax_a.set_ylabel("Accuracy", color='white')
        ax_a.tick_params(colors='white')
        ax_a.grid(True, alpha=0.2)
        plt.tight_layout()

        return fig_l, fig_a

    def generate_dag_plot(self) -> Any:
        """Generate a NetworkX DAG visualization of the task graph."""
        import networkx as nx
        state = self.orchestrator._client.state
        tasks = state.task_graph['tasks']
        
        G = nx.DiGraph()
        node_colors = []
        node_labels = {}
        
        for tid, task in tasks.items():
            G.add_node(tid)
            for dep in task['dependencies']:
                G.add_edge(dep, tid)
            
            # Label: ID + status
            node_labels[tid] = f"{tid}\n({task['status']})"
            
            # Color logic
            if task['status'] == 'completed':
                color = '#10b981' # Green
            elif task['status'] == 'in_progress':
                color = '#f59e0b' # Amber
            elif task.get('hallucination_detected', False):
                color = '#ef4444' # Red (Hallucination)
            else:
                color = '#3b82f6' # Blue (Pending)
            
            node_colors.append(color)

        plt.rcParams['figure.facecolor'] = '#1f2937'
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if not tasks:
            ax.text(0.5, 0.5, "No tasks to display", ha='center', va='center', color='white')
            return fig

        pos = nx.spring_layout(G, seed=42)
        nx.draw(
            G, pos, ax=ax,
            labels=node_labels,
            with_labels=True,
            node_color=node_colors,
            node_size=2000,
            font_size=8,
            font_color='white',
            font_weight='bold',
            edge_color='#4b5563',
            arrowsize=20,
            width=2
        )
        
        ax.set_title("Task Dependency Graph (DAG)", fontsize=12, fontweight='bold', color='white', pad=20)
        plt.tight_layout()
        return fig

    def launch_hf_job(self, repo_id: str, model_tier: str, episodes: int) -> str:
        """Trigger a training job on HF Jobs from the UI."""
        from orchestrate_ai.training.model_registry import MODEL_REGISTRY, ModelTier
        
        if not repo_id or not repo_id.strip():
            return "❌ Please enter a valid HF Dataset Repo ID (e.g. username/orchestrate-data)"

        # 1. Run simulation to gather data
        for i in range(int(episodes)):
            self.orchestrator.run_episode(goal=f"UI Training Goal {i}", seed=i)
        
        trajectories = self.orchestrator._trajectories
        dataset = self.hf.trajectories_to_hf_dataset(trajectories)
        
        # 2. Upload
        try:
            self.hf.upload_dataset(dataset, repo_id)
        except Exception as e:
            return f"❌ Upload failed: {str(e)}.\n\nPlease run `huggingface-cli login` first."
        
        # 3. Show the correct HF Jobs command
        tier = ModelTier(model_tier.lower())
        model_spec = MODEL_REGISTRY[tier]
        
        cmd = (
            f"hf jobs uv run \\\n"
            f"  --flavor l4x1 \\\n"
            f"  --secrets HF_TOKEN \\\n"
            f"  --timeout 2h \\\n"
            f"  scripts/sft_train.py \\\n"
            f"  --model_name {model_spec.hf_id} \\\n"
            f"  --dataset_name {repo_id} \\\n"
            f"  --output_dir {repo_id}-lora \\\n"
            f"  --push_to_hub"
        )
        
        return f"🚀 Data uploaded for **{model_spec.name}**!\n\n**Run this in your terminal to launch the HF Job:**\n```\n{cmd}\n```\n\n💰 Estimated cost: ~$1.20 on l4x1"

    def test_prompt(self, role: str, goal: str, task: str) -> str:
        """Test a specific prompt against an agent role."""
        from orchestrate_ai.agents.base_agent import AgentRole
        from orchestrate_env.models import OrchestrateObservation, TaskSummary
        
        # 1. Mock an observation
        obs = OrchestrateObservation(
            goal=goal,
            task_summaries=[TaskSummary(id="task-01", description=task, status="pending")],
            ready_task_ids=["task-01"],
            current_task_id="task-01",
            available_actions=["plan", "execute", "validate", "delegate", "submit", "skip"],
            reward=0.0,
            step_count=1,
            completion_ratio=0.0,
            message="Testing prompt..."
        )
        
        # 2. Find the agent for the role
        try:
            target_role = AgentRole(role.lower())
        except ValueError:
            target_role = AgentRole.PLANNER

        agent = next((a for a in self.agents if a.role == target_role), self.agents[0])
        
        # 3. Get decision
        action = agent.decide(obs)
        
        # 4. Format output
        return f"""
### 📥 Model Input
- **Role**: `{role.upper()}`
- **Goal**: {goal}
- **Task/Context**: {task}

### 📤 Agent Decision
- **Action**: `{action.action_type.value.upper()}`
- **Target**: `{action.target_task_id}`
- **Reasoning**: {action.reasoning if action.reasoning else "N/A"}
"""

    def create_interface(self) -> gr.Blocks:
        """Create and return the Gradio interface object."""
        with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"), title="Orchestrate-AI Dashboard") as demo:
            gr.Markdown("# [Orchestrate-AI Control Center]")
            gr.Markdown("Multi-Agent Reinforcement Learning System Management")
            
            with gr.Tabs():
                # Tab 1: Model Registry & Scaling
                with gr.TabItem("Model Registry"):
                    gr.Markdown("### [Model Scaling Tiers]")
                    model_df = self.get_model_stats()
                    gr.DataFrame(model_df, interactive=False)
                    
                    gr.Markdown("### [Scaling Strategy]")
                    gr.Markdown("""
                    The system follows a progressive scaling plan to balance cost and performance:
                    1. **TINY**: Local rule-based/TinyLlama for rapid logic debugging.
                    2. **SMALL**: Phi-2 for initial task decomposition testing.
                    3. **MEDIUM**: Mistral 7B for robust multi-agent coordination.
                    4. **LARGE**: LLaMA 2 7B+ for production-grade task execution.
                    """)

                # Tab 2: Live Simulation
                with gr.TabItem("Live Simulation"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            goal_input = gr.Textbox(
                                label="User Goal", 
                                placeholder="e.g., Build a data pipeline...",
                                value="Create a research report on the future of agentic AI"
                            )
                            step_slider = gr.Slider(minimum=5, maximum=100, value=30, step=5, label="Max Steps")
                            run_btn = gr.Button("Run Episode", variant="primary")
                        
                        with gr.Column(scale=2):
                            summary_output = gr.Markdown("Results will appear here...")
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### [Task Graph Status]")
                            tasks_output = gr.DataFrame()
                        with gr.Column():
                            gr.Markdown("### [Reward Trajectory]")
                            reward_plot = gr.Plot()
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### [Dynamic Task Graph (DAG)]")
                            gr.Markdown("Visualizes task dependencies. <span style='color: #ef4444'>Red nodes</span> indicate hallucination/rejection history.")
                            dag_plot = gr.Plot()

                # Tab 3: System Config
                with gr.TabItem("Configuration"):
                    with gr.Row():
                        gr.JSON(value=self.config.__dict__, label="Current System Config")
                        gr.Markdown("""
                        ### Environment Parameters
                        - **Max Steps**: 50
                        - **Reward Weights**: 0.4 Correctness, 0.2 Efficiency
                        - **Agents**: Planner, Executor, Validator
                        """)

                # Tab 4: HF Managed Training
                with gr.TabItem("HF Managed Training"):
                    gr.Markdown("### [Use Hugging Face Credits]")
                    gr.Markdown("This will simulate interactions, upload a dataset, and trigger a managed HF Compute job.")
                    
                    with gr.Row():
                        hf_repo = gr.Textbox(label="HF Dataset Repo", placeholder="username/repo-name")
                        hf_tier = gr.Dropdown(choices=["tiny", "small", "medium", "large"], value="tiny", label="Target Model Tier")
                        hf_episodes = gr.Number(value=10, label="Simulation Episodes")
                    
                    hf_btn = gr.Button("Launch Managed Training Job", variant="primary")
                    hf_output = gr.Markdown("Status will appear here...")

                # Tab 5: Training Analytics
                with gr.TabItem("Training Analytics"):
                    gr.Markdown("### [Fine-tuning Progress]")
                    gr.Markdown("Visualizing the learning curve of the Small Language Model (Phi-2) during the orchestration tuning phase.")
                    
                    with gr.Row():
                        loss_plot = gr.Plot(label="Loss Curve")
                        acc_plot = gr.Plot(label="Token Accuracy")
                    
                    refresh_train_btn = gr.Button("Refresh Metrics")

                # Tab 6: Prompt Playground
                with gr.TabItem("Prompt Playground"):
                    gr.Markdown("### [Agent Logic Testing]")
                    gr.Markdown("Test how specific agent roles respond to different goals and tasks.")
                    
                    with gr.Row():
                        with gr.Column(scale=1):
                            test_role = gr.Dropdown(choices=["planner", "executor", "validator"], value="planner", label="Agent Role")
                            test_goal = gr.Textbox(label="System Goal", value="Build a secure web application")
                            test_task = gr.Textbox(label="Specific Task/Context", placeholder="e.g., Implement OAuth2 authentication")
                            test_btn = gr.Button("Test Prompt", variant="primary")
                        
                        with gr.Column(scale=2):
                            test_output = gr.Markdown("Decision results will appear here...")

            test_btn.click(
                fn=self.test_prompt,
                inputs=[test_role, test_goal, test_task],
                outputs=[test_output]
            )

            hf_btn.click(
                fn=self.launch_hf_job,
                inputs=[hf_repo, hf_tier, hf_episodes],
                outputs=[hf_output]
            )

            run_btn.click(
                fn=self.run_simulation,
                inputs=[goal_input, step_slider],
                outputs=[summary_output, tasks_output, reward_plot, dag_plot]
            )

            refresh_train_btn.click(
                fn=self.parse_training_metrics,
                inputs=[],
                outputs=[loss_plot, acc_plot]
            )

        return demo

    def launch(self):
        """Launch the Gradio interface locally."""
        demo = self.create_interface()
        demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    ui = OrchestrateUI()
    ui.launch()

"""
Hugging Face Training Pipeline: Simulation -> Dataset -> Hub -> Job.

This script runs a high-volume simulation to collect trajectories,
uploads them as a dataset to Hugging Face, and prepares the
remote training job script.
"""

import os
import sys
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrate_ai.agents.mock_agent import MockPlannerAgent, MockExecutorAgent, MockValidatorAgent
from orchestrate_ai.core.config import OrchestrateConfig
from orchestrate_ai.orchestrator.orchestrator import Orchestrator
from orchestrate_ai.training.hf_integration import HFIntegration


def main():
    parser = argparse.ArgumentParser(description="Orchestrate-AI HF Training Pipeline")
    parser.add_argument("--repo-id", type=str, required=True, help="HF Dataset Repo ID (e.g. username/orchestrate-data)")
    parser.add_argument("--model-tier", type=str, default="tiny", help="Model tier to target (tiny, small, medium, large)")
    parser.add_argument("--episodes", type=int, default=50, help="Number of simulation episodes to collect")
    args = parser.parse_args()

    # 1. Initialization
    config = OrchestrateConfig()
    agents = [
        MockPlannerAgent(agent_id="planner-sim"),
        MockExecutorAgent(agent_id="executor-sim"),
        MockValidatorAgent(agent_id="validator-sim"),
    ]
    orchestrator = Orchestrator(agents=agents, config=config)
    hf = HFIntegration()

    print(f"🎬 Starting simulation to collect {args.episodes} episodes...")
    
    # 2. Collect Trajectories
    all_trajectories = []
    for i in range(args.episodes):
        goal = f"Goal scenario #{i}: Design a complex workflow for task {i}"
        summary = orchestrator.run_episode(goal=goal, seed=i)
        # Extract trajectory from orchestrator's history
        state = orchestrator._client.state
        # We need to map the internal state back to a format HFIntegration expects
        # For simplicity, we'll use the collector's history
        # (Assuming orchestrator stores full episode data in self._trajectories)
        pass

    # Note: Orchestrator stores trajectories in self._trajectories
    trajectories = orchestrator._trajectories

    # 3. Convert to HF Dataset
    print(f"📦 Converting {len(trajectories)} trajectories to HF Dataset...")
    dataset = hf.trajectories_to_hf_dataset(trajectories)

    # 4. Upload to Hub
    try:
        hf.upload_dataset(dataset, args.repo_id)
    except Exception as e:
        print(f"❌ Upload failed: {e}")
        print("💡 Did you run 'huggingface-cli login'?")
        return

    # 5. Prepare Remote Job Script
    from orchestrate_ai.training.model_registry import MODEL_REGISTRY, ModelTier
    tier = ModelTier(args.model_tier)
    model_spec = MODEL_REGISTRY[tier]
    
    hf.prepare_hf_job_script(
        model_id=model_spec.hf_id,
        dataset_id=args.repo_id
    )

    print("\n--- NEXT STEPS ---")
    print(f"1. Your data is now at: https://huggingface.co/datasets/{args.repo_id}")
    print("2. A training script has been generated at: scripts/hf_train_job.py")
    print("3. To run a remote Hugging Face Job, you can use the HF AutoTrain CLI or a custom worker:")
    print(f"   autotrain llm --train --model {model_spec.hf_id} --data-path {args.repo_id} --project-name orchestrate-finetune")


if __name__ == "__main__":
    main()

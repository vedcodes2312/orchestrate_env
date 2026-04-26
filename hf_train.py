"""
Orchestrate-AI: HF Jobs Training Pipeline.

Complete pipeline:
  1. Simulates multi-agent episodes to generate expert trajectories
  2. Converts and uploads dataset to Hugging Face Hub
  3. Launches a LoRA fine-tuning job on HF GPU via `hf jobs uv run`

Usage:
  python hf_train.py --repo your-username/orchestrate-data --episodes 20

Docs: https://huggingface.co/docs/huggingface_hub/guides/jobs
      https://huggingface.co/docs/trl/main/en/jobs_training
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orchestrate_ai.orchestrator.orchestrator import Orchestrator
from orchestrate_ai.training.hf_integration import HFIntegration
from orchestrate_ai.core.config import OrchestrateConfig
from orchestrate_ai.agents.mock_agent import MockPlannerAgent, MockExecutorAgent, MockValidatorAgent


def main():
    parser = argparse.ArgumentParser(description="Orchestrate-AI HF Jobs Pipeline")
    parser.add_argument("--repo", type=str, required=True, help="HF Dataset Repo (e.g. username/orchestrate-data)")
    parser.add_argument("--episodes", type=int, default=200, help="Number of simulation episodes")
    parser.add_argument("--model", type=str, default="microsoft/phi-2", help="Base model to fine-tune")
    parser.add_argument("--flavor", type=str, default="l4x1", help="HF Jobs hardware flavor")
    parser.add_argument("--output", type=str, default=None, help="Output model name on Hub")
    args = parser.parse_args()

    output_name = args.output or f"{args.repo}-lora"

    # ── Phase 1: Simulate & Collect Expert Data ─────────────────────
    config = OrchestrateConfig()
    orchestrator = Orchestrator(agents=[
        MockPlannerAgent("planner-gen"),
        MockExecutorAgent("executor-gen"),
        MockValidatorAgent("validator-gen"),
    ], config=config)

    # Diverse goals for better generalization
    goals = [
        "Develop a production-ready CI/CD pipeline",
        "Conduct a comprehensive cybersecurity audit",
        "Design a multi-region cloud architecture",
        "Automate the customer onboarding workflow",
        "Analyze market trends for a new AI product",
        "Optimize a large-scale database schema",
        "Create a technical documentation suite",
        "Perform a deep-dive performance bottleneck analysis",
        "Build a distributed web crawler system",
        "Setup an automated incident response system"
    ]

    print(f"🎬 Phase 1: Generating expert data ({args.episodes} episodes)...")
    import random
    for i in range(args.episodes):
        # Pick a random base goal and add variation
        base_goal = random.choice(goals)
        variant_goal = f"{base_goal} (Iteration {i//len(goals)})"
        orchestrator.run_episode(goal=variant_goal, seed=i)
    print(f"   ✅ Collected {len(orchestrator._trajectories)} trajectories")

    # ── Phase 2: Convert & Upload to HF Hub ─────────────────────────
    print(f"\n📦 Phase 2: Uploading dataset to {args.repo}...")
    hf = HFIntegration()
    dataset = hf.trajectories_to_hf_dataset(orchestrator._trajectories)
    hf.upload_dataset(dataset, args.repo)
    print(f"   ✅ Dataset uploaded: https://huggingface.co/datasets/{args.repo}")

    # ── Phase 3: Launch HF Job ──────────────────────────────────────
    print(f"\n🚀 Phase 3: Launch training on HF Jobs")
    print(f"   Hardware: {args.flavor} (${_cost(args.flavor)}/hr)")
    print(f"   Model:    {args.model}")
    print(f"   Output:   {output_name}")
    print()
    print("=" * 70)
    print("  Run this command to start training using your $30 HF credits:")
    print("=" * 70)
    print()
    print(f"hf jobs uv run \\")
    print(f"  --flavor {args.flavor} \\")
    print(f"  --secrets HF_TOKEN \\")
    print(f"  --timeout 2h \\")
    print(f"  scripts/sft_train.py \\")
    print(f"  --model_name {args.model} \\")
    print(f"  --dataset_name {args.repo} \\")
    print(f"  --output_dir {output_name} \\")
    print(f"  --push_to_hub")
    print()
    print("=" * 70)
    print()
    print("📊 After the job starts, monitor it with:")
    print("   hf jobs logs <JOB_ID>")
    print()
    print(f"💰 Estimated cost: ~${_estimate(args.flavor)} for 3-epoch LoRA fine-tune")
    print(f"   Remaining budget: ~${30 - _estimate(args.flavor):.2f}")


def _cost(flavor: str) -> str:
    """Return hourly cost for a hardware flavor."""
    costs = {
        "t4-small": "0.40", "t4-medium": "0.60",
        "l4x1": "0.80", "l4x4": "3.80",
        "a10g-small": "1.00", "a10g-large": "1.50",
        "a100-large": "2.50",
    }
    return costs.get(flavor, "?.??")


def _estimate(flavor: str) -> float:
    """Estimate total job cost (assumes ~1.5 hours for LoRA SFT)."""
    hourly = {"t4-small": 0.40, "t4-medium": 0.60, "l4x1": 0.80,
              "l4x4": 3.80, "a10g-small": 1.00, "a10g-large": 1.50,
              "a100-large": 2.50}
    return round(hourly.get(flavor, 1.0) * 1.5, 2)


if __name__ == "__main__":
    main()

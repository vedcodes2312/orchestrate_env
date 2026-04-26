"""
Training Script for Orchestrate-AI.

Runs the RL training loop across multiple episodes.
Usage: python training.py --episodes 100
"""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orchestrate_ai.agents.llm_agent import LLMAgent
from orchestrate_ai.agents.base_agent import AgentRole
from orchestrate_ai.core.config import OrchestrateConfig
from orchestrate_ai.orchestrator.orchestrator import Orchestrator
from orchestrate_ai.training.trainer import Trainer
from orchestrate_ai.training.hf_integration import HFIntegration

def main():
    parser = argparse.ArgumentParser(description="Orchestrate-AI Training")
    parser.add_argument("--episodes", type=int, default=50, help="Number of episodes to train")
    parser.add_argument("--goal", type=str, default="Improve multi-agent collaboration", help="The training goal")
    parser.add_argument("--model", type=str, default="microsoft/phi-2", help="Base model to use")
    parser.add_argument("--adapter", type=str, default=None, help="Path to LoRA adapter")
    parser.add_argument("--save_data", action="store_true", help="Save high-reward trajectories for fine-tuning")
    args = parser.parse_args()

    # Initialization with real LLM agents
    config = OrchestrateConfig()
    agents = [
        LLMAgent("planner", AgentRole.PLANNER, args.model, args.adapter),
        LLMAgent("executor", AgentRole.EXECUTOR, args.model, args.adapter),
        LLMAgent("validator", AgentRole.VALIDATOR, args.model, args.adapter),
    ]
    orchestrator = Orchestrator(agents=agents, config=config)
    trainer = Trainer(orchestrator=orchestrator, config=config)

    print(f"🏋️ Starting Training Loop: {args.episodes} episodes")
    results = trainer.train(goal=args.goal, num_episodes=args.episodes)
    
    print("-" * 40)
    print("✅ Training Interaction Complete")
    print(f"📊 Avg Reward: {results['avg_reward']:+.4f}")
    print(f"📈 Avg Completion: {results['avg_completion']:.0%}")
    print("-" * 40)

    if args.save_data:
        print(f"📦 Saving high-reward trajectories...")
        hf = HFIntegration()
        # Filter for "winning" trajectories (reward > average)
        threshold = results['avg_reward']
        expert_trajs = [t for t in orchestrator._trajectories if t.get('total_reward', 0) > threshold]
        
        if expert_trajs:
            dataset = hf.trajectories_to_hf_dataset(expert_trajs)
            local_path = "output/env_expert_data"
            dataset.save_to_disk(local_path)
            print(f"   ✅ Saved {len(expert_trajs)} expert trajectories to {local_path}")
        else:
            print("   ⚠️ No trajectories exceeded the reward threshold.")

if __name__ == "__main__":
    main()

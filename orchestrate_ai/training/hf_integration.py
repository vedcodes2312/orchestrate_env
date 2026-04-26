"""
Hugging Face Integration for Orchestrate-AI.

Provides tools to convert OpenEnv trajectories into Hugging Face Datasets,
upload them to the Hub, and prepare scripts for Hugging Face Compute Jobs.
"""

from __future__ import annotations
import os
import json
from typing import List, Dict, Any, Optional
from datasets import Dataset
from huggingface_hub import HfApi, create_repo, create_branch


class HFIntegration:
    """Handles data conversion and Hub interaction for remote training."""

    def __init__(self, token: Optional[str] = None):
        self.api = HfApi(token=token or os.getenv("HF_TOKEN"))

    def trajectories_to_hf_dataset(self, trajectories: List[Dict[str, Any]]) -> Dataset:
        """
        Convert raw RL trajectories into a Hugging Face Dataset
        with a `text` column formatted for TRL SFTTrainer.

        Each sample is a complete prompt+completion string.
        Also stores reward/scores metadata for graph plotting.
        """
        formatted_data = []

        for ep in trajectories:
            episode_id = ep.get("episode_id", "unknown")
            goal = ep.get("goal", "Solve a task")
            for trans in ep.get("trajectory", []):
                action_type = trans.get("action_type", "skip")
                target = trans.get("target_task_id", "general")
                reward = trans.get("reward", 0.0)
                completion = trans.get("completion", 0.0)
                agent_id = trans.get("agent_id", "agent")
                step = trans.get("step", 0)

                # Build a single `text` field (prompt + completion)
                text = (
                    f"### Instruction\n"
                    f"You are an AI agent ({agent_id}) in a multi-agent orchestration system.\n"
                    f"Goal: {goal}\n"
                    f"Current completion: {completion:.0%}\n"
                    f"Your role: decide the next action.\n\n"
                    f"### Response\n"
                    f"Action: {action_type}\n"
                    f"Target: {target}\n"
                    f"Reasoning: Agent {agent_id} selected {action_type} on {target} "
                    f"at step {step} with {completion:.0%} completion."
                )

                sample = {
                    "text": text,
                    # Metadata for visualization / filtering
                    "reward": round(reward, 4),
                    "completion_ratio": round(completion, 4),
                    "action_type": action_type,
                    "agent_id": agent_id,
                    "step": step,
                    "episode_id": episode_id,
                }
                formatted_data.append(sample)

        return Dataset.from_list(formatted_data)

    def upload_dataset(self, dataset: Dataset, repo_id: str, private: bool = True):
        """Upload a formatted dataset to the Hugging Face Hub."""
        print(f"🚀 Uploading dataset to {repo_id}...")
        dataset.push_to_hub(repo_id, private=private)
        print("✅ Upload complete.")

    def prepare_hf_job_script(self, model_id: str, dataset_id: str, output_dir: str = "output"):
        """
        Generate a PEFT/LoRA training script optimized for HF Compute/Accelerate.
        """
        script_content = f"""
import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 1. Load Data
dataset = load_dataset("{dataset_id}")

# 2. Load Model with 4-bit Quantization (QLoRA)
model_id = "{model_id}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

# 3. Apply LoRA (Parameter Efficient Fine-Tuning)
model = prepare_model_for_kbit_training(model)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 4. Training Args
args = TrainingArguments(
    output_dir="{output_dir}",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    save_steps=100,
    logging_steps=10,
    fp16=True,
    push_to_hub=True,
    hub_model_id="{model_id.split('/')[-1]}-orchestrate-lora",
)

# 5. Train
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    tokenizer=tokenizer,
)

trainer.train()
trainer.push_to_hub()
"""
        with open("scripts/hf_train_job.py", "w") as f:
            f.write(script_content.strip())
        print("✅ PEFT/LoRA Training Job script created at scripts/hf_train_job.py")

    def run_hf_job(
        self,
        script_path: str = "scripts/sft_train.py",
        model_id: str = "microsoft/phi-2",
        dataset_id: str = "",
        output_name: str = "orchestrate-lora",
        flavor: str = "l4x1",
    ) -> Any:
        """
        Launch a training job on HF infrastructure using HF Jobs.

        Uses `run_uv_job()` from huggingface_hub — the official API
        for running UV scripts on HF GPUs with credits.
        Docs: https://huggingface.co/docs/huggingface_hub/guides/jobs
        """
        from huggingface_hub import run_uv_job
        import os

        print(f"📡 Launching HF Job on {flavor} for {model_id}...")

        job = run_uv_job(
            script_path,
            script_args=[
                "--model_name", model_id,
                "--dataset_name", dataset_id,
                "--output_dir", output_name,
                "--push_to_hub",
            ],
            dependencies=["trl", "peft", "datasets", "bitsandbytes", "accelerate"],
            flavor=flavor,
            secrets={"HF_TOKEN": os.getenv("HF_TOKEN", "")},
            timeout="2h",
        )

        print(f"✅ Job launched!")
        print(f"   Job ID:  {job.id}")
        print(f"   URL:     {job.url}")
        print(f"   Monitor: hf jobs logs {job.id}")
        return job


if __name__ == "__main__":
    # Example usage (local test)
    hf = HFIntegration()
    # Mock trajectories
    mock_trajs = [{"goal": "test", "trajectory": [{"reward": 1.0, "reasoning": "test"}]}]
    ds = hf.trajectories_to_hf_dataset(mock_trajs)
    print(f"Created dataset with {len(ds)} samples.")

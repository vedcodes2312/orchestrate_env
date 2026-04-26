# /// script
# dependencies = [
#     "trl",
#     "peft",
#     "datasets",
#     "bitsandbytes",
#     "accelerate",
#     "huggingface_hub",
# ]
# ///
"""
Orchestrate-AI SFT LoRA Training Script (UV-compatible for HF Jobs).

Logs comprehensive metrics for visualization:
  - Training loss curve
  - Learning rate schedule
  - Gradient norms
  - LoRA trainable parameter stats
  - Per-epoch eval metrics

Usage (HF Jobs):
  hf jobs uv run --flavor l4x1 --secrets HF_TOKEN --timeout 2h \
    scripts/sft_train.py \
    --model_name microsoft/phi-2 \
    --dataset_name username/orchestrate-data \
    --output_dir username/orchestrate-phi2-lora \
    --push_to_hub
"""

import argparse
import json
import os
import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from transformers import TrainerCallback


class MetricsLogger(TrainerCallback):
    """Callback that captures all training metrics for later plotting."""

    def __init__(self):
        self.logs = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            entry = {
                "step": state.global_step,
                "epoch": round(state.epoch, 2) if state.epoch else 0,
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in logs.items()},
            }
            self.logs.append(entry)
            # Print for HF Jobs log streaming
            print(json.dumps(entry))

    def on_train_end(self, args, state, control, **kwargs):
        # Save metrics as JSON artifact
        metrics_path = os.path.join(args.output_dir, "training_metrics.json")
        os.makedirs(args.output_dir, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(self.logs, f, indent=2)
        print(f"📊 Saved {len(self.logs)} metric entries to {metrics_path}")

        # Print summary for graph plotting
        losses = [e["loss"] for e in self.logs if "loss" in e]
        if losses:
            print(f"\n{'='*50}")
            print(f"📈 TRAINING SUMMARY (for visualization)")
            print(f"{'='*50}")
            print(f"  Initial Loss:  {losses[0]:.4f}")
            print(f"  Final Loss:    {losses[-1]:.4f}")
            print(f"  Best Loss:     {min(losses):.4f}")
            print(f"  Total Steps:   {state.global_step}")
            print(f"  Total Epochs:  {state.num_train_epochs}")
            print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description="Orchestrate-AI SFT LoRA Trainer")
    parser.add_argument("--model_name", type=str, default="microsoft/phi-2")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="orchestrate-lora-output")
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    args = parser.parse_args()

    # 1. Load dataset
    print(f"📦 Loading dataset: {args.dataset_name}")
    dataset = load_dataset(args.dataset_name, split="train")
    print(f"   Samples: {len(dataset)}")

    # 2. LoRA config (Parameter Efficient)
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 3. SFT Training config with comprehensive logging
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=4,
        fp16=torch.cuda.is_available(),
        logging_steps=5,          # Log every 5 steps for smooth curves
        logging_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        warmup_ratio=0.1,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        push_to_hub=args.push_to_hub,
        hub_model_id=args.output_dir if args.push_to_hub else None,
        report_to="none",         # We use our own MetricsLogger
    )

    # 4. Train with TRL SFTTrainer + LoRA + MetricsLogger
    metrics_logger = MetricsLogger()

    trainer = SFTTrainer(
        model=args.model_name,
        train_dataset=dataset,
        args=training_args,
        peft_config=peft_config,
        callbacks=[metrics_logger],
    )

    # Print trainable params
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    print(f"🧠 Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    trainer.train()

    if args.push_to_hub:
        trainer.push_to_hub()
        print(f"✅ Model pushed to hub: {args.output_dir}")

        # Also push metrics
        from huggingface_hub import HfApi
        api = HfApi()
        metrics_path = os.path.join(args.output_dir, "training_metrics.json")
        if os.path.exists(metrics_path):
            api.upload_file(
                path_or_fileobj=metrics_path,
                path_in_repo="training_metrics.json",
                repo_id=args.output_dir,
            )
            print("📊 Training metrics uploaded to Hub")
    else:
        print(f"✅ Model saved locally: {args.output_dir}")


if __name__ == "__main__":
    main()

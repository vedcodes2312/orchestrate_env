
# =============================================================================
# CELL 1 — Title & Overview (Markdown)
# =============================================================================
# # Orchestrate-AI Env — GRPO Training Notebook
#
# **OpenEnv Hackathon** | [HF Space](https://huggingface.co/spaces/developerved2312/orchestrate_env)
#
# Train a multi-agent orchestration LLM using **GRPO** (Group Relative Policy Optimization).
# The model learns to decompose goals, delegate tasks, and validate outputs inside a
# live multi-agent environment — without ever seeing labelled data.
#
# | Component | Detail |
# |-----------|--------|
# | Environment | HF Space `/reset` `/step` API |
# | Training | Colab T4 / A100 |
# | Model | `Qwen/Qwen2.5-0.5B-Instruct` + LoRA |
# | Framework | HF TRL GRPOTrainer |
# | Reward | Correctness · Efficiency · Coherence · Collaboration |

# =============================================================================
# CELL 2 — Install
# =============================================================================
# c"

# =============================================================================
# CELL 3 — Config
# =============================================================================
import os

# --- HF Token ---
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception:
    pass  # set HF_TOKEN env var manually

ENV_URL       = "https://developerved2312-orchestrate-env.hf.space"
MODEL_ID      = "Qwen/Qwen2.5-0.5B-Instruct"
HUB_REPO      = "your-username/orchestrate-grpo-agent"   # change this
NUM_EPISODES  = 64
NUM_GENERATIONS = 4
MAX_STEPS     = 10

print(f"Environment : {ENV_URL}")
print(f"Model       : {MODEL_ID}")
print(f"Episodes    : {NUM_EPISODES}")

# =============================================================================
# CELL 4 — Smoke-test the Environment
# =============================================================================
import requests, json

def env_reset(goal: str = "Build a REST API service", seed: int = 42):
    r = requests.post(f"{ENV_URL}/reset", params={"goal": goal, "seed": seed}, timeout=30)
    r.raise_for_status()
    return r.json()

def env_step(action: dict):
    r = requests.post(f"{ENV_URL}/step", json=action, timeout=30)
    r.raise_for_status()
    return r.json()

# Quick smoke test
print("Testing /reset ...")
obs = env_reset()
print(f"  goal        : {obs.get('goal', '')}")
print(f"  ready tasks : {obs.get('ready_task_ids', [])}")
print(f"  completion  : {obs.get('completion_ratio', 0):.0%}")

# One manual step
action = {
    "agent_id": "smoke-test",
    "action_type": "plan",
    "target_task_id": None,
    "payload": {"subtasks": ["design schema", "implement endpoints", "write tests"]},
    "reasoning": "Breaking down the goal into 3 subtasks."
}
step_obs = env_step(action)
print(f"\nAfter PLAN step:")
print(f"  reward      : {step_obs.get('reward', 0):.3f}")
print(f"  completion  : {step_obs.get('completion_ratio', 0):.0%}")
print(f"  done        : {step_obs.get('done', False)}")
print("\nSmoke test passed ✓")

# =============================================================================
# CELL 5 — System Prompt & Action Parser
# =============================================================================
SYSTEM_PROMPT = """You are an AI orchestration agent. Your job is to solve complex
multi-step goals by decomposing them into tasks and directing worker agents.

At every step you receive an observation (JSON) describing:
- goal: the overall objective
- task_summaries: current tasks and their status
- ready_task_ids: tasks whose dependencies are satisfied
- completion_ratio: fraction of tasks done (0.0-1.0)
- available_actions: which action types are legal now

You must respond with a SINGLE JSON action object:
{
  "agent_id": "grpo-agent",
  "action_type": "<plan|execute|validate|delegate|submit>",
  "target_task_id": "<task id or null>",
  "payload": { ... },
  "reasoning": "<one sentence>"
}

Rules:
- Use "plan" first to create subtasks from the goal
- Use "execute" to work on ready tasks
- Use "validate" after execution to check quality
- Use "submit" when all tasks are complete
- Keep reasoning concise (< 30 words)
"""

import re, json as _json

def parse_action(text: str, agent_id: str = "grpo-agent") -> dict:
    """Extract JSON action from model output; return a safe default on parse error."""
    try:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            action = _json.loads(match.group())
            action["agent_id"] = agent_id
            return action
    except Exception:
        pass
    return {
        "agent_id": agent_id,
        "action_type": "skip",
        "target_task_id": None,
        "payload": {},
        "reasoning": "Parse error — skipping turn."
    }

def obs_to_text(obs: dict) -> str:
    """Convert observation dict to compact text for the model."""
    tasks = [f"  [{t['status']}] {t['id']}: {t['description'][:60]}"
             for t in obs.get("task_summaries", [])]
    return (
        f"Goal: {obs.get('goal','')}\n"
        f"Completion: {obs.get('completion_ratio',0):.0%}\n"
        f"Ready tasks: {obs.get('ready_task_ids', [])}\n"
        f"Available actions: {obs.get('available_actions', [])}\n"
        f"Tasks:\n" + "\n".join(tasks)
    )

print("System prompt length:", len(SYSTEM_PROMPT), "chars")
print("Helper functions defined ✓")

# =============================================================================
# CELL 6 — Reward Functions
# =============================================================================
# Mirrors orchestrate_ai/rewards/reward_functions.py composite weights:
#   correctness 0.40 · efficiency 0.20 · coherence 0.20 · collaboration 0.20

def reward_correctness(completions, **kwargs):
    """Reward based on task completion ratio from the environment."""
    rewards = []
    for traj in completions:
        final_obs = traj[-1] if isinstance(traj, list) else traj
        ratio = final_obs.get("completion_ratio", 0.0) if isinstance(final_obs, dict) else 0.0
        rewards.append(0.4 * float(ratio))
    return rewards

def reward_efficiency(completions, **kwargs):
    """Fewer steps to completion = higher efficiency reward."""
    rewards = []
    for traj in completions:
        steps = len(traj) if isinstance(traj, list) else MAX_STEPS
        eff = max(0.0, 1.0 - steps / MAX_STEPS)
        rewards.append(0.2 * eff)
    return rewards

def reward_format(completions, **kwargs):
    """Reward valid JSON action format (coherence proxy)."""
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        valid = 1.0 if re.search(r'\{.*"action_type".*\}', text, re.DOTALL) else 0.0
        rewards.append(0.2 * valid)
    return rewards

def reward_collaboration(completions, **kwargs):
    """Reward for using plan/delegate/validate (collaborative actions)."""
    collab_actions = {"plan", "delegate", "validate"}
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        found = any(a in text for a in collab_actions)
        rewards.append(0.2 * (1.0 if found else 0.3))
    return rewards

print("Reward functions defined:")
print("  reward_correctness  (weight 0.40)")
print("  reward_efficiency   (weight 0.20)")
print("  reward_format       (weight 0.20)")
print("  reward_collaboration(weight 0.20)")

# =============================================================================
# CELL 7 — Rollout & Episode Collection (for logging)
# =============================================================================
from datetime import datetime
import csv
from pathlib import Path
import numpy as np

timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = Path(f"outputs/orchestrate-grpo-{timestamp}")
output_dir.mkdir(parents=True, exist_ok=True)
log_path   = output_dir / "reward_log.csv"

with open(log_path, "w", newline="") as f:
    csv.writer(f).writerow(["episode", "total_reward", "completion", "steps", "ts"])

all_rewards, all_completions = [], []
ep_counter = [0]

GOALS = [
    "Build a REST API with authentication",
    "Conduct a security audit of the system",
    "Design a distributed caching layer",
    "Automate the CI/CD deployment pipeline",
    "Analyse user retention metrics and propose fixes",
    "Migrate the monolith to microservices",
    "Create comprehensive API documentation",
    "Optimise database query performance",
]

def run_episode(trainer, tokenizer, goal: str, ep_seed: int):
    """Run one full episode; return trajectory dict for GRPO."""
    obs = env_reset(goal=goal, seed=ep_seed)
    history, total_reward, steps = [], 0.0, 0
    prompt_ids_list, completion_ids_list, logprobs_list = [], [], []

    for _ in range(MAX_STEPS):
        obs_text = obs_to_text(obs)
        messages  = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": obs_text},
        ]
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(input_text, return_tensors="pt").to(trainer.model.device)

        with __import__("torch").no_grad():
            out = trainer.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.8,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_ids   = out[0][inputs["input_ids"].shape[1]:]
        gen_text  = tokenizer.decode(gen_ids, skip_special_tokens=True)
        action    = parse_action(gen_text)
        obs       = env_step(action)

        history.append(obs)
        total_reward += obs.get("reward", 0.0)
        steps += 1

        prompt_ids_list.append(inputs["input_ids"][0].tolist())
        completion_ids_list.append(gen_ids.tolist())
        logprobs_list.append([0.0] * len(gen_ids))

        if obs.get("done", False):
            break

    completion = obs.get("completion_ratio", 0.0)
    ep_counter[0] += 1
    all_rewards.append(total_reward)
    all_completions.append(completion)

    with open(log_path, "a", newline="") as f:
        csv.writer(f).writerow([ep_counter[0], total_reward, completion, steps,
                                 datetime.now().isoformat()])

    last10 = all_rewards[-10:]
    print(f"  Ep {ep_counter[0]:3d} | reward={total_reward:+.3f} | "
          f"completion={completion:.0%} | steps={steps} | "
          f"mean(10)={np.mean(last10):+.3f}")

    return {
        "total_reward": total_reward,
        "completion":   completion,
        "steps":        steps,
        "history":      history,
    }

print(f"Output dir  : {output_dir}")
print("run_episode() defined ✓")

# =============================================================================
# CELL 8 — Dataset & GRPO Trainer Setup
# =============================================================================
import torch
from datasets        import Dataset
from transformers    import AutoTokenizer
from peft            import LoraConfig
from trl             import GRPOConfig, GRPOTrainer

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Dataset: one row per episode prompt
dataset = Dataset.from_dict({
    "prompt": [
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user",   "content": f"Goal: {GOALS[i % len(GOALS)]}"}]
        for i in range(NUM_EPISODES)
    ]
})

grpo_config = GRPOConfig(
    output_dir          = str(output_dir),
    num_train_epochs    = 1,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4,
    num_generations     = NUM_GENERATIONS,
    max_completion_length = 256,
    learning_rate       = 2e-6,
    temperature         = 0.8,
    logging_steps       = 1,
    save_strategy       = "steps",
    save_steps          = 20,
    save_total_limit    = 2,
    report_to           = "none",
    gradient_checkpointing = True,
)

peft_config = LoraConfig(
    r              = 8,
    lora_alpha     = 16,
    lora_dropout   = 0.05,
    bias           = "none",
    task_type      = "CAUSAL_LM",
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
)

trainer = GRPOTrainer(
    model           = MODEL_ID,
    processing_class= tokenizer,
    reward_funcs    = [reward_correctness, reward_format, reward_collaboration],
    train_dataset   = dataset,
    args            = grpo_config,
    peft_config     = peft_config,
)

print(f"GRPOTrainer ready — model: {MODEL_ID}")
print(f"Trainable params: LoRA r=8 on q/k/v/o_proj")

# =============================================================================
# CELL 9 — Train
# =============================================================================
print("=" * 60)
print(f"  Starting GRPO training")
print(f"  Model      : {MODEL_ID}")
print(f"  Episodes   : {NUM_EPISODES}")
print(f"  Generations: {NUM_GENERATIONS}")
print(f"  Max steps  : {MAX_STEPS}")
print(f"  Output     : {output_dir}")
print("=" * 60)

trainer.train()
trainer.save_model(str(output_dir / "final"))
print(f"\nModel saved → {output_dir / 'final'}")

# =============================================================================
# CELL 10 — Reward Curve Plots
# =============================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

def plot_training(log_csv: Path, save_path: Path):
    episodes, rewards, completions = [], [], []
    with open(log_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row["episode"]))
            rewards.append(float(row["total_reward"]))
            completions.append(float(row["completion"]))

    if not episodes:
        print("No data to plot yet.")
        return

    window = min(10, len(rewards))
    rolling = np.convolve(rewards, np.ones(window)/window, mode="valid")
    roll_x  = episodes[window - 1:]

    fig = plt.figure(figsize=(14, 8))
    fig.patch.set_facecolor("#0f0c1a")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    style = dict(facecolor="#1a1730", edgecolor="#444")

    # ── Plot 1: Raw reward per episode ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(**style)
    ax1.plot(episodes, rewards, color="#7b61ff", alpha=0.6, linewidth=1, label="reward")
    ax1.plot(roll_x, rolling,  color="#00d2ff", linewidth=2, label=f"rolling({window})")
    ax1.set_title("Episode Reward", color="white")
    ax1.set_xlabel("Episode", color="#aaa"); ax1.set_ylabel("Reward", color="#aaa")
    ax1.tick_params(colors="#aaa"); ax1.legend(facecolor="#1a1730", labelcolor="white")
    for sp in ax1.spines.values(): sp.set_edgecolor("#444")

    # ── Plot 2: Task completion ratio ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(**style)
    ax2.fill_between(episodes, completions, alpha=0.3, color="#10b981")
    ax2.plot(episodes, completions, color="#10b981", linewidth=2)
    ax2.axhline(1.0, color="#f59e0b", linestyle="--", linewidth=1, label="100%")
    ax2.set_title("Task Completion Ratio", color="white")
    ax2.set_xlabel("Episode", color="#aaa"); ax2.set_ylabel("Completion", color="#aaa")
    ax2.set_ylim(0, 1.05); ax2.tick_params(colors="#aaa")
    ax2.legend(facecolor="#1a1730", labelcolor="white")
    for sp in ax2.spines.values(): sp.set_edgecolor("#444")

    # ── Plot 3: Reward distribution ──
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(**style)
    ax3.hist(rewards, bins=15, color="#7b61ff", edgecolor="#444", alpha=0.85)
    ax3.axvline(np.mean(rewards), color="#00d2ff", linestyle="--", label=f"mean={np.mean(rewards):.3f}")
    ax3.set_title("Reward Distribution", color="white")
    ax3.set_xlabel("Reward", color="#aaa"); ax3.set_ylabel("Count", color="#aaa")
    ax3.tick_params(colors="#aaa"); ax3.legend(facecolor="#1a1730", labelcolor="white")
    for sp in ax3.spines.values(): sp.set_edgecolor("#444")

    # ── Plot 4: Reward × Completion scatter ──
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(**style)
    sc = ax4.scatter(completions, rewards, c=episodes, cmap="plasma", alpha=0.75, s=30)
    cbar = plt.colorbar(sc, ax=ax4); cbar.set_label("Episode", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    ax4.set_title("Completion vs Reward", color="white")
    ax4.set_xlabel("Completion", color="#aaa"); ax4.set_ylabel("Reward", color="#aaa")
    ax4.tick_params(colors="#aaa")
    for sp in ax4.spines.values(): sp.set_edgecolor("#444")

    fig.suptitle("Orchestrate-AI GRPO Training", color="white", fontsize=15, y=0.98)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Plot saved → {save_path}")

plot_path = output_dir / "reward_curves.png"
plot_training(log_path, plot_path)

# Display inline (Colab)
try:
    from IPython.display import Image, display
    display(Image(str(plot_path)))
except Exception:
    pass

# =============================================================================
# CELL 11 — Print Final Summary
# =============================================================================
if all_rewards:
    print("\n" + "="*55)
    print("  TRAINING SUMMARY")
    print("="*55)
    print(f"  Episodes       : {len(all_rewards)}")
    print(f"  Avg reward     : {np.mean(all_rewards):+.4f}")
    print(f"  Max reward     : {np.max(all_rewards):+.4f}")
    print(f"  Final 10 avg   : {np.mean(all_rewards[-10:]):+.4f}")
    print(f"  Avg completion : {np.mean(all_completions):.1%}")
    print(f"  Reward log     : {log_path}")
    print(f"  Model saved    : {output_dir / 'final'}")
    print("="*55)

# =============================================================================
# CELL 12 — Push to Hub (Optional)
# =============================================================================
# Uncomment to push your trained LoRA adapter:
#
# trainer.push_to_hub(repo_id=HUB_REPO)
# print(f"Model pushed → https://huggingface.co/{HUB_REPO}")

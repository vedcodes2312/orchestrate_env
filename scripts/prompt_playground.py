"""
Prompt Playground for Orchestrate-AI.

Shows the exact instruction format used to prompt LLM agents
at different stages of a task.
"""

import json

def generate_example_prompt(agent_id, role, goal, completion, task_id=None):
    """Generate the structured prompt as seen by the LLM."""
    prompt = (
        f"### Instruction\n"
        f"You are an AI agent ({agent_id}) in a multi-agent orchestration system.\n"
        f"Goal: {goal}\n"
        f"Current completion: {completion:.0%}\n"
        f"Your role: decide the next action.\n\n"
        f"### Response\n"
    )
    return prompt

def simulate_output(agent_id, action_type, target, reasoning):
    """Format a simulated LLM output."""
    output = (
        f"Action: {action_type}\n"
        f"Target: {target}\n"
        f"Reasoning: {reasoning}"
    )
    return output

EXAMPLES = [
    {
        "agent": "planner-1",
        "role": "planner",
        "goal": "Build a secure e-commerce backend",
        "completion": 0.0,
        "action": "plan",
        "target": "analyze_requirements",
        "reasoning": "Starting the project by analyzing the security requirements for the payment gateway."
    },
    {
        "agent": "executor-1",
        "role": "executor",
        "goal": "Build a secure e-commerce backend",
        "completion": 0.33,
        "action": "execute",
        "target": "implement_auth",
        "reasoning": "The plan is ready. I am now implementing JWT-based authentication as specified in the security docs."
    },
    {
        "agent": "validator-1",
        "role": "validator",
        "goal": "Build a secure e-commerce backend",
        "completion": 0.66,
        "action": "validate",
        "target": "auth_module",
        "reasoning": "Authentication is implemented. I am running a penetration test to ensure there are no SQL injection vulnerabilities."
    }
]

def main():
    print("🎬 Orchestrate-AI Prompt & Output Showcase")
    print("="*60)
    
    for ex in EXAMPLES:
        prompt = generate_example_prompt(ex["agent"], ex["role"], ex["goal"], ex["completion"])
        output = simulate_output(ex["agent"], ex["action"], ex["target"], ex["reasoning"])
        
        print(f"\n[SCENARIO: {ex['role'].upper()} STEP]")
        print("-" * 30)
        print("📥 INPUT PROMPT:")
        print(prompt)
        print("📤 MODEL OUTPUT:")
        print(output)
        print("-" * 30)
        print(f"📊 INTERPRETATION: Agent '{ex['agent']}' decided to {ex['action']} on {ex['target']}.")
        print("="*60)

if __name__ == "__main__":
    main()

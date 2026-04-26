"""
LLMAgent: Agent implementation powered by Hugging Face Transformers & PEFT.

Loads a base model and an optional LoRA adapter to make decisions
in the Orchestrate-AI environment.
"""

from __future__ import annotations
import torch
import json
import re
from typing import Optional, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from orchestrate_ai.agents.base_agent import BaseAgent, AgentRole
from orchestrate_env.models import OrchestrateAction, OrchestrateObservation, ActionType


class LLMAgent(BaseAgent):
    """Agent that uses an LLM (with optional LoRA) to decide actions."""

    def __init__(
        self,
        agent_id: str,
        role: AgentRole,
        model_id: str,
        adapter_id: Optional[str] = None,
        device: str = "auto",
        load_in_4bit: bool = True
    ):
        super().__init__(agent_id, role, model_name=adapter_id or model_id)
        
        print(f"🧠 Loading LLM for Agent {agent_id} ({role.value})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        
        # Load base model with 4-bit quantization for efficiency if possible
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map=device,
            load_in_4bit=load_in_4bit and torch.cuda.is_available()
        )
        
        # Load LoRA adapter if provided
        if adapter_id:
            print(f"🎨 Loading LoRA adapter: {adapter_id}")
            self.model = PeftModel.from_pretrained(self.model, adapter_id)
            
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def decide(self, observation: OrchestrateObservation) -> OrchestrateAction:
        """decide action by prompting the LLM."""
        
        # 1. Prepare prompt (same format as training)
        prompt = (
            f"### Instruction\n"
            f"You are an AI agent ({self.agent_id}) in a multi-agent orchestration system.\n"
            f"Goal: {observation.goal}\n"
            f"Current completion: {observation.completion_ratio:.0%}\n"
            f"Your role: decide the next action.\n\n"
            f"### Response\n"
        )
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # 2. Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=True,
                temperature=0.7,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        response = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        
        # 3. Parse response
        # Expected format:
        # Action: action_type
        # Target: target_id
        # Reasoning: ...
        
        action_type = ActionType.SKIP
        target_id = None
        
        try:
            action_match = re.search(r"Action:\s*(\w+)", response)
            target_match = re.search(r"Target:\s*(\w+)", response)
            
            if action_match:
                try:
                    action_type = ActionType(action_match.group(1).lower())
                except ValueError:
                    pass
            
            if target_match:
                target_id = target_match.group(1)
        except Exception:
            pass

        return OrchestrateAction(
            action_type=action_type,
            target_task_id=target_id,
            payload={"reasoning": response.strip()}
        )

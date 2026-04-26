"""
Model Registry: Maps training phases to model sizes.

Supports progressive model scaling:
  Phase 1 (Tiny):  TinyLlama / rule-based
  Phase 2 (Small): Phi-2
  Phase 3 (Medium): Mistral 7B
  Phase 4 (Large): LLaMA 2 7B+
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
from orchestrate_ai.core.config import ModelTier


@dataclass
class ModelSpec:
    """Specification for a model variant."""
    name: str
    tier: ModelTier
    hf_id: Optional[str] = None
    parameters: str = ""
    notes: str = ""


# Default model registry
MODEL_REGISTRY: Dict[ModelTier, ModelSpec] = {
    ModelTier.TINY: ModelSpec(
        name="Rule-Based / TinyLlama",
        tier=ModelTier.TINY,
        hf_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        parameters="1.1B",
        notes="Fast iteration, local testing, no GPU required for rule-based",
    ),
    ModelTier.SMALL: ModelSpec(
        name="Phi-2",
        tier=ModelTier.SMALL,
        hf_id="microsoft/phi-2",
        parameters="2.7B",
        notes="Good reasoning, moderate resource usage",
    ),
    ModelTier.MEDIUM: ModelSpec(
        name="Mistral 7B",
        tier=ModelTier.MEDIUM,
        hf_id="mistralai/Mistral-7B-Instruct-v0.2",
        parameters="7B",
        notes="Strong general capability, requires GPU",
    ),
    ModelTier.LARGE: ModelSpec(
        name="LLaMA 2 7B",
        tier=ModelTier.LARGE,
        hf_id="meta-llama/Llama-2-7b-chat-hf",
        parameters="7B+",
        notes="Production-grade, requires significant compute",
    ),
}
def get_model_spec(tier: ModelTier) -> ModelSpec:
    """Get the model specification for a given tier."""
    return MODEL_REGISTRY[tier]


def get_scaling_plan() -> list:
    """Return the recommended model scaling progression."""
    return [
        {"phase": 1, "tier": ModelTier.TINY, "spec": MODEL_REGISTRY[ModelTier.TINY]},
        {"phase": 2, "tier": ModelTier.SMALL, "spec": MODEL_REGISTRY[ModelTier.SMALL]},
        {"phase": 3, "tier": ModelTier.MEDIUM, "spec": MODEL_REGISTRY[ModelTier.MEDIUM]},
        {"phase": 4, "tier": ModelTier.LARGE, "spec": MODEL_REGISTRY[ModelTier.LARGE]},
    ]

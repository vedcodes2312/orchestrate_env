"""Tests for reward functions."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrate_ai.rewards.reward_functions import (
    correctness_reward, efficiency_reward, coherence_reward,
    collaboration_reward, compute_composite_reward,
)
from orchestrate_ai.core.config import RewardConfig


def test_correctness():
    assert correctness_reward(1.0) == 1.0
    assert correctness_reward(0.0) == 0.0
    assert correctness_reward(1.5) == 1.0  # clamped
    print("✅ test_correctness passed")


def test_efficiency():
    assert efficiency_reward(0, 100) == 1.0
    assert efficiency_reward(100, 100) == 0.0
    assert efficiency_reward(50, 100) == 0.5
    print("✅ test_efficiency passed")


def test_composite():
    r = compute_composite_reward(correctness=1.0, efficiency=1.0, coherence=1.0, collaboration=1.0)
    assert r > 0
    r2 = compute_composite_reward(correctness=0.0, efficiency=0.0, coherence=0.0, collaboration=0.0)
    assert r > r2
    print("✅ test_composite passed")


if __name__ == "__main__":
    test_correctness()
    test_efficiency()
    test_composite()
    print("\n🎉 All reward tests passed!")

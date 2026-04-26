"""
Goal Parser: Transforms user goal strings into structured task representations.
"""

from __future__ import annotations
from typing import Dict, List
from orchestrate_ai.core.task_graph import TaskGraph, TaskNode


def parse_goal(goal: str) -> TaskGraph:
    """
    Parse a user goal string into a TaskGraph.

    This default implementation creates a standard 4-phase structure.
    Can be replaced with LLM-based parsing for dynamic decomposition.
    """
    graph = TaskGraph()
    words = goal.lower().split()

    # Create phases based on goal complexity
    phases = [
        TaskNode(id="understand", description=f"Understand the goal: {goal}", priority=5),
        TaskNode(id="plan", description="Design approach and methodology", dependencies=["understand"], priority=4),
        TaskNode(id="implement", description="Implement the core solution", dependencies=["plan"], priority=3),
        TaskNode(id="verify", description="Verify outputs meet requirements", dependencies=["implement"], priority=2),
        TaskNode(id="deliver", description="Finalize and deliver results", dependencies=["verify"], priority=1),
    ]

    for phase in phases:
        graph.add_task(phase)

    return graph


def parse_structured_goal(goal_data: Dict) -> TaskGraph:
    """Parse a structured goal definition (dict with tasks) into a TaskGraph."""
    graph = TaskGraph()
    tasks = goal_data.get("tasks", [])
    for t in tasks:
        node = TaskNode(
            id=t.get("id", ""),
            description=t.get("description", ""),
            dependencies=t.get("dependencies", []),
            priority=t.get("priority", 0),
        )
        graph.add_task(node)
    return graph

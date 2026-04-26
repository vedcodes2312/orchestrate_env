"""
Task Graph: DAG-based task decomposition and dependency tracking.

User goals are decomposed into a directed acyclic graph (DAG) of TaskNodes.
Each node represents a logical step, edges encode dependencies. The graph
is NOT executed directly — it becomes the state space for the OpenEnv
environment where agents operate.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import networkx as nx


class TaskStatus(str, Enum):
    """Status of a task node in the graph."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"


@dataclass
class TaskNode:
    """
    A single task node in the dependency graph.

    Attributes:
        id: Unique identifier for this task.
        description: Human-readable description of what needs to be done.
        status: Current execution status.
        dependencies: List of task IDs that must complete before this task.
        output: Result produced when this task is completed.
        assigned_agent: ID of the agent assigned to this task.
        priority: Priority level (higher = more important).
        metadata: Arbitrary metadata for extensibility.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str = ""
    status: TaskStatus = TaskStatus.PENDING
    dependencies: List[str] = field(default_factory=list)
    output: Optional[Any] = None
    assigned_agent: Optional[str] = None
    priority: int = 0
    rejection_count: int = 0
    hallucination_detected: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": self.id,
            "description": self.description,
            "status": self.status.value,
            "dependencies": self.dependencies,
            "output": self.output,
            "assigned_agent": self.assigned_agent,
            "priority": self.priority,
            "rejection_count": self.rejection_count,
            "hallucination_detected": self.hallucination_detected,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TaskNode:
        """Deserialize from dictionary."""
        data = data.copy()
        data["status"] = TaskStatus(data.get("status", "pending"))
        return cls(**data)


class TaskGraph:
    """
    Directed Acyclic Graph (DAG) of tasks with dependency tracking.

    The task graph captures the logical structure of a decomposed goal.
    It provides methods to query ready tasks, update status, and check
    completion. This graph becomes the foundation of the environment's
    state space.
    """

    def __init__(self) -> None:
        self._graph = nx.DiGraph()
        self._nodes: Dict[str, TaskNode] = {}

    @property
    def nodes(self) -> Dict[str, TaskNode]:
        """All task nodes indexed by ID."""
        return self._nodes

    @property
    def size(self) -> int:
        """Number of tasks in the graph."""
        return len(self._nodes)

    def add_task(self, node: TaskNode) -> None:
        """
        Add a task node to the graph.

        Creates edges from each dependency to this node.
        """
        self._nodes[node.id] = node
        self._graph.add_node(node.id)
        for dep_id in node.dependencies:
            if dep_id in self._nodes:
                self._graph.add_edge(dep_id, node.id)

    def remove_task(self, task_id: str) -> None:
        """Remove a task from the graph."""
        if task_id in self._nodes:
            del self._nodes[task_id]
            self._graph.remove_node(task_id)

    def get_task(self, task_id: str) -> Optional[TaskNode]:
        """Get a task by ID."""
        return self._nodes.get(task_id)

    def get_ready_tasks(self) -> List[TaskNode]:
        """
        Get tasks whose dependencies are all satisfied.

        A task is 'ready' when:
        - Its status is PENDING
        - All its dependencies have status COMPLETED
        """
        ready = []
        for node in self._nodes.values():
            if node.status != TaskStatus.PENDING:
                continue
            deps_satisfied = all(
                self._nodes.get(dep_id) is not None
                and self._nodes[dep_id].status == TaskStatus.COMPLETED
                for dep_id in node.dependencies
            )
            if deps_satisfied:
                ready.append(node)
        # Sort by priority (descending)
        ready.sort(key=lambda n: n.priority, reverse=True)
        return ready

    def get_in_progress_tasks(self) -> List[TaskNode]:
        """Get all tasks currently in progress."""
        return [
            n for n in self._nodes.values() if n.status == TaskStatus.IN_PROGRESS
        ]

    def get_completed_tasks(self) -> List[TaskNode]:
        """Get all completed tasks."""
        return [
            n for n in self._nodes.values() if n.status == TaskStatus.COMPLETED
        ]

    def update_task(
        self,
        task_id: str,
        status: Optional[TaskStatus] = None,
        output: Optional[Any] = None,
        assigned_agent: Optional[str] = None,
    ) -> bool:
        """
        Update a task's status, output, or assignment.

        Returns True if the task was found and updated.
        """
        node = self._nodes.get(task_id)
        if node is None:
            return False
        if status is not None:
            node.status = status
        if output is not None:
            node.output = output
        if assigned_agent is not None:
            node.assigned_agent = assigned_agent
        return True

    def is_complete(self) -> bool:
        """Check if all tasks are completed."""
        return all(
            n.status == TaskStatus.COMPLETED for n in self._nodes.values()
        )

    def has_failed(self) -> bool:
        """Check if any task has failed."""
        return any(n.status == TaskStatus.FAILED for n in self._nodes.values())

    def completion_ratio(self) -> float:
        """Fraction of tasks that are completed (0.0 to 1.0)."""
        if not self._nodes:
            return 1.0
        completed = sum(
            1 for n in self._nodes.values() if n.status == TaskStatus.COMPLETED
        )
        return completed / len(self._nodes)

    def topological_order(self) -> List[str]:
        """Return task IDs in topological order (respecting dependencies)."""
        try:
            return list(nx.topological_sort(self._graph))
        except nx.NetworkXUnfeasible:
            return list(self._nodes.keys())

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the entire graph to a dictionary."""
        return {
            "tasks": {
                task_id: node.to_dict() for task_id, node in self._nodes.items()
            },
            "execution_order": self.topological_order(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TaskGraph:
        """Deserialize a graph from a dictionary."""
        graph = cls()
        tasks_data = data.get("tasks", {})
        # First pass: create all nodes
        nodes = {
            task_id: TaskNode.from_dict(task_data)
            for task_id, task_data in tasks_data.items()
        }
        # Second pass: add in dependency order
        order = data.get("execution_order", list(tasks_data.keys()))
        for task_id in order:
            if task_id in nodes:
                graph.add_task(nodes[task_id])
        # Add any remaining nodes not in the order
        for task_id, node in nodes.items():
            if task_id not in graph._nodes:
                graph.add_task(node)
        return graph

    def __repr__(self) -> str:
        total = len(self._nodes)
        completed = len(self.get_completed_tasks())
        return f"TaskGraph(tasks={total}, completed={completed}/{total})"

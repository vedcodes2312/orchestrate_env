"""Tests for TaskGraph operations."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrate_ai.core.task_graph import TaskGraph, TaskNode, TaskStatus


def test_add_and_get():
    g = TaskGraph()
    t = TaskNode(id="t1", description="Test")
    g.add_task(t)
    assert g.get_task("t1") is not None
    assert g.size == 1
    print("✅ test_add_and_get passed")


def test_dependencies():
    g = TaskGraph()
    g.add_task(TaskNode(id="a", description="A"))
    g.add_task(TaskNode(id="b", description="B", dependencies=["a"]))
    ready = g.get_ready_tasks()
    assert len(ready) == 1
    assert ready[0].id == "a"
    print("✅ test_dependencies passed")


def test_completion():
    g = TaskGraph()
    g.add_task(TaskNode(id="a", description="A"))
    g.add_task(TaskNode(id="b", description="B", dependencies=["a"]))
    assert not g.is_complete()
    g.update_task("a", status=TaskStatus.COMPLETED)
    g.update_task("b", status=TaskStatus.COMPLETED)
    assert g.is_complete()
    assert g.completion_ratio() == 1.0
    print("✅ test_completion passed")


def test_serialization():
    g = TaskGraph()
    g.add_task(TaskNode(id="x", description="X"))
    g.add_task(TaskNode(id="y", description="Y", dependencies=["x"]))
    data = g.to_dict()
    g2 = TaskGraph.from_dict(data)
    assert g2.size == 2
    assert g2.get_task("x") is not None
    print("✅ test_serialization passed")


if __name__ == "__main__":
    test_add_and_get()
    test_dependencies()
    test_completion()
    test_serialization()
    print("\n🎉 All task graph tests passed!")

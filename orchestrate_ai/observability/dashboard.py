"""
Dashboard: Rich CLI dashboard for real-time training monitoring.

Uses the 'rich' library for beautiful terminal output with
tables, progress bars, and formatted metrics.
"""

from __future__ import annotations
from typing import Any, Dict, List
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from orchestrate_ai.observability.metrics import MetricsCollector


console = Console()


def display_episode_summary(summary: Dict[str, Any]) -> None:
    """Display a single episode summary as a rich panel."""
    text = Text()
    text.append(f"Episode: ", style="bold")
    text.append(f"{summary.get('episode_id', 'N/A')}\n")
    text.append(f"Goal: ", style="bold")
    text.append(f"{summary.get('goal', 'N/A')}\n")
    text.append(f"Steps: {summary.get('total_steps', 0)}  |  ")
    text.append(f"Reward: {summary.get('total_reward', 0):+.4f}  |  ")
    text.append(f"Completion: {summary.get('completion_ratio', 0):.0%}\n")
    text.append(f"Agents: {', '.join(summary.get('agents_used', []))}")

    console.print(Panel(text, title="📊 Episode Summary", border_style="green"))


def display_training_summary(metrics: MetricsCollector) -> None:
    """Display training metrics as a rich table."""
    summary = metrics.summary()

    table = Table(title="🏋️ Training Summary", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="dim")
    table.add_column("Value", justify="right")

    table.add_row("Total Episodes", str(summary.get("total_episodes", 0)))
    table.add_row("Avg Reward", f"{summary.get('avg_reward', 0):+.4f}")
    table.add_row("Max Reward", f"{summary.get('max_reward', 0):+.4f}")
    table.add_row("Min Reward", f"{summary.get('min_reward', 0):+.4f}")
    table.add_row("Avg Steps", f"{summary.get('avg_steps', 0):.1f}")
    table.add_row("Avg Completion", f"{summary.get('avg_completion', 0):.0%}")

    console.print(table)


def display_reward_curve(rewards: List[float], width: int = 50) -> None:
    """Display an ASCII reward curve in the terminal."""
    if not rewards:
        console.print("[dim]No reward data to display.[/dim]")
        return

    min_r, max_r = min(rewards), max(rewards)
    r_range = max_r - min_r if max_r != min_r else 1.0

    console.print("\n📈 [bold]Reward Curve[/bold]")
    for i, r in enumerate(rewards):
        bar_len = int((r - min_r) / r_range * width)
        bar = "█" * bar_len
        color = "green" if r > 0 else "red"
        console.print(f"  {i+1:3d} │ [{color}]{bar}[/{color}] {r:+.3f}")


def display_task_graph(task_data: Dict[str, Any]) -> None:
    """Display the task graph as a rich table."""
    tasks = task_data.get("tasks", {})
    if not tasks:
        console.print("[dim]No tasks in graph.[/dim]")
        return

    table = Table(title="📋 Task Graph", show_header=True, header_style="bold magenta")
    table.add_column("ID", style="cyan")
    table.add_column("Description")
    table.add_column("Status")
    table.add_column("Agent")
    table.add_column("Dependencies")

    status_colors = {
        "pending": "yellow", "in_progress": "blue",
        "completed": "green", "failed": "red", "blocked": "dim",
    }

    for task_id, task in tasks.items():
        status = task.get("status", "pending")
        color = status_colors.get(status, "white")
        deps = ", ".join(task.get("dependencies", [])) or "—"
        agent = task.get("assigned_agent") or "—"
        table.add_row(task_id, task.get("description", "")[:40], f"[{color}]{status}[/{color}]", agent, deps)

    console.print(table)

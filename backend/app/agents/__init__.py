"""Simple role-based agents for academic validation workflow."""

from app.agents.multi_agent import FeasibilityAgent, NoveltyAgent, PlanningAgent, Supervisor

__all__ = ["FeasibilityAgent", "NoveltyAgent", "PlanningAgent", "Supervisor"]

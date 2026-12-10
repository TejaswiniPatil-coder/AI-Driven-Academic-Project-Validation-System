"""Role-based multi-agent orchestration using deterministic services."""

from __future__ import annotations

from app.models import (
    AgentResult,
    FeasibilityResult,
    MultiAgentResult,
    NoveltyResult,
    ProjectProposal,
    RagResult,
    ResearchEvidence,
)
from app.services.feasibility_analysis import FeasibilityAnalyzer
from app.services.feasibility_scoring import WeightedFeasibilityScorer
from app.services.feature_comparison import FeatureComparator
from app.services.novelty_analysis import NoveltyAnalyzer
from app.services.novelty_scoring import NoveltyScorer


class NoveltyAgent:
    """Role responsible for evidence-based novelty assessment."""

    def run(self, evidence: ResearchEvidence) -> tuple[NoveltyResult, AgentResult]:
        analysis = NoveltyAnalyzer().analyze(evidence)
        comparisons = FeatureComparator().compare(evidence)
        novelty = NoveltyScorer().calculate(comparisons)
        return novelty, AgentResult(
            agent_name="Novelty Agent",
            summary=(
                f"Novelty indicator: {novelty.novelty_score}/100. "
                f"Direct existing elements: {len(analysis.existing_elements)}. "
                f"Potentially distinct elements: {len(analysis.novel_elements)}."
            ),
            evidence_used=novelty.evidence,
            confidence=None,
        )


class FeasibilityAgent:
    """Role responsible for evidence-limited feasibility assessment."""

    def run(self, evidence: ResearchEvidence) -> tuple[FeasibilityResult, AgentResult]:
        assessment = FeasibilityAnalyzer().assess(evidence)
        feasibility = WeightedFeasibilityScorer().calculate(assessment)
        unknown_count = sum(criterion.status == "unknown" for criterion in feasibility.criteria)
        return feasibility, AgentResult(
            agent_name="Feasibility Agent",
            summary=(
                f"Feasibility score: {feasibility.feasibility_score}/100. "
                f"Unknown criteria: {unknown_count}; this score must be read with its "
                "evidence-coverage limitations."
            ),
            evidence_used=[
                evidence for criterion in feasibility.criteria for evidence in criterion.evidence
            ],
            confidence=None,
        )


class PlanningAgent:
    """Role that prepares a planning signal; detailed roadmap generation is in RoadmapService."""

    def run(
        self,
        project: ProjectProposal,
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
    ) -> AgentResult:
        return AgentResult(
            agent_name="Planning Agent",
            summary=(
                f"Planning signal for '{project.title}': use the declared technologies "
                f"({', '.join(project.technologies) or 'not supplied'}) when creating the "
                "later implementation roadmap. The roadmap must address the current "
                f"novelty indicator ({novelty.novelty_score}/100) and feasibility score "
                f"({feasibility.feasibility_score}/100)."
            ),
            evidence_used=["Project proposal", "NoveltyResult", "FeasibilityResult"],
            confidence=None,
        )


class Supervisor:
    """Runs role agents and combines their outputs without replacing later decision logic."""

    def __init__(self) -> None:
        self.novelty_agent = NoveltyAgent()
        self.feasibility_agent = FeasibilityAgent()
        self.planning_agent = PlanningAgent()

    def run(self, evidence: ResearchEvidence, rag_result: RagResult) -> MultiAgentResult:
        novelty, novelty_agent_result = self.novelty_agent.run(evidence)
        feasibility, feasibility_agent_result = self.feasibility_agent.run(evidence)
        planning_agent_result = self.planning_agent.run(
            evidence.project, novelty, feasibility
        )
        supervisor_result = AgentResult(
            agent_name="Supervisor",
            summary=(
                "Supervisor combined the novelty, feasibility, and planning role "
                f"outputs using RAG mode '{rag_result.mode}'. No final recommendation "
                "is made here; the Decision Engine is a separate later module."
            ),
            evidence_used=rag_result.evidence_used,
            confidence=None,
        )
        agents = [
            novelty_agent_result,
            feasibility_agent_result,
            planning_agent_result,
            supervisor_result,
        ]
        return MultiAgentResult(
            novelty=novelty,
            feasibility=feasibility,
            agents=agents,
            supervisor_summary=supervisor_result.summary,
        )

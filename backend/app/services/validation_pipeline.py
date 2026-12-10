"""Unified Validation Pipeline orchestrator.

Executes Member 2 validation, reasoning, decision, roadmap, and reporting
directly from Member 1 evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.agents.multi_agent import Supervisor
from app.models import (
    DecisionResult,
    ExplainabilityResult,
    FeasibilityResult,
    FinalValidationResult,
    NoveltyResult,
    RagResult,
    ResearchEvidence,
    RoadmapResult,
)
from app.services.dashboard_service import DashboardService
from app.services.decision_service import DecisionService
from app.services.evidence_adapter import EvidenceAdapter
from app.services.explainability import ExplainabilityService
from app.services.feasibility_analysis import FeasibilityAnalyzer
from app.services.feasibility_scoring import WeightedFeasibilityScorer
from app.services.feature_comparison import FeatureComparator
from app.services.llm_service import llm_service
from app.services.novelty_analysis import NoveltyAnalyzer
from app.services.novelty_scoring import NoveltyScorer
from app.services.rag_service import RagService
from app.services.report_service import ReportService
from app.services.roadmap_service import RoadmapService


def run_validation_pipeline(
    evidence_input: ResearchEvidence | dict[str, Any],
    originality_score: float | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the complete Member 2 validation pipeline end-to-end.

    Parameters
    ----------
    evidence_input : ResearchEvidence | dict[str, Any]
        Raw Member 1 payload or validated ResearchEvidence object.
    originality_score : float | None
        Optional originality score (0-100 scale) calculated by Member 1.
    output_dir : str | Path | None
        Optional directory to save rendered dashboard.html and report.pdf artifacts.

    Returns
    -------
    dict[str, Any]
        Dictionary containing all structured stage results, dashboard HTML, and PDF path.
    """

    # 1. Evidence Adapter
    if isinstance(evidence_input, ResearchEvidence):
        evidence = evidence_input
    else:
        evidence = EvidenceAdapter().normalize(evidence_input)

    # Extract originality score if present in raw evidence dict
    if originality_score is None and isinstance(evidence_input, dict):
        orig_analysis = evidence_input.get("originality_analysis", {})
        if isinstance(orig_analysis, dict) and "originality_score" in orig_analysis:
            try:
                # Member 1 score is 0.0 - 1.0; scale to 0 - 100
                raw_score = float(orig_analysis["originality_score"])
                originality_score = round(raw_score * 100, 2) if raw_score <= 1.0 else round(raw_score, 2)
            except (ValueError, TypeError):
                pass

    # 2. Novelty Analysis & Feature Comparison
    novelty_analysis = NoveltyAnalyzer().analyze(evidence)
    feature_comparisons = FeatureComparator().compare(evidence)

    # 3. Novelty Scoring
    novelty_result = NoveltyScorer().calculate(feature_comparisons)

    # 4. Feasibility Analysis & Weighted Feasibility Scoring
    feasibility_assessment = FeasibilityAnalyzer().assess(evidence)
    if any(c.status == "assessed" for c in feasibility_assessment.criteria):
        feasibility_result = WeightedFeasibilityScorer().calculate(feasibility_assessment)
    else:
        feasibility_result = FeasibilityResult(
            feasibility_score=None,
            criteria=feasibility_assessment.criteria,
            explanation=["No assessed criteria available."],
        )

    # 5. RAG Service Reasoning (uses configured external LLM if available, else safe fallback)
    rag_result = RagService().reason(
        evidence, novelty_result, feasibility_result, use_configured_llm=True
    )

    # 6. Multi-Agent Role Orchestration
    multi_agent_result = Supervisor().run(evidence, rag_result)

    # 7. Explainable AI Score Cards
    explainability_result = ExplainabilityService().explain(
        novelty_result, feasibility_result
    )

    # 8. Traceable Final Decision Engine
    decision_result = DecisionService().decide(
        novelty_result, feasibility_result, explainability_result, originality_score=originality_score
    )

    # 9. Implementation Roadmap Service
    roadmap_result = RoadmapService().generate(
        evidence.project, novelty_result, feasibility_result, decision_result
    )

    # 9b. External LLM Structured Evidence Explanations (never alters scores/decisions)
    llm_explanation = llm_service.generate_structured_explanations(
        evidence, novelty_result, feasibility_result, decision_result, roadmap_result
    )

    # 10. Dashboard HTML Presentation Boundary
    dashboard_html = DashboardService().render(
        evidence.project,
        evidence,
        explainability_result,
        decision_result,
        roadmap_result,
    )

    # Assemble Final Result Contract
    final_validation_result = FinalValidationResult(
        project=evidence.project,
        evidence=evidence,
        feature_comparisons=feature_comparisons,
        novelty=novelty_result,
        feasibility=feasibility_result,
        agents=multi_agent_result.agents,
        decision=decision_result,
        roadmap=roadmap_result.phases,
    )

    pdf_path: Path | None = None
    dashboard_path: Path | None = None

    # 11. Optional Output Artifact Saving (PDF Report & Dashboard HTML)
    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        dashboard_path = out_path / "dashboard.html"
        dashboard_path.write_text(dashboard_html, encoding="utf-8")

        pdf_target = out_path / "report.pdf"
        pdf_path = ReportService().generate(
            pdf_target,
            evidence.project,
            evidence,
            novelty_result,
            feasibility_result,
            explainability_result,
            decision_result,
            roadmap_result,
            feature_comparisons,
            dashboard_html,
        )

    return {
        "evidence": evidence,
        "novelty_analysis": novelty_analysis,
        "feature_comparisons": feature_comparisons,
        "novelty": novelty_result,
        "feasibility": feasibility_result,
        "rag": rag_result,
        "llm_explanation": llm_explanation,
        "multi_agent": multi_agent_result,
        "explainability": explainability_result,
        "decision": decision_result,
        "roadmap": roadmap_result,
        "dashboard_html": dashboard_html,
        "dashboard_path": dashboard_path,
        "pdf_path": pdf_path,
        "final_result": final_validation_result,
    }

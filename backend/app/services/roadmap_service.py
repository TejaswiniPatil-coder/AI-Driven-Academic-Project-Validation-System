"""Deterministic implementation roadmap generation from validation outputs."""

from __future__ import annotations

from app.models import (
    DecisionResult,
    FeasibilityResult,
    NoveltyResult,
    ProjectProposal,
    RoadmapItem,
    RoadmapResult,
)


class RoadmapService:
    """Create practical phases without inventing unavailable project details."""

    _PHASES = (
        "Phase 1 — Requirements & Validation Review",
        "Phase 2 — Data & Resource Discovery",
        "Phase 3 — Core Development",
        "Phase 4 — Technology Integration",
        "Phase 5 — Testing & Refinement",
        "Phase 6 — Documentation & Delivery Preparation",
    )

    def generate(
        self,
        project: ProjectProposal,
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        decision: DecisionResult,
    ) -> RoadmapResult:
        """Return a fixed-order roadmap that copies, rather than recalculates, outputs."""

        unknown_factors = self._unknown_factors(feasibility, decision)
        risks = self._risks(feasibility)
        objective = self._objective(project)
        technologies = list(project.technologies)
        phases = [
            RoadmapItem(
                phase=self._PHASES[0],
                objective="Confirm scope and address the validation decision.",
                tasks=[
                    "Review the supplied project objectives and declared technologies.",
                    "Review the final decision reasons and validation evidence.",
                    "Record requirements that remain unavailable before implementation.",
                ],
                deliverables=["Validated scope and requirements checklist"],
                estimated_duration=None,
                risks=risks,
                unknown_factors=unknown_factors,
            ),
            RoadmapItem(
                phase=self._PHASES[1],
                objective="Confirm data, resources, and prerequisites needed by the scope.",
                tasks=[
                    "Determine whether the proposed objectives require data or other external resources.",
                    "Confirm availability, access terms, and suitability before using any dataset or service.",
                    "Document confirmed prerequisites and unresolved constraints.",
                ],
                deliverables=["Resource and prerequisite record"],
                estimated_duration=None,
                dependencies=[self._PHASES[0]],
                risks=risks,
                unknown_factors=unknown_factors,
            ),
            RoadmapItem(
                phase=self._PHASES[2],
                objective="Implement the smallest testable version of the supplied objectives.",
                tasks=self._core_tasks(project),
                deliverables=["Minimum viable implementation aligned to confirmed scope"],
                estimated_duration=None,
                technologies=technologies,
                dependencies=[self._PHASES[1]],
                risks=risks,
                unknown_factors=unknown_factors,
            ),
            RoadmapItem(
                phase=self._PHASES[3],
                objective="Integrate only the technologies and interfaces confirmed for the project.",
                tasks=[
                    "Integrate declared technology components incrementally.",
                    "Verify each integration against the confirmed project objectives.",
                    "Record configuration, access, and compatibility decisions.",
                ],
                deliverables=["Integrated prototype and configuration record"],
                estimated_duration=None,
                technologies=technologies,
                dependencies=[self._PHASES[2]],
                risks=risks,
                unknown_factors=unknown_factors,
            ),
            RoadmapItem(
                phase=self._PHASES[4],
                objective="Test the integrated work and refine documented risks.",
                tasks=[
                    "Define tests for each confirmed objective and integration.",
                    "Run tests using only confirmed inputs and environments.",
                    "Prioritize fixes for risks and constraints identified by feasibility analysis.",
                ],
                deliverables=["Test results and prioritized refinement list"],
                estimated_duration=None,
                technologies=technologies,
                dependencies=[self._PHASES[3]],
                risks=risks,
                unknown_factors=unknown_factors,
            ),
            RoadmapItem(
                phase=self._PHASES[5],
                objective="Prepare a reproducible handoff of the validated implementation.",
                tasks=[
                    "Document setup steps, confirmed dependencies, and known limitations.",
                    "Document validation evidence, decision reasons, and unresolved constraints.",
                    "Prepare a demonstration only for confirmed and tested functionality.",
                ],
                deliverables=["Project documentation and demonstration checklist"],
                estimated_duration=None,
                technologies=technologies,
                dependencies=[self._PHASES[4]],
                risks=risks,
                unknown_factors=unknown_factors,
            ),
        ]
        return RoadmapResult(
            project_title=project.title,
            objective=objective,
            decision_recommendation=decision.recommendation,
            phases=phases,
            dependency_flow=list(self._PHASES),
            considerations=[
                f"Use the existing novelty indicator: {novelty.novelty_score:.2f}/100.",
                self._feasibility_consideration(feasibility),
                f"Follow the existing final recommendation: {decision.recommendation}.",
            ],
            unknown_factors=unknown_factors,
        )

    @staticmethod
    def _objective(project: ProjectProposal) -> str:
        if project.objectives:
            return "Implement the supplied objectives: " + "; ".join(project.objectives)
        return "Project objectives were not supplied; define them before implementation."

    @staticmethod
    def _core_tasks(project: ProjectProposal) -> list[str]:
        if project.objectives:
            return [
                f"Implement a testable capability for: {objective}"
                for objective in project.objectives
            ]
        return [
            "Define the minimum viable project objectives before implementing features.",
            "Implement only features supported by the confirmed scope.",
        ]

    @staticmethod
    def _risks(feasibility: FeasibilityResult) -> list[str]:
        return list(
            dict.fromkeys(
                factor
                for criterion in feasibility.criteria
                if criterion.status == "assessed"
                for factor in criterion.negative_factors
            )
        )

    @staticmethod
    def _unknown_factors(
        feasibility: FeasibilityResult, decision: DecisionResult
    ) -> list[str]:
        unknowns = [
            f"{criterion.name}: {criterion.reason}"
            for criterion in feasibility.criteria
            if criterion.status == "unknown"
        ]
        unknowns.extend(decision.unknown_factors)
        return list(dict.fromkeys(unknowns))

    @staticmethod
    def _feasibility_consideration(feasibility: FeasibilityResult) -> str:
        if feasibility.feasibility_score is None:
            return "Overall feasibility score is unavailable; resolve unknown criteria before relying on it."
        return f"Use the existing feasibility score: {feasibility.feasibility_score:.2f}/100."

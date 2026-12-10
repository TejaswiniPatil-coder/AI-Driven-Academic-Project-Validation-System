"""Evidence-limited feasibility assessment without an overall weighted score."""

from __future__ import annotations

from app.models import FeasibilityCriterion, FeasibilityResult, ResearchEvidence


class FeasibilityAnalyzer:
    """Assess only feasibility facts supported by the current project contract."""

    _ADVANCED_TECHNOLOGIES = {"tensorflow", "pytorch", "computer vision", "deep learning", "nlp", "llm", "sbert"}

    def assess(self, evidence: ResearchEvidence) -> FeasibilityResult:
        """Return explainable criteria; unavailable information remains unknown."""

        criteria = [
            self._unknown_criterion(
                name="Dataset availability",
                reason=(
                    "The current project proposal and retrieval evidence contain no "
                    "formal external dataset license/hosting verification."
                ),
            ),
            self._technical_complexity(evidence),
            self._unknown_criterion(
                name="Required programming skills",
                reason=(
                    "No student skill profile or team experience information was "
                    "supplied, so student readiness cannot be independently verified."
                ),
            ),
            self._unknown_criterion(
                name="Hardware requirements",
                reason=(
                    "No available hardware, deployment target, GPU availability, or "
                    "training compute budget was explicitly supplied."
                ),
            ),
            self._unknown_criterion(
                name="Software/framework availability",
                reason=(
                    "The proposal names technologies, but the current evidence does not "
                    "independently verify target software licenses or environments."
                ),
            ),
            self._unknown_criterion(
                name="Development time",
                reason=(
                    "No project timeline, semester schedule, weekly availability, or "
                    "task breakdown was supplied."
                ),
            ),
            self._technical_risk(evidence),
        ]
        assessed_count = sum(criterion.status == "assessed" for criterion in criteria)
        return FeasibilityResult(
            feasibility_score=None,
            criteria=criteria,
            weights={},
            explanation=[
                "This module reports individual feasibility criteria; WeightedFeasibilityScorer "
                "aggregates the weighted overall feasibility score.",
                f"{assessed_count} of {len(criteria)} criteria were assessed from the "
                "current project evidence.",
                "Unknown criteria have no score and must not be treated as confirmed "
                "positive or negative feasibility evidence.",
            ],
        )

    def _technical_complexity(self, evidence: ResearchEvidence) -> FeasibilityCriterion:
        technology_count = len(evidence.project.technologies)
        advanced_technologies = self._advanced_technologies(evidence)
        extra_technology_penalty = max(technology_count - 1, 0) * 10
        advanced_penalty = len(advanced_technologies) * 15
        score = max(0, 100 - extra_technology_penalty - advanced_penalty)
        positive_factors = [
            f"The proposal explicitly identifies {technology_count} technology "
            "component(s), which makes the technical scope visible."
        ]
        negative_factors = []
        if technology_count > 1:
            negative_factors.append(
                f"Integrating {technology_count} technologies adds coordination and "
                "implementation complexity."
            )
        if advanced_technologies:
            negative_factors.append(
                "Advanced technology listed: " + ", ".join(advanced_technologies) + "."
            )
        return FeasibilityCriterion(
            name="Technical complexity",
            score=score,
            status="assessed",
            reason=(
                "Manageability score = 100 − 10 for each technology after the first "
                f"({extra_technology_penalty}) − 15 for each listed advanced technology "
                f"({advanced_penalty}) = {score}. This assesses the declared stack. "
                "Advanced technologies identified: "
                + (", ".join(advanced_technologies) if advanced_technologies else "none")
                + "."
            ),
            positive_factors=positive_factors,
            negative_factors=negative_factors,
            evidence=["Project technologies: " + ", ".join(evidence.project.technologies)],
        )

    def _technical_risk(self, evidence: ResearchEvidence) -> FeasibilityCriterion:
        technology_count = len(evidence.project.technologies)
        advanced_technologies = self._advanced_technologies(evidence)
        integration_penalty = max(technology_count - 1, 0) * 8
        advanced_penalty = len(advanced_technologies) * 15
        score = max(0, 90 - integration_penalty - advanced_penalty)
        negative_factors = []
        if technology_count > 1:
            negative_factors.append(
                f"The planned stack has {technology_count} components that must work "
                "together."
            )
        if advanced_technologies:
            negative_factors.append(
                "Advanced technology integration risk: "
                + ", ".join(advanced_technologies)
                + "."
            )
        return FeasibilityCriterion(
            name="Technical risks",
            score=score,
            status="assessed",
            reason=(
                "Risk-manageability score = 90 − 8 for each technology after the first "
                f"({integration_penalty}) − 15 for each listed advanced technology "
                f"({advanced_penalty}) = {score}. Higher score means risks appear more "
                "manageable from the declared stack alone."
            ),
            positive_factors=[
                "The proposal explicitly names its planned technologies, making risks "
                "visible for planning."
            ],
            negative_factors=negative_factors,
            evidence=["Project technologies: " + ", ".join(evidence.project.technologies)],
        )

    @classmethod
    def _advanced_technologies(cls, evidence: ResearchEvidence) -> list[str]:
        return [
            technology
            for technology in evidence.project.technologies
            if technology.strip().casefold() in cls._ADVANCED_TECHNOLOGIES
        ]

    @staticmethod
    def _unknown_criterion(name: str, reason: str) -> FeasibilityCriterion:
        return FeasibilityCriterion(
            name=name,
            score=None,
            status="unknown",
            reason=reason,
            positive_factors=[],
            negative_factors=[],
            evidence=[],
        )

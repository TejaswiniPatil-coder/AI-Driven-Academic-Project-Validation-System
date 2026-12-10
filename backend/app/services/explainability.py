"""Build traceable score explanations from existing deterministic results."""

from __future__ import annotations

from app.models import (
    ExplainabilityResult,
    FeasibilityResult,
    NoveltyResult,
    ScoreExplanation,
)


class ExplainabilityService:
    """Translate structured scoring data into dashboard- and report-ready explanations."""

    def explain(
        self, novelty: NoveltyResult, feasibility: FeasibilityResult
    ) -> ExplainabilityResult:
        """Return explainability cards without recalculating any scores."""

        novelty_card = ScoreExplanation(
            score_name="Novelty",
            score=novelty.novelty_score,
            why=novelty.explanation,
            positive_factors=novelty.novel_elements,
            negative_factors=novelty.existing_elements,
            evidence=novelty.evidence,
            unknown_factors=[
                "Potentially distinct elements are not confirmed academic novelty; they "
                "were not directly matched in the supplied evidence."
            ],
        )
        assessed_criteria = [
            criterion for criterion in feasibility.criteria if criterion.status == "assessed"
        ]
        unknown_criteria = [
            criterion for criterion in feasibility.criteria if criterion.status == "unknown"
        ]
        feasibility_card = ScoreExplanation(
            score_name="Feasibility",
            score=feasibility.feasibility_score,
            why=" ".join(feasibility.explanation),
            positive_factors=[
                factor
                for criterion in assessed_criteria
                for factor in criterion.positive_factors
            ],
            negative_factors=[
                factor
                for criterion in assessed_criteria
                for factor in criterion.negative_factors
            ],
            evidence=self._unique(
                evidence
                for criterion in assessed_criteria
                for evidence in criterion.evidence
            ),
            unknown_factors=[
                f"{criterion.name}: {criterion.reason}" for criterion in unknown_criteria
            ],
        )
        return ExplainabilityResult(novelty=novelty_card, feasibility=feasibility_card)

    @staticmethod
    def _unique(values: object) -> list[str]:
        return list(dict.fromkeys(values))

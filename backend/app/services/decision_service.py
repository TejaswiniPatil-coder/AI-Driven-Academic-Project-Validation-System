"""Deterministic final recommendation built from validation outputs."""

from __future__ import annotations

from app.models import (
    DecisionResult,
    ExplainabilityResult,
    FeasibilityResult,
    NoveltyResult,
)


class DecisionService:
    """Combine prior results without recalculating novelty or feasibility scores."""

    PROCEED_THRESHOLD = 70.0
    RECONSIDER_THRESHOLD = 40.0

    def decide(
        self,
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        explainability: ExplainabilityResult | None = None,
        originality_score: float | None = None,
    ) -> DecisionResult:
        """Return a traceable recommendation from already calculated outputs.

        Scores are copied from the supplied results. Incorporates Member 1's
        originality score when supplied.
        """

        novelty_score = novelty.novelty_score
        feasibility_score = feasibility.feasibility_score
        recommendation = self._recommendation(novelty_score, feasibility_score)
        overall_score = self._overall_score(novelty_score, feasibility_score, originality_score)
        factors, evidence, unknown_factors = self._supporting_details(
            novelty, feasibility, explainability, originality_score
        )

        return DecisionResult(
            originality_score=originality_score,
            novelty_score=novelty_score,
            feasibility_score=feasibility_score,
            overall_score=overall_score,
            recommendation=recommendation,
            reasons=self._reasons(novelty_score, feasibility_score, recommendation),
            factors=factors,
            evidence=evidence,
            unknown_factors=unknown_factors,
        )

    def _recommendation(
        self, novelty_score: float | None, feasibility_score: float | None
    ) -> str:
        if novelty_score is None or feasibility_score is None:
            return "RECONSIDER"
        if (
            novelty_score >= self.PROCEED_THRESHOLD
            and feasibility_score >= self.PROCEED_THRESHOLD
        ):
            return "PROCEED"
        if (
            novelty_score < self.RECONSIDER_THRESHOLD
            or feasibility_score < self.RECONSIDER_THRESHOLD
        ):
            return "RECONSIDER"
        return "PROCEED WITH MODIFICATIONS"

    @staticmethod
    def _overall_score(
        novelty_score: float | None,
        feasibility_score: float | None,
        originality_score: float | None = None,
    ) -> float | None:
        valid_scores = [s for s in [novelty_score, feasibility_score, originality_score] if s is not None]
        if not valid_scores:
            return None
        return round(sum(valid_scores) / len(valid_scores), 2)

    def _reasons(
        self,
        novelty_score: float | None,
        feasibility_score: float | None,
        recommendation: str,
    ) -> list[str]:
        if novelty_score is None or feasibility_score is None:
            return [
                "A final proceed recommendation is not supported because novelty or "
                "feasibility is unavailable."
            ]
        if recommendation == "PROCEED":
            return [
                f"Novelty ({novelty_score:.2f}/100) and feasibility "
                f"({feasibility_score:.2f}/100) both meet the {self.PROCEED_THRESHOLD:.0f} threshold."
            ]
        if recommendation == "RECONSIDER":
            return [
                f"Novelty ({novelty_score:.2f}/100) or feasibility "
                f"({feasibility_score:.2f}/100) is below the "
                f"{self.RECONSIDER_THRESHOLD:.0f} threshold."
            ]
        return [
            f"Novelty ({novelty_score:.2f}/100) and feasibility "
            f"({feasibility_score:.2f}/100) do not both meet the "
            f"{self.PROCEED_THRESHOLD:.0f} threshold, but neither is below the "
            f"{self.RECONSIDER_THRESHOLD:.0f} threshold."
        ]

    @staticmethod
    def _supporting_details(
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        explainability: ExplainabilityResult | None,
        originality_score: float | None = None,
    ) -> tuple[dict[str, list[str]], list[str], list[str]]:
        factors = {
            "novelty_positive": list(novelty.novel_elements),
            "novelty_negative": list(novelty.existing_elements),
            "feasibility_positive": [
                factor
                for criterion in feasibility.criteria
                if criterion.status == "assessed"
                for factor in criterion.positive_factors
            ],
            "feasibility_negative": [
                factor
                for criterion in feasibility.criteria
                if criterion.status == "assessed"
                for factor in criterion.negative_factors
            ],
        }
        if originality_score is not None:
            factors["originality_screening"] = [
                f"Originality screening indicator: {originality_score:.2f}/100 based on semantic literature retrieval."
            ]

        evidence = list(novelty.evidence)
        evidence.extend(
            item for criterion in feasibility.criteria for item in criterion.evidence
        )
        unknown_factors = []
        if originality_score is None:
            unknown_factors.append("No independently calculated originality score was supplied.")

        unknown_factors.extend(
            f"{criterion.name}: {criterion.reason}"
            for criterion in feasibility.criteria
            if criterion.status == "unknown"
        )
        if explainability is not None:
            factors["novelty_explanation"] = list(explainability.novelty.positive_factors)
            factors["feasibility_explanation"] = list(
                explainability.feasibility.positive_factors
            )
            evidence.extend(explainability.novelty.evidence)
            evidence.extend(explainability.feasibility.evidence)
            unknown_factors.extend(explainability.novelty.unknown_factors)
            unknown_factors.extend(explainability.feasibility.unknown_factors)
        return (
            {key: value for key, value in factors.items() if value},
            list(dict.fromkeys(evidence)),
            list(dict.fromkeys(unknown_factors)),
        )

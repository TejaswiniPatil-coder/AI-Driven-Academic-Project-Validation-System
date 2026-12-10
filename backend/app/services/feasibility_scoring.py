"""Configurable weighted feasibility scoring with explicit unknown-data handling."""

from __future__ import annotations

from collections.abc import Mapping

from app.models import FeasibilityResult


class WeightedFeasibilityScorer:
    """Combine assessed feasibility criteria without assigning guessed unknown scores."""

    DEFAULT_WEIGHTS = {
        "dataset": 0.20,
        "skills": 0.15,
        "hardware": 0.10,
        "software": 0.10,
        "complexity": 0.20,
        "time": 0.15,
        "risk": 0.10,
    }
    _CRITERION_KEYS = {
        "Dataset availability": "dataset",
        "Required programming skills": "skills",
        "Hardware requirements": "hardware",
        "Software/framework availability": "software",
        "Technical complexity": "complexity",
        "Development time": "time",
        "Technical risks": "risk",
    }

    def calculate(
        self,
        assessment: FeasibilityResult,
        weights: Mapping[str, float] | None = None,
    ) -> FeasibilityResult:
        """Return a weighted score by re-normalizing only assessed criteria weights."""

        active_weights = self._validate_weights(weights or self.DEFAULT_WEIGHTS)
        assessed = [
            criterion
            for criterion in assessment.criteria
            if criterion.status == "assessed" and criterion.score is not None
        ]
        available_weight = sum(
            active_weights[self._CRITERION_KEYS[criterion.name]] for criterion in assessed
        )
        if available_weight == 0:
            raise ValueError("No scored feasibility criteria are available for calculation.")

        weighted_total = sum(
            criterion.score * active_weights[self._CRITERION_KEYS[criterion.name]]
            for criterion in assessed
        )
        feasibility_score = round(weighted_total / available_weight, 2)
        unknown_count = len(assessment.criteria) - len(assessed)
        explanation = [
            *assessment.explanation,
            (
                f"Weighted feasibility calculation used {len(assessed)} assessed "
                f"criteria; {unknown_count} unknown criteria were excluded rather than "
                "given guessed scores."
            ),
            (
                f"Available evidence weight = {available_weight:.2f}. Weighted total = "
                f"{weighted_total:.2f}. Feasibility score = weighted total ÷ available "
                f"weight = {feasibility_score:.2f}/100."
            ),
            (
                "Because unknown criteria were excluded and the remaining weights were "
                "re-normalized, this score reflects assessed evidence only and should be "
                "read alongside the unknown criteria."
            ),
        ]
        return FeasibilityResult(
            feasibility_score=feasibility_score,
            criteria=assessment.criteria,
            weights=active_weights,
            explanation=explanation,
        )

    def _validate_weights(self, weights: Mapping[str, float]) -> dict[str, float]:
        expected = set(self.DEFAULT_WEIGHTS)
        if set(weights) != expected:
            raise ValueError(
                "Weights must contain exactly: " + ", ".join(sorted(expected))
            )
        if any(weight < 0 for weight in weights.values()):
            raise ValueError("Weights cannot be negative.")
        if abs(sum(weights.values()) - 1) > 0.000001:
            raise ValueError("Weights must add up to 1.0.")
        return dict(weights)

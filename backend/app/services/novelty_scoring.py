"""Transparent, deterministic novelty indicator scoring."""

from __future__ import annotations

from collections.abc import Mapping

from app.models import FeatureComparison, NoveltyResult


class NoveltyScorer:
    """Calculate a configurable novelty indicator from feature comparison rows."""

    DEFAULT_WEIGHTS = {
        "new_objective": 0.20,
        "new_methodology": 0.25,
        "new_technology": 0.15,
        "new_application": 0.20,
        "new_integration": 0.20,
    }

    _COMPONENT_PREFIXES = {
        "new_objective": ("Objective:",),
        "new_methodology": ("Methodology:",),
        "new_technology": ("Technology:",),
        "new_application": ("Application:", "Application / integration"),
        "new_integration": ("Integration:", "Application / integration"),
    }

    def calculate(
        self,
        comparisons: list[FeatureComparison],
        weights: Mapping[str, float] | None = None,
    ) -> NoveltyResult:
        """Calculate a 0-100 indicator using only comparison rows with evidence."""

        active_weights = self._validate_weights(weights or self.DEFAULT_WEIGHTS)
        components = {
            component: self._component_score(comparisons, prefixes)
            for component, prefixes in self._COMPONENT_PREFIXES.items()
        }
        novelty_score = round(
            sum(components[name] * active_weights[name] for name in active_weights), 2
        )

        existing_rows = [row for row in comparisons if row.is_novel is False]
        potentially_distinct_rows = [
            row for row in comparisons if self._is_supported_difference(row)
        ]
        evidence = list(
            dict.fromkeys(
                reference for row in comparisons for reference in row.evidence_refs
            )
        )

        return NoveltyResult(
            novelty_score=novelty_score,
            components=components,
            weights=active_weights,
            novel_elements=[
                f"Potentially distinct {row.feature}: {row.proposed}"
                for row in potentially_distinct_rows
            ],
            existing_elements=[
                f"Direct evidence overlap {row.feature}: {row.proposed}"
                for row in existing_rows
            ],
            similar_elements=[],
            differences=[row.difference for row in comparisons],
            explanation=self._explanation(components, active_weights, novelty_score),
            evidence=evidence,
        )

    def _component_score(
        self, comparisons: list[FeatureComparison], prefixes: tuple[str, ...]
    ) -> float:
        category_rows = [
            row for row in comparisons if row.feature.startswith(prefixes)
        ]
        assessed_rows = [
            row
            for row in category_rows
            if row.is_novel is False or self._is_supported_difference(row)
        ]
        if not assessed_rows:
            return 0.0

        potentially_distinct_count = sum(
            self._is_supported_difference(row) for row in assessed_rows
        )
        return round(100 * potentially_distinct_count / len(assessed_rows), 2)

    @staticmethod
    def _is_supported_difference(row: FeatureComparison) -> bool:
        return row.difference.startswith("No direct text match")

    def _validate_weights(self, weights: Mapping[str, float]) -> dict[str, float]:
        expected = set(self.DEFAULT_WEIGHTS)
        received = set(weights)
        if received != expected:
            raise ValueError(
                "Weights must contain exactly: " + ", ".join(sorted(expected))
            )
        if any(weight < 0 for weight in weights.values()):
            raise ValueError("Weights cannot be negative.")
        if abs(sum(weights.values()) - 1) > 0.000001:
            raise ValueError("Weights must add up to 1.0.")
        return dict(weights)

    @staticmethod
    def _explanation(
        components: dict[str, float], weights: dict[str, float], novelty_score: float
    ) -> str:
        component_text = "; ".join(
            f"{name}={components[name]:.2f} × weight {weights[name]:.2f}"
            for name in weights
        )
        return (
            "The novelty indicator is a deterministic weighted sum of feature "
            "comparison categories. A category receives the percentage of its "
            "assessed rows that are supported direct differences. Direct overlaps "
            "receive 0 for that row; unavailable comparisons receive no points. "
            f"Calculation: {component_text}. Final novelty indicator: {novelty_score:.2f}/100. "
            "This is an evidence-based indicator, not a definitive academic or legal "
            "determination of novelty."
        )

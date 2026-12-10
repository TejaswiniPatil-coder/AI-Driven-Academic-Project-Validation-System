"""Machine-readable, evidence-grounded feature comparison."""

from __future__ import annotations

import re

from app.models import FeatureComparison, ResearchEvidence


class FeatureComparator:
    """Create comparison rows without guessing information missing from evidence."""

    def compare(self, evidence: ResearchEvidence) -> list[FeatureComparison]:
        """Compare objectives, technologies, methods, and explicitly unavailable areas."""

        comparisons = [
            *self._compare_objectives(evidence),
            *self._compare_technologies(evidence),
            *self._compare_methods(evidence),
            self._compare_domain(evidence),
            *self._unavailable_comparisons(),
        ]
        return comparisons

    def _compare_objectives(self, evidence: ResearchEvidence) -> list[FeatureComparison]:
        common_objectives = self._normalized_lookup(evidence.common_objectives)
        return [
            self._comparison_row(
                feature=f"Objective: {objective}",
                proposed=objective,
                existing=(
                    objective
                    if self._normalize_text(objective) in common_objectives
                    else "Not listed in supplied Member 1 common objectives"
                ),
                match=self._normalize_text(objective) in common_objectives,
                evidence_ref="Member 1 common objectives",
            )
            for objective in evidence.project.objectives
        ]

    def _compare_technologies(self, evidence: ResearchEvidence) -> list[FeatureComparison]:
        common_technologies = self._normalized_lookup(evidence.common_technologies)
        return [
            self._comparison_row(
                feature=f"Technology: {technology}",
                proposed=technology,
                existing=(
                    technology
                    if self._normalize_text(technology) in common_technologies
                    else "Not listed in supplied Member 1 common technologies"
                ),
                match=self._normalize_text(technology) in common_technologies,
                evidence_ref="Member 1 common technologies",
            )
            for technology in evidence.project.technologies
        ]

    def _compare_methods(self, evidence: ResearchEvidence) -> list[FeatureComparison]:
        proposal_text = self._normalize_text(
            " ".join(
                [
                    evidence.project.title,
                    evidence.project.description,
                    *evidence.project.objectives,
                    *evidence.project.technologies,
                    *evidence.project.keywords,
                ]
            )
        )
        comparisons: list[FeatureComparison] = []
        for method in evidence.common_methods:
            match = self._normalize_text(method) in proposal_text
            if match:
                comparisons.append(
                    self._comparison_row(
                        feature=f"Methodology: {method}",
                        proposed=method,
                        existing=method,
                        match=True,
                        evidence_ref="Member 1 common methods",
                    )
                )
            else:
                comparisons.append(
                    FeatureComparison(
                        feature=f"Methodology: {method}",
                        proposed="Not explicitly stated in the project proposal",
                        existing=method,
                        difference="Direct comparison unavailable because the proposal does not explicitly name this method.",
                        is_novel=None,
                        evidence_refs=["Member 1 common methods"],
                    )
                )
        return comparisons

    @staticmethod
    def _compare_domain(evidence: ResearchEvidence) -> FeatureComparison:
        return FeatureComparison(
            feature="Domain",
            proposed=evidence.project.domain or "Not supplied in the project proposal",
            existing="No comparable common-domain field is supplied by Member 1",
            difference="Direct domain comparison is unavailable in the current evidence contract.",
            is_novel=None,
            evidence_refs=[],
        )

    @staticmethod
    def _unavailable_comparisons() -> list[FeatureComparison]:
        return [
            FeatureComparison(
                feature="Dataset",
                proposed="Not supplied in the project proposal",
                existing="Not supplied in Member 1 evidence",
                difference="Dataset comparison is unavailable; no dataset fields are present in the current evidence.",
                is_novel=None,
                evidence_refs=[],
            ),
            FeatureComparison(
                feature="Application / integration",
                proposed="Not explicitly supplied in structured project fields",
                existing="Not explicitly supplied in Member 1 common evidence",
                difference="Application or integration comparison is unavailable in the current evidence contract.",
                is_novel=None,
                evidence_refs=[],
            ),
        ]

    @staticmethod
    def _comparison_row(
        *,
        feature: str,
        proposed: str,
        existing: str,
        match: bool,
        evidence_ref: str,
    ) -> FeatureComparison:
        if match:
            difference = "Same direct text match in the supplied Member 1 evidence."
            is_novel = False
        else:
            difference = (
                "No direct text match in the supplied Member 1 evidence; this is "
                "potentially distinct, not confirmed novel."
            )
            is_novel = None
        return FeatureComparison(
            feature=feature,
            proposed=proposed,
            existing=existing,
            difference=difference,
            is_novel=is_novel,
            evidence_refs=[evidence_ref],
        )

    @staticmethod
    def _normalize_text(value: str) -> str:
        return re.sub(r"\s+", " ", value.strip().casefold())

    def _normalized_lookup(self, values: list[str]) -> set[str]:
        return {self._normalize_text(value) for value in values}

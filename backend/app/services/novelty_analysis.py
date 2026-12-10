"""Deterministic, evidence-grounded novelty comparison logic."""

from __future__ import annotations

import re

from app.models import NoveltyAnalysis, ResearchEvidence


class NoveltyAnalyzer:
    """Compare directly supplied Member 1 common elements with a proposal."""

    def analyze(self, evidence: ResearchEvidence) -> NoveltyAnalysis:
        """Identify direct overlaps and potentially distinct proposal elements.

        This is not a definitive academic novelty determination. An element not
        listed in supplied Member 1 evidence is only reported as potentially
        distinct, because the evidence may be incomplete.
        """

        common_objectives = self._normalized_lookup(evidence.common_objectives)
        common_technologies = self._normalized_lookup(evidence.common_technologies)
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

        existing_elements: list[str] = []
        novel_elements: list[str] = []
        similar_elements: list[str] = []
        differences: list[str] = []

        for objective in evidence.project.objectives:
            if self._normalize_text(objective) in common_objectives:
                existing_elements.append(
                    f"Objective already identified by Member 1: {objective}"
                )
            else:
                novel_elements.append(
                    "Potentially distinct objective not listed in supplied "
                    f"common objectives: {objective}"
                )
                differences.append(
                    f"The proposal includes the objective '{objective}', which is not "
                    "listed in Member 1 common objectives."
                )

        for technology in evidence.project.technologies:
            if self._normalize_text(technology) in common_technologies:
                existing_elements.append(
                    f"Technology already identified by Member 1: {technology}"
                )
            else:
                novel_elements.append(
                    "Potentially distinct technology not listed in supplied "
                    f"common technologies: {technology}"
                )
                differences.append(
                    f"The proposal uses '{technology}', which is not listed in "
                    "Member 1 common technologies."
                )

        for method in evidence.common_methods:
            normalized_method = self._normalize_text(method)
            if normalized_method and normalized_method in proposal_text:
                similar_elements.append(
                    "Method appears in both the proposal and Member 1 evidence: "
                    f"{method}"
                )

        evidence_used = self._evidence_references(evidence)
        limitations = self._limitations(evidence)
        explanation = self._build_explanation(
            existing_elements=existing_elements,
            novel_elements=novel_elements,
            similar_elements=similar_elements,
            limitations=limitations,
        )

        return NoveltyAnalysis(
            novel_elements=novel_elements,
            existing_elements=existing_elements,
            similar_elements=similar_elements,
            differences=differences,
            explanation=explanation,
            evidence_used=evidence_used,
            limitations=limitations,
        )

    @staticmethod
    def _normalize_text(value: str) -> str:
        """Make direct text comparisons case-insensitive and whitespace-stable."""

        return re.sub(r"\s+", " ", value.strip().casefold())

    def _normalized_lookup(self, values: list[str]) -> set[str]:
        return {self._normalize_text(value) for value in values}

    @staticmethod
    def _evidence_references(evidence: ResearchEvidence) -> list[str]:
        references = [
            f"Member 1 common objectives: {len(evidence.common_objectives)} supplied",
            f"Member 1 common methods: {len(evidence.common_methods)} supplied",
            f"Member 1 common technologies: {len(evidence.common_technologies)} supplied",
        ]
        references.extend(f"Retrieved paper: {paper.title}" for paper in evidence.similar_papers)
        references.extend(
            f"Retrieved project: {project.name}" for project in evidence.similar_projects
        )
        return references

    @staticmethod
    def _limitations(evidence: ResearchEvidence) -> list[str]:
        limitations = [
            "This is an evidence-based assessment, not a definitive academic or legal "
            "determination of novelty.",
            "Direct text matching is used; differently worded but equivalent "
            "ideas may not be detected as matches.",
        ]
        if not evidence.similar_papers and not evidence.similar_projects:
            limitations.append("No retrieved papers or open-source projects were supplied.")
        if not (
            evidence.common_objectives
            or evidence.common_methods
            or evidence.common_technologies
        ):
            limitations.append(
                "Member 1 supplied no common elements, so overlap evidence is limited."
            )
        return limitations

    @staticmethod
    def _build_explanation(
        *,
        existing_elements: list[str],
        novel_elements: list[str],
        similar_elements: list[str],
        limitations: list[str],
    ) -> str:
        return (
            "The analysis compares project objectives and technologies with the "
            "common elements supplied by Member 1, using direct normalized text "
            f"matching. It found {len(existing_elements)} direct existing elements, "
            f"{len(similar_elements)} direct method similarities, and "
            f"{len(novel_elements)} potentially distinct proposal elements. "
            "Potentially distinct means the element was not listed in the supplied "
            "evidence; it does not prove novelty. "
            f"Limitations recorded: {len(limitations)}."
        )

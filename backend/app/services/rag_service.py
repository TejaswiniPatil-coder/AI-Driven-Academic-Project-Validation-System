"""Small evidence-grounded RAG layer with an LLM-optional fallback."""

from __future__ import annotations

from collections.abc import Callable

from app.models import FeasibilityResult, NoveltyResult, RagResult, ResearchEvidence


class RagService:
    """Retrieve supplied evidence, build a constrained prompt, and produce reasoning."""

    def reason(
        self,
        evidence: ResearchEvidence,
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        llm_generator: Callable[[str], str] | None = None,
        use_configured_llm: bool = False,
    ) -> RagResult:
        """Create evidence-grounded reasoning; use fallback when no LLM is configured."""

        context, evidence_used = self.build_context(evidence, novelty, feasibility)
        prompt = self.build_prompt(context)
        limitations = [
            "Reasoning is limited to the supplied Member 1 evidence and structured "
            "analysis results.",
            "This is AI-assisted decision support, not a definitive academic or legal "
            "determination of originality or novelty.",
        ]
        active_generator = llm_generator
        if active_generator is None and use_configured_llm:
            from app.services.llm_service import llm_service

            if llm_service.is_configured():
                active_generator = llm_service.generate_text

        if active_generator is not None:
            try:
                return RagResult(
                    reasoning=active_generator(prompt),
                    evidence_used=evidence_used,
                    context=context,
                    mode="llm",
                    limitations=limitations,
                )
            except Exception as exc:
                limitations.append(f"External LLM unavailable ({exc}); fallback mode used.")

        return RagResult(
            reasoning=self._fallback_reasoning(novelty, feasibility, evidence_used),
            evidence_used=evidence_used,
            context=context,
            mode="fallback",
            limitations=[
                *limitations,
                "Deterministic evidence summary mode was used.",
            ],
        )

    def build_context(
        self,
        evidence: ResearchEvidence,
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
    ) -> tuple[str, list[str]]:
        """Select highest supplied-similarity records and format evidence context."""

        papers = sorted(
            evidence.similar_papers,
            key=lambda paper: paper.similarity_score if paper.similarity_score is not None else -1,
            reverse=True,
        )[:3]
        projects = sorted(
            evidence.similar_projects,
            key=lambda project: project.similarity_score
            if project.similarity_score is not None
            else -1,
            reverse=True,
        )[:3]
        paper_lines = [
            f"- Paper: {paper.title}; supplied similarity: {paper.similarity_score}; "
            f"abstract: {paper.abstract or 'unavailable'}"
            for paper in papers
        ]
        project_lines = [
            f"- Project: {project.name}; supplied similarity: {project.similarity_score}; "
            f"description: {project.description or 'unavailable'}"
            for project in projects
        ]
        context = "\n".join(
            [
                "PROJECT",
                f"Title: {evidence.project.title}",
                f"Description: {evidence.project.description}",
                f"Objectives: {', '.join(evidence.project.objectives) or 'unavailable'}",
                f"Technologies: {', '.join(evidence.project.technologies) or 'unavailable'}",
                "MEMBER 1 RESEARCH EVIDENCE",
                *(paper_lines or ["- No retrieved papers supplied."]),
                *(project_lines or ["- No retrieved projects supplied."]),
                "STRUCTURED ANALYSIS",
                f"Novelty indicator: {novelty.novelty_score}/100",
                f"Novelty explanation: {novelty.explanation}",
                f"Feasibility score: {feasibility.feasibility_score if feasibility.feasibility_score is not None else 'unavailable'}",
                "Feasibility explanation: " + " ".join(feasibility.explanation),
            ]
        )
        evidence_used = [
            *(f"Paper: {paper.title}" for paper in papers),
            *(f"Project: {project.name}" for project in projects),
            "NoveltyResult from deterministic scoring",
            "FeasibilityResult from deterministic scoring",
        ]
        return context, evidence_used

    @staticmethod
    def build_prompt(context: str) -> str:
        """Build explicit grounding instructions for a future configured LLM."""

        return (
            "You are an evidence-grounded project-validation assistant. Use only the "
            "context below. Do not invent papers, repositories, URLs, similarity scores, "
            "datasets, or findings. Clearly distinguish supplied evidence from your "
            "reasoning. Name the evidence used. If evidence is insufficient, say so. "
            "Do not present novelty as a definitive academic or legal conclusion.\n\n"
            f"CONTEXT\n{context}"
        )

    @staticmethod
    def _fallback_reasoning(
        novelty: NoveltyResult, feasibility: FeasibilityResult, evidence_used: list[str]
    ) -> str:
        sources = "; ".join(evidence_used[:3]) or "No retrieved research records supplied"
        feasibility_text = (
            f"The current feasibility score is {feasibility.feasibility_score}/100."
            if feasibility.feasibility_score is not None
            else "No overall feasibility score is currently available."
        )
        return (
            f"Evidence used: {sources}. Reasoning: the deterministic novelty indicator "
            f"is {novelty.novelty_score}/100. {feasibility_text} "
            "This summary uses only the supplied structured evidence and does not claim "
            "a definitive novelty or originality finding."
        )

"""Presentation-only HTML dashboard built from validation outputs."""

from __future__ import annotations

from html import escape

from app.models import (
    DecisionResult,
    ExplainabilityResult,
    ProjectProposal,
    ResearchEvidence,
    RoadmapResult,
    ScoreExplanation,
)


class DashboardService:
    """Render existing typed outputs without generating scores, decisions, or roadmaps."""

    def render(
        self,
        project: ProjectProposal,
        evidence: ResearchEvidence,
        explainability: ExplainabilityResult,
        decision: DecisionResult,
        roadmap: RoadmapResult,
    ) -> str:
        """Return a self-contained HTML dashboard suitable for API response."""

        return "\n".join(
            [
                "<!doctype html>",
                '<html lang="en">',
                "<head>",
                '<meta charset="utf-8">',
                '<meta name="viewport" content="width=device-width, initial-scale=1">',
                f"<title>Project Validation Dashboard — {self._text(project.title)}</title>",
                "<style>",
                "body{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:0 auto;padding:24px;color:#0f172a;background:#f8fafc}",
                "section{background:#fff;border-radius:10px;padding:20px;margin:16px 0;box-shadow:0 1px 3px rgba(0,0,0,0.1)}",
                "h1,h2,h3{margin-top:0}.scores{display:flex;gap:12px;flex-wrap:wrap}.score{padding:14px;border-radius:8px;background:#f1f5f9;min-width:180px}",
                ".label{font-size:.85rem;color:#64748b}.unavailable{color:#b45309;font-style:italic}.decision{font-weight:bold;color:#0284c7}",
                "ul{margin-top:6px}.phase{border-left:4px solid #3b82f6;padding-left:14px;margin:18px 0}.muted{color:#64748b}",
                "</style>",
                "</head>",
                "<body>",
                "<h1>AI-Driven Academic Project Validation Framework</h1>",
                f"<h2>{self._text(project.title)}</h2>",
                self._project_section(project),
                self._validation_section(explainability, decision),
                self._why_section(explainability, decision),
                self._roadmap_section(roadmap),
                self._evidence_section(evidence),
                "</body>",
                "</html>",
            ]
        )

    def _project_section(self, project: ProjectProposal) -> str:
        return "\n".join(
            [
                "<section><h2>Project Information</h2>",
                f"<p><strong>Title:</strong> {self._text(project.title)}</p>",
                f"<p><strong>Description:</strong> {self._text(project.description)}</p>",
                f"<h3>Objectives</h3>{self._list(project.objectives)}",
                f"<h3>Technologies</h3>{self._list(project.technologies)}",
                "</section>",
            ]
        )

    def _validation_section(
        self, explainability: ExplainabilityResult, decision: DecisionResult
    ) -> str:
        orig_card = ""
        if decision.originality_score is not None:
            orig_card = self._score_card("Originality Screening", decision.originality_score)

        return "\n".join(
            [
                "<section><h2>Validation Results</h2><div class=\"scores\">",
                orig_card,
                self._score_card("Novelty", explainability.novelty.score),
                self._score_card("Feasibility", explainability.feasibility.score),
                (
                    '<div class="score"><div class="label">Final Recommendation</div>'
                    f'<div class="decision">{self._text(decision.recommendation)}</div></div>'
                ),
                "</div></section>",
            ]
        )

    def _why_section(
        self, explainability: ExplainabilityResult, decision: DecisionResult
    ) -> str:
        return "\n".join(
            [
                "<section><h2>Analytical Rationale</h2>",
                self._explanation_section(explainability.novelty),
                self._explanation_section(explainability.feasibility),
                "<h3>Final Decision Reasons</h3>",
                self._list(decision.reasons),
                "<h3>Considerations & Limitations</h3>",
                self._list(decision.unknown_factors),
                "</section>",
            ]
        )

    def _roadmap_section(self, roadmap: RoadmapResult) -> str:
        if not roadmap.phases:
            phase_html = '<p class="unavailable">Unavailable</p>'
        else:
            phase_html = "\n".join(
                "\n".join(
                    [
                        f'<article class="phase"><h3>{self._text(phase.phase)}</h3>',
                        f"<p><strong>Objective:</strong> {self._text(phase.objective)}</p>",
                        f"<p><strong>Duration:</strong> {self._value(phase.estimated_duration)}</p>",
                        f"<h4>Tasks</h4>{self._list(phase.tasks)}",
                        f"<h4>Deliverables</h4>{self._list(phase.deliverables)}",
                        f"<h4>Dependencies</h4>{self._list(phase.dependencies, empty_text='None (initial phase)' if idx == 0 else 'Unavailable')}",
                        f"<h4>Technologies</h4>{self._list(phase.technologies, empty_text='None required in this planning phase' if idx < 2 else 'Unavailable')}",
                        f"<h4>Risks / Considerations</h4>{self._list(phase.risks)}",
                        f"<h4>Unknown Factors</h4>{self._list(phase.unknown_factors)}",
                        "</article>",
                    ]
                )
                for idx, phase in enumerate(roadmap.phases)
            )
        return "\n".join(
            [
                "<section><h2>Implementation Roadmap</h2>",
                f"<p class=\"muted\">{self._text(roadmap.objective)}</p>",
                phase_html,
                "</section>",
            ]
        )

    def _evidence_section(self, evidence: ResearchEvidence) -> str:
        records = [
            *(f"Paper: {paper.title}" for paper in evidence.similar_papers),
            *(f"Project: {project.name}" for project in evidence.similar_projects),
        ]
        return "\n".join(
            [
                "<section><h2>Research & Validation Evidence</h2>",
                f"<p><strong>Evidence source:</strong> {self._text(evidence.evidence_source)}</p>",
                self._list(records),
                "</section>",
            ]
        )

    def _explanation_section(self, explanation: ScoreExplanation) -> str:
        return "\n".join(
            [
                f"<h3>{self._text(explanation.score_name)}</h3>",
                f"<p>{self._text(explanation.why)}</p>",
                "<h4>Positive Factors</h4>",
                self._list(explanation.positive_factors),
                "<h4>Negative Factors</h4>",
                self._list(explanation.negative_factors),
                "<h4>Evidence</h4>",
                self._list(explanation.evidence),
                "<h4>Unknown Factors</h4>",
                self._list(explanation.unknown_factors),
            ]
        )

    @staticmethod
    def _score_card(name: str, score: float | None) -> str:
        value = "Unavailable" if score is None else f"{score:.2f}/100"
        css_class = "unavailable" if score is None else ""
        return (
            f'<div class="score"><div class="label">{escape(name)}</div>'
            f'<div class="{css_class}">{value}</div></div>'
        )

    @staticmethod
    def _list(values: list[str], empty_text: str = "Unavailable") -> str:
        if not values:
            css = "muted" if empty_text != "Unavailable" else "unavailable"
            return f'<p class="{css}">{escape(empty_text)}</p>'
        return "<ul>" + "".join(f"<li>{escape(value)}</li>" for value in values) + "</ul>"

    @staticmethod
    def _value(value: str | None) -> str:
        return '<span class="unavailable">Unavailable</span>' if value is None else escape(value)

    @staticmethod
    def _text(value: str) -> str:
        return escape(value)

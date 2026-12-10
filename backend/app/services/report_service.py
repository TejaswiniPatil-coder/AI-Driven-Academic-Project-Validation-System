"""ReportLab PDF reporting from validation outputs."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.models import (
    DecisionResult,
    ExplainabilityResult,
    FeatureComparison,
    FeasibilityResult,
    NoveltyResult,
    ProjectProposal,
    ResearchEvidence,
    RoadmapResult,
    ScoreExplanation,
)


class ReportService:
    """Create a static academic-style PDF without recalculating prior results."""

    def generate(
        self,
        output_path: str | Path,
        project: ProjectProposal,
        evidence: ResearchEvidence,
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        explainability: ExplainabilityResult,
        decision: DecisionResult,
        roadmap: RoadmapResult,
        feature_comparisons: list[FeatureComparison] | None = None,
        dashboard_html: str | None = None,
    ) -> Path:
        """Write a report using supplied outputs only and return its path."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        styles = self._styles()
        document = SimpleDocTemplate(
            str(path),
            pagesize=A4,
            rightMargin=0.65 * inch,
            leftMargin=0.65 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.65 * inch,
            title="Project Validation Report",
            author="AI-Driven Academic Project Validation Framework",
        )
        story = [
            Paragraph("AI-DRIVEN ACADEMIC PROJECT VALIDATION REPORT", styles["Title"]),
            Paragraph(self._text(project.title), styles["Subtitle"]),
            Spacer(1, 14),
            *self._project_information(project, styles),
            *self._research_evidence(evidence, styles),
            *self._novelty_section(novelty, explainability.novelty, feature_comparisons or [], styles),
            *self._feasibility_section(feasibility, explainability.feasibility, styles),
            PageBreak(),
            *self._explainability_section(explainability, styles),
            *self._decision_section(decision, styles),
            *self._roadmap_section(roadmap, styles),
            *self._dashboard_summary(dashboard_html, styles),
            *self._limitations_section(feasibility, decision, roadmap, styles),
        ]
        document.build(story, onFirstPage=self._footer, onLaterPages=self._footer)
        return path

    def _project_information(self, project: ProjectProposal, styles: dict) -> list:
        return [
            self._heading("Project Information", styles),
            self._table(
                [
                    ["Title", project.title],
                    ["Description", project.description],
                    ["Domain", project.domain or "Unavailable"],
                    ["Objectives", self._joined(project.objectives)],
                    ["Technologies", self._joined(project.technologies)],
                    ["Keywords", self._joined(project.keywords)],
                ],
                styles,
            ),
            Spacer(1, 10),
        ]

    def _research_evidence(self, evidence: ResearchEvidence, styles: dict) -> list:
        records = [f"Evidence source: {evidence.evidence_source}"]
        records.extend(
            self._paper_line(paper.title, paper.authors, paper.year, paper.source, paper.url, paper.similarity_score)
            for paper in evidence.similar_papers[:8]
        )
        records.extend(
            self._project_line(project.name, project.description, project.url, project.similarity_score)
            for project in evidence.similar_projects[:8]
        )
        records.extend(f"Common objective: {item}" for item in evidence.common_objectives)
        records.extend(f"Common method: {item}" for item in evidence.common_methods)
        records.extend(f"Common technology: {item}" for item in evidence.common_technologies)
        return [self._heading("Research & Evidence Summary", styles), *self._bullets(records, styles)]

    def _novelty_section(
        self,
        novelty: NoveltyResult,
        explanation: ScoreExplanation,
        comparisons: list[FeatureComparison],
        styles: dict,
    ) -> list:
        elements = [
            self._heading("Novelty Analysis", styles),
            self._score_table("Novelty indicator", novelty.novelty_score, styles),
            Paragraph(self._text(explanation.why), styles["BodyText"]),
            *self._labelled_bullets("Positive factors", explanation.positive_factors, styles),
            *self._labelled_bullets("Negative factors", explanation.negative_factors, styles),
            *self._labelled_bullets("Supporting evidence", explanation.evidence[:8], styles),
            *self._labelled_bullets("Limitations", explanation.unknown_factors, styles),
        ]
        if comparisons:
            rows = [["Feature", "Proposed", "Existing", "Status"]]
            rows.extend(
                [
                    comparison.feature,
                    comparison.proposed or "Unavailable",
                    comparison.existing or "Unavailable",
                    "Not novel" if comparison.is_novel is False else "Potentially distinct" if comparison.is_novel is None else "Novel",
                ]
                for comparison in comparisons[:10]
            )
            elements.extend([Paragraph("Feature-Level Comparison", styles["Heading3"]), self._table(rows, styles)])
        return elements

    def _feasibility_section(
        self, feasibility: FeasibilityResult, explanation: ScoreExplanation, styles: dict
    ) -> list:
        rows = [["Criterion", "Score", "Status", "Reason"]]
        rows.extend(
            [
                criterion.name,
                self._score(criterion.score),
                criterion.status,
                criterion.reason,
            ]
            for criterion in feasibility.criteria
        )
        return [
            self._heading("Feasibility Analysis", styles),
            self._score_table("Feasibility score", feasibility.feasibility_score, styles),
            Paragraph(self._text(explanation.why), styles["BodyText"]),
            self._table(rows, styles) if feasibility.criteria else Paragraph("Criteria: Unavailable", styles["BodyText"]),
            *self._labelled_bullets("Risks / negative factors", explanation.negative_factors, styles),
            *self._labelled_bullets("Unknown factors", explanation.unknown_factors, styles),
        ]

    def _explainability_section(self, explainability: ExplainabilityResult, styles: dict) -> list:
        elements = [self._heading("Explainable AI Summary", styles)]
        for card in (explainability.novelty, explainability.feasibility):
            elements.extend(
                [
                    Paragraph(self._text(card.score_name), styles["Heading3"]),
                    Paragraph(self._text(card.why), styles["BodyText"]),
                    *self._labelled_bullets("Positive factors", card.positive_factors, styles),
                    *self._labelled_bullets("Negative factors", card.negative_factors, styles),
                    *self._labelled_bullets("Evidence", card.evidence[:5], styles),
                    *self._labelled_bullets("Unknown factors", card.unknown_factors, styles),
                ]
            )
        return elements

    def _decision_section(self, decision: DecisionResult, styles: dict) -> list:
        factor_lines = [f"{name}: {self._joined(values)}" for name, values in decision.factors.items()]
        table_rows = [["Recommendation", decision.recommendation]]
        if decision.originality_score is not None:
            table_rows.append(["Originality screening", self._score(decision.originality_score)])
        table_rows.extend([
            ["Novelty score", self._score(decision.novelty_score)],
            ["Feasibility score", self._score(decision.feasibility_score)],
            ["Overall score", self._score(decision.overall_score)],
        ])
        return [
            self._heading("Final Decision & Academic Recommendation", styles),
            self._table(table_rows, styles),
            *self._labelled_bullets("Decision Reasons", decision.reasons, styles),
            *self._labelled_bullets("Factors", factor_lines, styles),
            *self._labelled_bullets("Evidence", decision.evidence[:8], styles),
            *self._labelled_bullets("Prerequisites / Considerations", decision.unknown_factors, styles),
        ]

    def _roadmap_section(self, roadmap: RoadmapResult, styles: dict) -> list:
        elements = [
            self._heading("Implementation Roadmap", styles),
            Paragraph(self._text(roadmap.objective), styles["BodyText"]),
            *self._labelled_bullets("Dependency flow", roadmap.dependency_flow, styles),
        ]
        if not roadmap.phases:
            return [*elements, Paragraph("Roadmap phases: Unavailable", styles["BodyText"])]
        for idx, phase in enumerate(roadmap.phases):
            elements.extend(
                [
                    Paragraph(self._text(phase.phase), styles["Heading3"]),
                    Paragraph(f"Objective: {self._text(phase.objective)}", styles["BodyText"]),
                    Paragraph(f"Duration: {self._score_text(phase.estimated_duration)}", styles["BodyText"]),
                    *self._labelled_bullets("Tasks", phase.tasks, styles),
                    *self._labelled_bullets("Deliverables", phase.deliverables, styles),
                    *self._labelled_bullets(
                        "Dependencies",
                        phase.dependencies,
                        styles,
                        empty_text="None (initial phase)" if idx == 0 else "Unavailable",
                    ),
                    *self._labelled_bullets(
                        "Technologies",
                        phase.technologies,
                        styles,
                        empty_text="None required in this planning phase" if idx < 2 else "Unavailable",
                    ),
                    *self._labelled_bullets("Risks / considerations", phase.risks, styles),
                    *self._labelled_bullets("Unknown factors", phase.unknown_factors, styles),
                ]
            )
        return elements

    def _dashboard_summary(self, dashboard_html: str | None, styles: dict) -> list:
        summary = (
            "Interactive dashboard rendering is available via the framework interface."
            if dashboard_html
            else "Generated directly from structured validation outputs."
        )
        return [self._heading("Validation Framework Note", styles), Paragraph(summary, styles["BodyText"])]

    def _limitations_section(
        self,
        feasibility: FeasibilityResult,
        decision: DecisionResult,
        roadmap: RoadmapResult,
        styles: dict,
    ) -> list:
        limitations = [
            *decision.unknown_factors,
            *roadmap.unknown_factors,
            *(criterion.reason for criterion in feasibility.criteria if criterion.status == "unknown"),
        ]
        return [self._heading("Limitations & Evaluation Guidance", styles), *self._bullets(list(dict.fromkeys(limitations)), styles)]

    @staticmethod
    def _styles() -> dict:
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(name="Subtitle", parent=styles["Heading2"], alignment=TA_CENTER, spaceAfter=12))
        styles["Title"].alignment = TA_CENTER
        styles["Title"].textColor = colors.HexColor("#1F4E79")
        styles["Heading2"].textColor = colors.HexColor("#1F4E79")
        styles["Heading2"].spaceBefore = 14
        styles["Heading3"].textColor = colors.HexColor("#365F91")
        styles["BodyText"].leading = 14
        return styles

    @staticmethod
    def _heading(text: str, styles: dict) -> Paragraph:
        return Paragraph(ReportService._text(text), styles["Heading2"])

    @staticmethod
    def _bullets(values: list[str], styles: dict, empty_text: str = "Unavailable") -> list:
        if not values:
            return [Paragraph(ReportService._text(empty_text), styles["BodyText"])]
        return [
            ListFlowable(
                [ListItem(Paragraph(ReportService._text(value), styles["BodyText"])) for value in values],
                bulletType="bullet",
                leftIndent=18,
            ),
            Spacer(1, 6),
        ]

    @staticmethod
    def _labelled_bullets(
        label: str, values: list[str], styles: dict, empty_text: str = "Unavailable"
    ) -> list:
        return [
            Paragraph(label, styles["Heading3"]),
            *ReportService._bullets(values, styles, empty_text=empty_text),
        ]

    @staticmethod
    def _table(rows: list[list[str]], styles: dict) -> Table:
        formatted = [
            [Paragraph(ReportService._text(str(cell)), styles["BodyText"]) for cell in row]
            for row in rows
        ]
        table = Table(formatted, colWidths=[1.35 * inch, 5.7 * inch] if len(rows[0]) == 2 else None, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#AAB7C4")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        return table

    @staticmethod
    def _score_table(label: str, score: float | None, styles: dict) -> Table:
        return ReportService._table([[label, ReportService._score(score)]], styles)

    @staticmethod
    def _paper_line(title: str, authors: list[str], year: int | None, source: str | None, url: object, similarity: float | None) -> str:
        return "; ".join(
            [
                f"Paper: {title}",
                f"Authors: {ReportService._joined(authors)}",
                f"Year: {year if year is not None else 'Unavailable'}",
                f"Source: {source or 'Academic'}",
                f"URL: {url or 'Unavailable'}",
                f"Similarity: {ReportService._score(similarity, scale=1)}",
            ]
        )

    @staticmethod
    def _project_line(name: str, description: str | None, url: object, similarity: float | None) -> str:
        return "; ".join(
            [
                f"Repository: {name}",
                f"Description: {description or 'Unavailable'}",
                f"URL: {url or 'Unavailable'}",
                f"Similarity: {ReportService._score(similarity, scale=1)}",
            ]
        )

    @staticmethod
    def _joined(values: list[str]) -> str:
        return ", ".join(values) if values else "Unavailable"

    @staticmethod
    def _score(score: float | None, scale: int = 100) -> str:
        return "Unavailable" if score is None else f"{score:.2f}/{scale}"

    @staticmethod
    def _score_text(value: str | None) -> str:
        return "Unavailable" if value is None else value

    @staticmethod
    def _text(value: str) -> str:
        return escape(
            value.replace("—", "-").replace("–", "-").replace("−", "-").replace("×", "x")
        )

    @staticmethod
    def _footer(canvas: object, document: object) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#526070"))
        canvas.drawRightString(A4[0] - 0.65 * inch, 0.4 * inch, f"Page {document.page}")
        canvas.restoreState()

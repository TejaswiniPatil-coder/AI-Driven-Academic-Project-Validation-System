"""SQLAlchemy + pgvector ORM models for the Academic Project Validation Framework."""

from __future__ import annotations

from datetime import datetime

from app.config import settings
from app.db.database import Base, PGVECTOR_AVAILABLE, SQLALCHEMY_AVAILABLE

if SQLALCHEMY_AVAILABLE:
    from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
    from sqlalchemy.orm import Mapped, mapped_column, relationship

    if PGVECTOR_AVAILABLE:
        from pgvector.sqlalchemy import Vector

        def _embedding_column():
            return mapped_column(Vector(settings.VECTOR_DIMENSION), nullable=True)

    else:

        def _embedding_column():
            return mapped_column(JSON, nullable=True)

    class ProjectRecord(Base):
        __tablename__ = "projects"

        id: Mapped[str] = mapped_column(String(64), primary_key=True)
        title: Mapped[str] = mapped_column(String(500), nullable=False)
        created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
        updated_at: Mapped[datetime] = mapped_column(
            DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
        )

        description_rel = relationship(
            "ProjectDescriptionRecord",
            back_populates="project",
            uselist=False,
            cascade="all, delete-orphan",
        )
        understanding_rel = relationship(
            "ProjectUnderstandingRecord",
            back_populates="project",
            uselist=False,
            cascade="all, delete-orphan",
        )
        embedding_rel = relationship(
            "ProjectEmbeddingRecord",
            back_populates="project",
            uselist=False,
            cascade="all, delete-orphan",
        )
        papers_rel = relationship(
            "ResearchPaperRecord",
            cascade="all, delete-orphan",
        )
        repos_rel = relationship(
            "GitHubRepoRecord",
            cascade="all, delete-orphan",
        )
        similarity_rel = relationship(
            "SimilarityResultRecord",
            cascade="all, delete-orphan",
        )
        originality_rel = relationship(
            "OriginalityNoveltyRecord",
            uselist=False,
            cascade="all, delete-orphan",
        )
        feasibility_rel = relationship(
            "FeasibilityResultRecord",
            uselist=False,
            cascade="all, delete-orphan",
        )
        decision_rel = relationship(
            "ValidationDecisionRecord",
            uselist=False,
            cascade="all, delete-orphan",
        )
        history_rel = relationship(
            "AnalysisHistoryRecord",
            uselist=False,
            cascade="all, delete-orphan",
        )

    class ProjectDescriptionRecord(Base):
        __tablename__ = "project_descriptions"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        project_id: Mapped[str] = mapped_column(
            String(64), ForeignKey("projects.id", ondelete="CASCADE"), unique=True, index=True
        )
        description: Mapped[str] = mapped_column(Text, nullable=False)
        problem_statement: Mapped[str | None] = mapped_column(Text, nullable=True)
        objectives: Mapped[str | None] = mapped_column(Text, nullable=True)
        methodology: Mapped[str | None] = mapped_column(Text, nullable=True)
        technologies: Mapped[str | None] = mapped_column(Text, nullable=True)
        dataset: Mapped[str | None] = mapped_column(Text, nullable=True)
        expected_outcome: Mapped[str | None] = mapped_column(Text, nullable=True)
        application_area: Mapped[str | None] = mapped_column(Text, nullable=True)
        keywords: Mapped[str | None] = mapped_column(Text, nullable=True)
        abstract: Mapped[str | None] = mapped_column(Text, nullable=True)

        project = relationship("ProjectRecord", back_populates="description_rel")

    class ProjectUnderstandingRecord(Base):
        __tablename__ = "project_understandings"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        project_id: Mapped[str] = mapped_column(
            String(64), ForeignKey("projects.id", ondelete="CASCADE"), unique=True, index=True
        )
        domain: Mapped[str | None] = mapped_column(String(255), nullable=True)
        main_task: Mapped[str | None] = mapped_column(String(255), nullable=True)
        problem: Mapped[str | None] = mapped_column(Text, nullable=True)
        extracted_keywords: Mapped[list | None] = mapped_column(JSON, nullable=True)
        extracted_concepts: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        canonical_representation: Mapped[str | None] = mapped_column(Text, nullable=True)
        understanding_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

        project = relationship("ProjectRecord", back_populates="understanding_rel")

    class ProjectEmbeddingRecord(Base):
        __tablename__ = "project_embeddings"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        project_id: Mapped[str] = mapped_column(
            String(64), ForeignKey("projects.id", ondelete="CASCADE"), unique=True, index=True
        )
        model_name: Mapped[str] = mapped_column(
            String(128), default=settings.EMBEDDING_MODEL
        )
        vector_dimension: Mapped[int] = mapped_column(
            Integer, default=settings.VECTOR_DIMENSION
        )
        embedding = _embedding_column()
        created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

        project = relationship("ProjectRecord", back_populates="embedding_rel")

    class ResearchPaperRecord(Base):
        __tablename__ = "research_papers"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        project_id: Mapped[str] = mapped_column(
            String(64), ForeignKey("projects.id", ondelete="CASCADE"), index=True
        )
        doc_id: Mapped[str] = mapped_column(String(64), index=True)
        title: Mapped[str] = mapped_column(Text, nullable=False)
        normalized_title: Mapped[str] = mapped_column(String(512), index=True)
        authors: Mapped[list | None] = mapped_column(JSON, nullable=True)
        abstract: Mapped[str | None] = mapped_column(Text, nullable=True)
        year: Mapped[int | None] = mapped_column(Integer, nullable=True)
        venue: Mapped[str | None] = mapped_column(String(500), nullable=True)
        url: Mapped[str | None] = mapped_column(Text, nullable=True)
        doi: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
        external_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
        source: Mapped[str] = mapped_column(String(64), default="academic")
        citation_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
        embedding = _embedding_column()
        retrieved_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    class GitHubRepoRecord(Base):
        __tablename__ = "github_repositories"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        project_id: Mapped[str] = mapped_column(
            String(64), ForeignKey("projects.id", ondelete="CASCADE"), index=True
        )
        repo_id: Mapped[str] = mapped_column(String(64), index=True)
        name: Mapped[str] = mapped_column(String(255), nullable=False)
        full_name: Mapped[str] = mapped_column(String(255), index=True)
        owner: Mapped[str | None] = mapped_column(String(255), nullable=True)
        description: Mapped[str | None] = mapped_column(Text, nullable=True)
        url: Mapped[str | None] = mapped_column(Text, nullable=True)
        stars: Mapped[int] = mapped_column(Integer, default=0)
        language: Mapped[str | None] = mapped_column(String(100), nullable=True)
        topics: Mapped[list | None] = mapped_column(JSON, nullable=True)
        source: Mapped[str] = mapped_column(String(64), default="github")
        embedding = _embedding_column()
        retrieved_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    class SimilarityResultRecord(Base):
        __tablename__ = "similarity_results"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        project_id: Mapped[str] = mapped_column(
            String(64), ForeignKey("projects.id", ondelete="CASCADE"), index=True
        )
        item_type: Mapped[str] = mapped_column(String(32))  # "paper" or "repo"
        item_ref_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
        item_title: Mapped[str] = mapped_column(Text, nullable=False)
        similarity_score: Mapped[float] = mapped_column(Float, default=0.0)
        composite_rank: Mapped[float] = mapped_column(Float, default=0.0)
        overlap_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    class OriginalityNoveltyRecord(Base):
        __tablename__ = "originality_novelty_results"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        project_id: Mapped[str] = mapped_column(
            String(64), ForeignKey("projects.id", ondelete="CASCADE"), unique=True, index=True
        )
        originality_score: Mapped[float] = mapped_column(Float, nullable=False)
        overlap_score: Mapped[float] = mapped_column(Float, nullable=False)
        indicator: Mapped[str] = mapped_column(String(64), nullable=False)
        novelty_score: Mapped[float | None] = mapped_column(Float, nullable=True)
        novelty_components: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        feature_comparisons: Mapped[list | None] = mapped_column(JSON, nullable=True)
        originality_payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    class FeasibilityResultRecord(Base):
        __tablename__ = "feasibility_results"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        project_id: Mapped[str] = mapped_column(
            String(64), ForeignKey("projects.id", ondelete="CASCADE"), unique=True, index=True
        )
        feasibility_score: Mapped[float | None] = mapped_column(Float, nullable=True)
        criteria_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
        weights_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        explanation_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
        created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    class ValidationDecisionRecord(Base):
        __tablename__ = "validation_decisions"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        project_id: Mapped[str] = mapped_column(
            String(64), ForeignKey("projects.id", ondelete="CASCADE"), unique=True, index=True
        )
        overall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
        recommendation: Mapped[str] = mapped_column(String(64), nullable=False)
        reasons_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
        factors_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        unknown_factors_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
        rag_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        llm_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        explainability_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        agents_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
        roadmap_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
        created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    class AnalysisHistoryRecord(Base):
        __tablename__ = "analysis_history"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        project_id: Mapped[str] = mapped_column(
            String(64), ForeignKey("projects.id", ondelete="CASCADE"), unique=True, index=True
        )
        project_title: Mapped[str] = mapped_column(String(500), nullable=False)
        originality_score: Mapped[float] = mapped_column(Float, nullable=False)
        novelty_score: Mapped[float | None] = mapped_column(Float, nullable=True)
        feasibility_score: Mapped[float | None] = mapped_column(Float, nullable=True)
        overall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
        recommendation: Mapped[str | None] = mapped_column(String(64), nullable=True)
        pipeline_duration_seconds: Mapped[float] = mapped_column(Float, default=0.0)
        has_pdf_report: Mapped[bool] = mapped_column(Boolean, default=False)
        has_html_dashboard: Mapped[bool] = mapped_column(Boolean, default=False)
        analysis_response_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        evidence_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        validation_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

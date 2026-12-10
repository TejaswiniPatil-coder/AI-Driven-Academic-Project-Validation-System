"""Unified persistence repository (PostgreSQL primary with JSON fallback)."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.config import settings
from app.db.database import SQLALCHEMY_AVAILABLE, get_db_status, get_session, init_db
from app.services.storage_service import (
    list_saved_analyses as list_json_analyses,
    load_json_artifact,
    load_projects_store,
    save_analysis_artifacts,
    save_projects_store,
)

logger = logging.getLogger(__name__)


def _normalize_title(title: str) -> str:
    t = (title or "").lower().strip()
    t = re.sub(r"[^\w\s]", "", t)
    return re.sub(r"\s+", " ", t)[:500]


class ProjectRepository:
    """Persist and retrieve projects and validation results using PostgreSQL or JSON fallback."""

    def load_all_projects(self) -> Dict[str, Dict[str, Any]]:
        """Load projects from PostgreSQL when connected, otherwise from JSON store."""
        status = get_db_status()
        if not status.get("initialized") and settings.USE_POSTGRES and SQLALCHEMY_AVAILABLE:
            init_db()
            status = get_db_status()
        if not status["postgres_connected"] or not SQLALCHEMY_AVAILABLE:
            return load_projects_store()

        from app.db.models import ProjectRecord

        result: Dict[str, Dict[str, Any]] = {}
        try:
            with get_session() as session:
                if session is None:
                    return load_projects_store()
                records = session.query(ProjectRecord).all()
                for rec in records:
                    desc = rec.description_rel
                    und = rec.understanding_rel
                    emb = rec.embedding_rel
                    emb_vec = None
                    if emb is not None and emb.embedding is not None:
                        emb_vec = [float(x) for x in emb.embedding]

                    result[rec.id] = {
                        "id": rec.id,
                        "title": rec.title,
                        "description": desc.description if desc else "",
                        "problem_statement": desc.problem_statement if desc else None,
                        "objectives": desc.objectives if desc else None,
                        "methodology": desc.methodology if desc else None,
                        "technologies": desc.technologies if desc else None,
                        "dataset": desc.dataset if desc else None,
                        "expected_outcome": desc.expected_outcome if desc else None,
                        "application_area": desc.application_area if desc else None,
                        "keywords": desc.keywords if desc else None,
                        "abstract": desc.abstract if desc else None,
                        "domain": und.domain if und else None,
                        "extracted_keywords": und.extracted_keywords if und else None,
                        "extracted_concepts": und.extracted_concepts if und else None,
                        "canonical_representation": und.canonical_representation if und else None,
                        "understanding": und.understanding_json if und else None,
                        "embedding": emb_vec,
                        "created_at": rec.created_at,
                        "updated_at": rec.updated_at,
                    }
            return result
        except Exception as exc:
            logger.warning("PostgreSQL load_all_projects failed, using JSON fallback: %s", exc)
            return load_projects_store()

    def upsert_project(self, project_data: Dict[str, Any], projects_store: Dict[str, Dict[str, Any]]) -> None:
        """Persist a single project (and its understanding/embedding if present) to PostgreSQL & JSON."""
        save_projects_store(projects_store)
        if not get_db_status()["postgres_connected"] or not SQLALCHEMY_AVAILABLE:
            return

        from app.db.models import (
            ProjectDescriptionRecord,
            ProjectEmbeddingRecord,
            ProjectRecord,
            ProjectUnderstandingRecord,
        )

        pid = project_data["id"]
        try:
            with get_session() as session:
                if session is None:
                    return
                rec = session.get(ProjectRecord, pid)
                if rec is None:
                    rec = ProjectRecord(
                        id=pid,
                        title=project_data["title"],
                        created_at=project_data.get("created_at") or datetime.utcnow(),
                        updated_at=project_data.get("updated_at") or datetime.utcnow(),
                    )
                    session.add(rec)
                else:
                    rec.title = project_data["title"]
                    rec.updated_at = project_data.get("updated_at") or datetime.utcnow()

                desc = session.query(ProjectDescriptionRecord).filter_by(project_id=pid).first()
                if desc is None:
                    desc = ProjectDescriptionRecord(project_id=pid, description=project_data.get("description", ""))
                    session.add(desc)
                desc.description = project_data.get("description", "")
                desc.problem_statement = project_data.get("problem_statement")
                desc.objectives = project_data.get("objectives")
                desc.methodology = project_data.get("methodology")
                desc.technologies = project_data.get("technologies")
                desc.dataset = project_data.get("dataset")
                desc.expected_outcome = project_data.get("expected_outcome")
                desc.application_area = project_data.get("application_area")
                desc.keywords = project_data.get("keywords")
                desc.abstract = project_data.get("abstract")

                if project_data.get("understanding") or project_data.get("canonical_representation"):
                    und = session.query(ProjectUnderstandingRecord).filter_by(project_id=pid).first()
                    if und is None:
                        und = ProjectUnderstandingRecord(project_id=pid)
                        session.add(und)
                    u_dict = project_data.get("understanding") or {}
                    und.domain = project_data.get("domain") or u_dict.get("domain")
                    und.main_task = u_dict.get("main_task")
                    und.problem = u_dict.get("problem")
                    und.extracted_keywords = project_data.get("extracted_keywords")
                    und.extracted_concepts = project_data.get("extracted_concepts")
                    und.canonical_representation = project_data.get("canonical_representation")
                    und.understanding_json = u_dict
                    und.updated_at = datetime.utcnow()

                if project_data.get("embedding"):
                    emb = session.query(ProjectEmbeddingRecord).filter_by(project_id=pid).first()
                    if emb is None:
                        emb = ProjectEmbeddingRecord(project_id=pid)
                        session.add(emb)
                    emb.model_name = settings.EMBEDDING_MODEL
                    emb.vector_dimension = len(project_data["embedding"])
                    emb.embedding = project_data["embedding"]
        except Exception as exc:
            logger.warning("PostgreSQL upsert_project failed for %s: %s", pid, exc)

    def delete_project(self, project_id: str, projects_store: Dict[str, Dict[str, Any]]) -> None:
        save_projects_store(projects_store)
        if not get_db_status()["postgres_connected"] or not SQLALCHEMY_AVAILABLE:
            return

        from app.db.models import ProjectRecord

        try:
            with get_session() as session:
                if session is None:
                    return
                rec = session.get(ProjectRecord, project_id)
                if rec is not None:
                    session.delete(rec)
        except Exception as exc:
            logger.warning("PostgreSQL delete_project failed for %s: %s", project_id, exc)

    def save_retrieval_vectors(
        self,
        project_id: str,
        research_docs: List[Dict[str, Any]],
        github_repos: List[Dict[str, Any]],
    ) -> None:
        """Persist retrieved research papers and GitHub repos with their 384-dim embeddings."""
        if not get_db_status()["postgres_connected"] or not SQLALCHEMY_AVAILABLE:
            return

        from app.db.models import GitHubRepoRecord, ResearchPaperRecord

        try:
            with get_session() as session:
                if session is None:
                    return
                # Replace prior retrieval cache for this project cleanly
                session.query(ResearchPaperRecord).filter_by(project_id=project_id).delete()
                session.query(GitHubRepoRecord).filter_by(project_id=project_id).delete()

                for doc in research_docs:
                    session.add(
                        ResearchPaperRecord(
                            project_id=project_id,
                            doc_id=str(doc.get("doc_id") or ""),
                            title=doc.get("title", ""),
                            normalized_title=_normalize_title(doc.get("title", "")),
                            authors=doc.get("authors") or [],
                            abstract=doc.get("abstract"),
                            year=doc.get("year"),
                            venue=doc.get("venue"),
                            url=doc.get("url"),
                            doi=doc.get("doi"),
                            external_id=doc.get("external_id"),
                            source=doc.get("source", "academic"),
                            citation_count=doc.get("citation_count"),
                            embedding=doc.get("embedding"),
                        )
                    )

                for repo in github_repos:
                    session.add(
                        GitHubRepoRecord(
                            project_id=project_id,
                            repo_id=str(repo.get("repo_id") or ""),
                            name=repo.get("name", ""),
                            full_name=repo.get("full_name", repo.get("name", "")),
                            owner=repo.get("owner"),
                            description=repo.get("description"),
                            url=repo.get("url"),
                            stars=int(repo.get("stars") or 0),
                            language=repo.get("language"),
                            topics=repo.get("topics") or [],
                            source=repo.get("source", "github"),
                            embedding=repo.get("embedding"),
                        )
                    )
        except Exception as exc:
            logger.warning("PostgreSQL save_retrieval_vectors failed for %s: %s", project_id, exc)

    def save_full_analysis(
        self,
        project_id: str,
        project_title: str,
        research_scored: List[Dict[str, Any]],
        github_scored: List[Dict[str, Any]],
        overlap_results: List[Dict[str, Any]],
        originality: Dict[str, Any],
        member2_results: Dict[str, Any],
        evidence: Dict[str, Any],
        analysis_response: Dict[str, Any],
    ) -> None:
        """Persist complete analysis artifacts to JSON disk AND PostgreSQL tables."""
        final_validation_dict = member2_results["final_result"].model_dump()
        save_analysis_artifacts(
            project_id=project_id,
            evidence=evidence,
            analysis_response=analysis_response,
            final_validation_dict=final_validation_dict,
        )

        if not get_db_status()["postgres_connected"] or not SQLALCHEMY_AVAILABLE:
            return

        from app.db.models import (
            AnalysisHistoryRecord,
            FeasibilityResultRecord,
            OriginalityNoveltyRecord,
            SimilarityResultRecord,
            ValidationDecisionRecord,
        )

        overlap_by_title = {o.get("title", ""): o.get("overlap", {}) for o in overlap_results}

        try:
            with get_session() as session:
                if session is None:
                    return

                # 1. Similarity Results
                session.query(SimilarityResultRecord).filter_by(project_id=project_id).delete()
                for paper in research_scored:
                    title = paper.get("title", "")
                    session.add(
                        SimilarityResultRecord(
                            project_id=project_id,
                            item_type="paper",
                            item_ref_id=paper.get("doc_id") or paper.get("doi"),
                            item_title=title,
                            similarity_score=float(paper.get("similarity_score", 0.0)),
                            composite_rank=float(paper.get("composite_rank", paper.get("similarity_score", 0.0))),
                            overlap_json=overlap_by_title.get(title),
                        )
                    )
                for repo in github_scored:
                    name = repo.get("full_name") or repo.get("name", "")
                    session.add(
                        SimilarityResultRecord(
                            project_id=project_id,
                            item_type="repo",
                            item_ref_id=repo.get("repo_id") or name,
                            item_title=name,
                            similarity_score=float(repo.get("similarity_score", 0.0)),
                            composite_rank=float(repo.get("composite_rank", repo.get("similarity_score", 0.0))),
                            overlap_json=overlap_by_title.get(repo.get("name", "")),
                        )
                    )

                # 2. Originality & Novelty
                novelty_res = member2_results["novelty"]
                session.query(OriginalityNoveltyRecord).filter_by(project_id=project_id).delete()
                session.add(
                    OriginalityNoveltyRecord(
                        project_id=project_id,
                        originality_score=float(originality.get("originality_score", 0.0)),
                        overlap_score=float(originality.get("overlap_score", 0.0)),
                        indicator=str(originality.get("indicator", "Unknown")),
                        novelty_score=float(novelty_res.novelty_score),
                        novelty_components=novelty_res.components,
                        feature_comparisons=analysis_response.get("feature_comparisons"),
                        originality_payload=originality,
                    )
                )

                # 3. Feasibility
                feasibility_res = member2_results["feasibility"]
                session.query(FeasibilityResultRecord).filter_by(project_id=project_id).delete()
                session.add(
                    FeasibilityResultRecord(
                        project_id=project_id,
                        feasibility_score=feasibility_res.feasibility_score,
                        criteria_json=analysis_response.get("feasibility_criteria"),
                        weights_json=feasibility_res.weights,
                        explanation_json=feasibility_res.explanation,
                    )
                )

                # 4. Validation Decision + RAG + LLM + Roadmap
                decision_res = member2_results["decision"]
                session.query(ValidationDecisionRecord).filter_by(project_id=project_id).delete()
                session.add(
                    ValidationDecisionRecord(
                        project_id=project_id,
                        overall_score=decision_res.overall_score,
                        recommendation=decision_res.recommendation,
                        reasons_json=decision_res.reasons,
                        factors_json=decision_res.factors,
                        unknown_factors_json=decision_res.unknown_factors,
                        rag_json=analysis_response.get("rag_summary"),
                        llm_json=analysis_response.get("llm_explanation"),
                        explainability_json=analysis_response.get("explainability"),
                        agents_json=analysis_response.get("agents"),
                        roadmap_json=analysis_response.get("roadmap_phases"),
                    )
                )

                # 5. Analysis History
                session.query(AnalysisHistoryRecord).filter_by(project_id=project_id).delete()
                session.add(
                    AnalysisHistoryRecord(
                        project_id=project_id,
                        project_title=project_title,
                        originality_score=float(analysis_response.get("originality_score", 0.0)),
                        novelty_score=analysis_response.get("novelty_score"),
                        feasibility_score=analysis_response.get("feasibility_score"),
                        overall_score=analysis_response.get("overall_score"),
                        recommendation=analysis_response.get("recommendation"),
                        pipeline_duration_seconds=float(analysis_response.get("pipeline_duration_seconds", 0.0)),
                        has_pdf_report=bool(analysis_response.get("has_pdf_report")),
                        has_html_dashboard=bool(analysis_response.get("has_html_dashboard")),
                        analysis_response_json=analysis_response,
                        evidence_json=evidence,
                        validation_json=final_validation_dict,
                    )
                )
        except Exception as exc:
            logger.warning("PostgreSQL save_full_analysis failed for %s: %s", project_id, exc)

    def list_history(self) -> List[Dict[str, Any]]:
        if get_db_status()["postgres_connected"] and SQLALCHEMY_AVAILABLE:
            from app.db.models import AnalysisHistoryRecord

            try:
                with get_session() as session:
                    if session is not None:
                        rows = (
                            session.query(AnalysisHistoryRecord)
                            .order_by(AnalysisHistoryRecord.created_at.desc())
                            .all()
                        )
                        if rows:
                            return [
                                {
                                    "project_id": r.project_id,
                                    "project_title": r.project_title,
                                    "originality_score": r.originality_score,
                                    "novelty_score": r.novelty_score,
                                    "feasibility_score": r.feasibility_score,
                                    "overall_score": r.overall_score,
                                    "recommendation": r.recommendation,
                                    "has_pdf_report": r.has_pdf_report,
                                    "storage_source": "postgresql",
                                }
                                for r in rows
                            ]
            except Exception as exc:
                logger.warning("PostgreSQL list_history failed, falling back to JSON: %s", exc)
        items = list_json_analyses()
        for item in items:
            item["storage_source"] = "json_fallback"
        return items

    def get_saved_artifact(self, project_id: str, kind: str) -> Optional[Dict[str, Any]]:
        """Retrieve analysis_response, evidence, or validation from PostgreSQL or JSON fallback."""
        if get_db_status()["postgres_connected"] and SQLALCHEMY_AVAILABLE:
            from app.db.models import AnalysisHistoryRecord

            try:
                with get_session() as session:
                    if session is not None:
                        row = (
                            session.query(AnalysisHistoryRecord)
                            .filter_by(project_id=project_id)
                            .first()
                        )
                        if row is not None:
                            if kind == "analysis_response":
                                return row.analysis_response_json
                            if kind == "evidence":
                                return row.evidence_json
                            if kind == "validation":
                                return row.validation_json
            except Exception as exc:
                logger.warning("PostgreSQL get_saved_artifact failed: %s", exc)

        filename_map = {
            "analysis_response": "analysis_response.json",
            "evidence": "evidence.json",
            "validation": "validation.json",
        }
        return load_json_artifact(project_id, filename_map[kind])


project_repository = ProjectRepository()

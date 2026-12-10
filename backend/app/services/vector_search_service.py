"""pgvector 384-dimensional cosine similarity search & embedding deduplication service."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

from app.config import settings
from app.db.database import PGVECTOR_AVAILABLE, SQLALCHEMY_AVAILABLE, get_db_status, get_session
from app.services.similarity_service import similarity_service

logger = logging.getLogger(__name__)


def validate_embedding(vec: Optional[List[float]]) -> bool:
    """Return True if vec is a finite list of exact VECTOR_DIMENSION length."""
    if not isinstance(vec, list) or len(vec) != settings.VECTOR_DIMENSION:
        return False
    return all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vec)


class VectorSearchService:
    """Queries pgvector using cosine distance (<=>) with seamless in-memory fallback."""

    def get_cached_paper_embedding(self, title: str, doi: Optional[str] = None) -> Optional[List[float]]:
        """Reuse an existing 384-dim embedding from PostgreSQL if the paper was already embedded."""
        status = get_db_status()
        if not status["postgres_connected"] or not SQLALCHEMY_AVAILABLE:
            return None

        from app.db.models import ResearchPaperRecord

        try:
            with get_session() as session:
                if session is None:
                    return None
                row = None
                if doi:
                    row = (
                        session.query(ResearchPaperRecord)
                        .filter(ResearchPaperRecord.doi == doi, ResearchPaperRecord.embedding.isnot(None))
                        .first()
                    )
                if row is None and title:
                    norm = title.lower().strip()
                    row = (
                        session.query(ResearchPaperRecord)
                        .filter(
                            ResearchPaperRecord.normalized_title == norm[:500],
                            ResearchPaperRecord.embedding.isnot(None),
                        )
                        .first()
                    )
                if row is not None and row.embedding is not None:
                    vec = [float(x) for x in row.embedding]
                    return vec if validate_embedding(vec) else None
        except Exception as exc:
            logger.debug("Cached paper embedding lookup skipped: %s", exc)
        return None

    def get_cached_repo_embedding(self, full_name: str) -> Optional[List[float]]:
        """Reuse an existing 384-dim embedding from PostgreSQL if the GitHub repo was already embedded."""
        status = get_db_status()
        if not status["postgres_connected"] or not SQLALCHEMY_AVAILABLE or not full_name:
            return None

        from app.db.models import GitHubRepoRecord

        try:
            with get_session() as session:
                if session is None:
                    return None
                row = (
                    session.query(GitHubRepoRecord)
                    .filter(
                        GitHubRepoRecord.full_name == full_name,
                        GitHubRepoRecord.embedding.isnot(None),
                    )
                    .first()
                )
                if row is not None and row.embedding is not None:
                    vec = [float(x) for x in row.embedding]
                    return vec if validate_embedding(vec) else None
        except Exception as exc:
            logger.debug("Cached repo embedding lookup skipped: %s", exc)
        return None

    @staticmethod
    def _rank_with_relevance(docs: List[Dict[str, Any]], k: int, understanding: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply domain/keyword relevance bonuses and filter obviously unrelated records."""
        if not understanding:
            return docs[:k]

        domain = str(understanding.get("domain", "")).lower()
        keywords = {str(kw).lower() for kw in understanding.get("keywords", [])}
        methodology = [str(m).lower() for m in understanding.get("methodology", [])]

        filtered: List[Dict[str, Any]] = []
        for doc in docs:
            score = float(doc.get("similarity_score", 0.0))
            doc_text = f"{doc.get('title', '')} {doc.get('name', '')} {doc.get('abstract', '')} {doc.get('description', '')}".lower()
            has_domain = bool(domain and domain in doc_text)
            kw_hits = sum(1 for kw in keywords if kw and kw in doc_text)
            meth_hit = any(m and m in doc_text for m in methodology)

            bonus = 0.0
            if has_domain:
                bonus += 0.05
            if kw_hits > 0:
                bonus += min(kw_hits * 0.02, 0.06)
            if meth_hit:
                bonus += 0.03

            doc["composite_rank"] = round(score + bonus, 4)
            doc["has_domain_overlap"] = has_domain
            if not (score < 0.20 and not has_domain and kw_hits == 0):
                filtered.append(doc)

        ranked = filtered if filtered else docs
        ranked.sort(key=lambda item: item.get("composite_rank", item["similarity_score"]), reverse=True)
        return ranked[:k]

    def search_similar_projects(
        self,
        query_embedding: List[float],
        exclude_project_id: Optional[str] = None,
        k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Retrieve Top-K similar previously stored project proposals via pgvector cosine distance."""
        if not validate_embedding(query_embedding):
            return []
        status = get_db_status()
        if not (status["postgres_connected"] and status["pgvector_enabled"] and PGVECTOR_AVAILABLE):
            return []

        from app.db.models import ProjectEmbeddingRecord, ProjectRecord

        try:
            with get_session() as session:
                if session is None:
                    return []
                distance_expr = ProjectEmbeddingRecord.embedding.cosine_distance(query_embedding)
                q = (
                    session.query(ProjectRecord, ProjectEmbeddingRecord, distance_expr.label("cosine_distance"))
                    .join(ProjectEmbeddingRecord, ProjectRecord.id == ProjectEmbeddingRecord.project_id)
                    .filter(ProjectEmbeddingRecord.embedding.isnot(None))
                )
                if exclude_project_id:
                    q = q.filter(ProjectRecord.id != exclude_project_id)
                rows = q.order_by(distance_expr.asc()).limit(k).all()
                results = []
                for proj, _emb, dist in rows:
                    score = round(max(-1.0, min(1.0, 1.0 - float(dist))), 4)
                    results.append(
                        {
                            "project_id": proj.id,
                            "title": proj.title,
                            "similarity_score": score,
                            "retrieval_backend": "pgvector",
                        }
                    )
                return results
        except Exception as exc:
            logger.warning("pgvector project search failed: %s", exc)
            return []

    def search_similar_papers(
        self,
        project_id: str,
        query_embedding: List[float],
        k: int = 10,
        understanding: Optional[Dict[str, Any]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Run Top-K cosine similarity search in pgvector for a project's retrieved papers."""
        if not validate_embedding(query_embedding):
            return None
        status = get_db_status()
        if not (status["postgres_connected"] and status["pgvector_enabled"] and PGVECTOR_AVAILABLE):
            return None

        from app.db.models import ResearchPaperRecord

        try:
            with get_session() as session:
                if session is None:
                    return None
                distance_expr = ResearchPaperRecord.embedding.cosine_distance(query_embedding)
                rows = (
                    session.query(ResearchPaperRecord, distance_expr.label("cosine_distance"))
                    .filter(
                        ResearchPaperRecord.project_id == project_id,
                        ResearchPaperRecord.embedding.isnot(None),
                    )
                    .order_by(distance_expr.asc())
                    .limit(max(k * 2, k))
                    .all()
                )
                if not rows:
                    return None

                docs = []
                for rec, dist in rows:
                    score = round(max(-1.0, min(1.0, 1.0 - float(dist))), 4)
                    docs.append(
                        {
                            "doc_id": rec.doc_id,
                            "title": rec.title,
                            "authors": rec.authors or [],
                            "abstract": rec.abstract or "",
                            "year": rec.year,
                            "venue": rec.venue or "",
                            "url": rec.url or "",
                            "doi": rec.doi or "",
                            "external_id": rec.external_id or "",
                            "source": rec.source,
                            "citation_count": rec.citation_count,
                            "similarity_score": score,
                            "composite_rank": score,
                            "retrieval_backend": "pgvector",
                            "similarity_interpretation": similarity_service._interpret_score(score),
                        }
                    )
                return self._rank_with_relevance(docs, k, understanding)
        except Exception as exc:
            logger.warning("pgvector paper search failed, falling back to in-memory: %s", exc)
            return None

    def search_similar_repos(
        self,
        project_id: str,
        query_embedding: List[float],
        k: int = 10,
        understanding: Optional[Dict[str, Any]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Run Top-K cosine similarity search in pgvector for a project's retrieved GitHub repos."""
        if not validate_embedding(query_embedding):
            return None
        status = get_db_status()
        if not (status["postgres_connected"] and status["pgvector_enabled"] and PGVECTOR_AVAILABLE):
            return None

        from app.db.models import GitHubRepoRecord

        try:
            with get_session() as session:
                if session is None:
                    return None
                distance_expr = GitHubRepoRecord.embedding.cosine_distance(query_embedding)
                rows = (
                    session.query(GitHubRepoRecord, distance_expr.label("cosine_distance"))
                    .filter(
                        GitHubRepoRecord.project_id == project_id,
                        GitHubRepoRecord.embedding.isnot(None),
                    )
                    .order_by(distance_expr.asc())
                    .limit(max(k * 2, k))
                    .all()
                )
                if not rows:
                    return None

                repos = []
                for rec, dist in rows:
                    score = round(max(-1.0, min(1.0, 1.0 - float(dist))), 4)
                    repos.append(
                        {
                            "repo_id": rec.repo_id,
                            "name": rec.name,
                            "full_name": rec.full_name,
                            "owner": rec.owner or "",
                            "description": rec.description or "",
                            "url": rec.url or "",
                            "stars": rec.stars,
                            "language": rec.language or "",
                            "topics": rec.topics or [],
                            "source": rec.source,
                            "similarity_score": score,
                            "composite_rank": score,
                            "retrieval_backend": "pgvector",
                            "similarity_interpretation": similarity_service._interpret_score(score),
                        }
                    )
                return self._rank_with_relevance(repos, k, understanding)
        except Exception as exc:
            logger.warning("pgvector repo search failed, falling back to in-memory: %s", exc)
            return None


vector_search_service = VectorSearchService()

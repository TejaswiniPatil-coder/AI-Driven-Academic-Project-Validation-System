"""
Similarity Service (Phase G)
=============================
Semantic vector search, cosine similarity ranking, and Top-K retrieval.

Uses embeddings already generated in Phases C/D/E to compare the student's
project against retrieved academic papers and GitHub repositories.
Improves retrieval quality by ranking and filtering obviously unrelated works
using domain, keyword, methodology, and semantic relevance.
"""

from typing import List, Dict, Optional, Any
import logging
import re

from app.services.embedding_service import embedding_service

logger = logging.getLogger(__name__)


class SimilarityService:
    """Computes and ranks semantic similarity between project and retrieved documents."""

    def compute_similarity_scores(
        self,
        project_embedding: List[float],
        documents: List[Dict],
        embedding_key: str = "embedding",
        understanding: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Compare project embedding against all document embeddings.
        
        Returns documents sorted by similarity (highest first),
        each enriched with a 'similarity_score' field and relevance ranking.
        """
        if not project_embedding:
            logger.warning("No project embedding provided")
            return documents

        # Extract understanding context for relevance filtering
        keywords = set()
        domain = ""
        methodology = []
        if understanding:
            domain = str(understanding.get("domain", "")).lower()
            keywords = {str(k).lower() for k in understanding.get("keywords", [])}
            methodology = [str(m).lower() for m in understanding.get("methodology", [])]

        scored = []
        for doc in documents:
            doc_embedding = doc.get(embedding_key)
            if doc_embedding:
                score = embedding_service.cosine_similarity(project_embedding, doc_embedding)
            else:
                score = 0.0

            doc_text = f"{doc.get('title', '')} {doc.get('abstract', '')} {doc.get('description', '')}".lower()

            # Calculate domain / keyword alignment
            has_domain_overlap = bool(domain and (domain in doc_text))
            keyword_overlap_count = sum(1 for kw in keywords if kw and kw in doc_text)
            methodology_overlap = any(m and m in doc_text for m in methodology)

            # Relevance boost / composite ranking
            relevance_bonus = 0.0
            if has_domain_overlap:
                relevance_bonus += 0.05
            if keyword_overlap_count > 0:
                relevance_bonus += min(keyword_overlap_count * 0.02, 0.06)
            if methodology_overlap:
                relevance_bonus += 0.03

            # Composite ranking score for ordering
            composite_rank = round(score + relevance_bonus, 4)

            # Filter out obviously unrelated documents:
            # If semantic score is extremely low (<0.20) and NO keywords/domain overlap at all
            is_unrelated = score < 0.20 and not has_domain_overlap and keyword_overlap_count == 0

            doc_copy = {k: v for k, v in doc.items() if k != embedding_key}
            doc_copy["similarity_score"] = round(score, 4)
            doc_copy["composite_rank"] = composite_rank
            doc_copy["has_domain_overlap"] = has_domain_overlap
            doc_copy["similarity_interpretation"] = self._interpret_score(score)

            if not is_unrelated:
                scored.append(doc_copy)

        # If filtering was too strict and removed everything, fallback to raw scored
        if not scored and documents:
            for doc in documents:
                doc_embedding = doc.get(embedding_key)
                score = embedding_service.cosine_similarity(project_embedding, doc_embedding) if doc_embedding else 0.0
                doc_copy = {k: v for k, v in doc.items() if k != embedding_key}
                doc_copy["similarity_score"] = round(score, 4)
                doc_copy["composite_rank"] = round(score, 4)
                doc_copy["similarity_interpretation"] = self._interpret_score(score)
                scored.append(doc_copy)

        # Sort by composite rank (highest first)
        scored.sort(key=lambda x: x.get("composite_rank", x["similarity_score"]), reverse=True)
        return scored

    def get_top_k(
        self,
        project_embedding: List[float],
        documents: List[Dict],
        k: int = 10,
        embedding_key: str = "embedding",
        understanding: Optional[Dict] = None,
    ) -> List[Dict]:
        """Return the Top-K most similar and relevant documents."""
        all_scored = self.compute_similarity_scores(project_embedding, documents, embedding_key, understanding=understanding)
        return all_scored[:k]

    @staticmethod
    def _interpret_score(score: float) -> str:
        if score >= 0.85:
            return "Very high similarity - highly overlapping research"
        elif score >= 0.70:
            return "High similarity - closely related literature"
        elif score >= 0.50:
            return "Moderate similarity - overlapping concepts & techniques"
        elif score >= 0.30:
            return "Low similarity - loosely related concepts"
        else:
            return "Minimal similarity - distinct domain or methodology"

    def compute_statistics(self, scored_docs: List[Dict]) -> Dict:
        """Compute summary statistics for similarity scores."""
        if not scored_docs:
            return {"count": 0, "highest": 0, "average": 0, "median": 0, "lowest": 0, "top_5_avg": 0}

        scores = [d.get("similarity_score", 0) for d in scored_docs]
        scores.sort(reverse=True)
        return {
            "count": len(scores),
            "highest": round(scores[0], 4),
            "average": round(sum(scores) / len(scores), 4),
            "median": round(scores[len(scores) // 2], 4),
            "lowest": round(scores[-1], 4),
            "top_5_avg": round(sum(scores[:5]) / min(5, len(scores)), 4),
        }


similarity_service = SimilarityService()

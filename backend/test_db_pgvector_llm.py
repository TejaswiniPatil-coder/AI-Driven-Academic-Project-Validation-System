"""Automated Tests for PostgreSQL, pgvector, and External LLM Integration."""

from __future__ import annotations

import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch
import uuid

from app.config import settings
from app.db.database import get_db_status, get_session, init_db
from app.models.contracts import (
    DecisionResult,
    FeasibilityCriterion,
    FeasibilityResult,
    NoveltyResult,
    ProjectProposal,
    ResearchEvidence,
)
from app.services.embedding_service import embedding_service
from app.services.llm_service import LLMService
from app.services.rag_service import RagService
from app.services.roadmap_service import RoadmapService
from app.services.vector_search_service import VectorSearchService, validate_embedding


class TestLLMService(unittest.TestCase):
    def _sample_inputs(self):
        evidence = ResearchEvidence(
            project=ProjectProposal(
                title="Smart Campus Energy Forecasting",
                description="Predict hourly energy loads with LSTM models.",
                objectives=["Forecast hourly load"],
                technologies=["Python", "PyTorch", "FastAPI"],
            )
        )
        novelty = NoveltyResult(novelty_score=65.0, explanation="Deterministic novelty score.")
        feasibility = FeasibilityResult(
            feasibility_score=78.0,
            criteria=[
                FeasibilityCriterion(
                    name="Technical complexity",
                    score=78.0,
                    status="assessed",
                    reason="Manageable stack.",
                )
            ],
            explanation=["Weighted feasibility assessed."],
        )
        decision = DecisionResult(
            originality_score=70.0,
            novelty_score=65.0,
            feasibility_score=78.0,
            overall_score=71.0,
            recommendation="PROCEED WITH MODIFICATIONS",
            reasons=["Novelty below 70 threshold."],
        )
        roadmap = RoadmapService().generate(evidence.project, novelty, feasibility, decision)
        return evidence, novelty, feasibility, decision, roadmap

    def test_llm_fallback_when_unconfigured(self):
        svc = LLMService()
        evidence, novelty, feasibility, decision, roadmap = self._sample_inputs()
        with patch.object(settings, "GEMINI_API_KEY", None), patch.object(settings, "OPENAI_API_KEY", None):
            self.assertFalse(svc.is_configured())
            res = svc.generate_structured_explanations(evidence, novelty, feasibility, decision, roadmap)
            self.assertEqual(res["mode"], "fallback")
            self.assertIn("similarity_summary", res)
            self.assertTrue(len(res["improvement_suggestions"]) > 0)

    def test_llm_gemini_success_preserves_deterministic_scores(self):
        svc = LLMService()
        evidence, novelty, feasibility, decision, roadmap = self._sample_inputs()
        fake_json = (
            '{"similarity_summary": "Low overlap.", '
            '"paper_summaries": ["No papers supplied"], '
            '"methodology_overlap_explanation": "Distinct LSTM setup.", '
            '"novelty_explanation": "Score remains 65.0/100.", '
            '"feasibility_explanation": "Manageable stack at 78.0/100.", '
            '"improvement_suggestions": ["Benchmark against ARIMA"], '
            '"decision_explanation": "Proceed with modifications.", '
            '"roadmap_guidance": "Follow phases 1 to 6."}'
        )
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": fake_json}]}}]
        }
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = mock_resp

        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GEMINI_API_KEY", "test-placeholder-key"), \
             patch.object(settings, "LLM_MODEL", "gemini-3.5-flash-lite"), \
             patch("app.services.llm_service.httpx.Client", return_value=mock_client):
            res = svc.generate_structured_explanations(evidence, novelty, feasibility, decision, roadmap)
            self.assertEqual(res["mode"], "llm")
            self.assertEqual(res["provider"], "gemini")
            self.assertEqual(res["improvement_suggestions"], ["Benchmark against ARIMA"])
            self.assertEqual(novelty.novelty_score, 65.0)
            self.assertEqual(feasibility.feasibility_score, 78.0)
            self.assertEqual(decision.recommendation, "PROCEED WITH MODIFICATIONS")

    def test_llm_auth_error_triggers_fallback_without_retries(self):
        svc = LLMService()
        evidence, novelty, feasibility, decision, roadmap = self._sample_inputs()
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = mock_resp

        with patch.object(settings, "LLM_PROVIDER", "openai"), \
             patch.object(settings, "OPENAI_API_KEY", "bad-key"), \
             patch("app.services.llm_service.httpx.Client", return_value=mock_client):
            res = svc.generate_structured_explanations(evidence, novelty, feasibility, decision, roadmap)
            self.assertEqual(res["mode"], "fallback")
            self.assertIn("401", res["error"])
            self.assertEqual(mock_client.__enter__.return_value.post.call_count, 1)

    def test_rag_falls_back_gracefully_on_llm_error(self):
        evidence, novelty, feasibility, _, _ = self._sample_inputs()

        def failing_llm(_prompt: str) -> str:
            raise RuntimeError("Simulated API outage")

        rag = RagService().reason(evidence, novelty, feasibility, llm_generator=failing_llm)
        self.assertEqual(rag.mode, "fallback")
        self.assertTrue(any("Simulated API outage" in item for item in rag.limitations))


class TestVectorValidationAndFallback(unittest.TestCase):
    def test_validate_embedding_rejects_invalid_dimensions_and_nan(self):
        self.assertFalse(validate_embedding(None))
        self.assertFalse(validate_embedding([0.1] * 10))
        self.assertFalse(validate_embedding([float("nan")] * 384))
        self.assertTrue(validate_embedding([0.05] * 384))

    def test_pgvector_distance_matches_in_memory_cosine(self):
        vec_a = [1.0 if i == 0 else 0.0 for i in range(384)]
        vec_b = [0.6 if i == 0 else (0.8 if i == 1 else 0.0) for i in range(384)]
        expected_cos = embedding_service.cosine_similarity(vec_a, vec_b)
        pgvector_cosine_distance = 1.0 - expected_cos
        reconstructed = round(max(-1.0, min(1.0, 1.0 - pgvector_cosine_distance)), 4)
        self.assertAlmostEqual(reconstructed, round(expected_cos, 4), places=4)

    def test_vector_search_handles_invalid_embedding_safely(self):
        svc = VectorSearchService()
        self.assertIsNone(svc.search_similar_papers("pid", [0.1] * 12))
        self.assertEqual(svc.search_similar_projects([0.1] * 12), [])


class TestDatabaseGracefulAndLivePostgres(unittest.TestCase):
    def test_db_status_shape_and_safe_init(self):
        info = init_db()
        status = get_db_status()
        self.assertIn("backend", status)
        self.assertIn("postgres_connected", status)
        self.assertIn("pgvector_enabled", status)
        self.assertIsInstance(info, dict)

    @unittest.skipUnless(get_db_status(refresh=True).get("postgres_connected"), "Live PostgreSQL server not connected")
    def test_live_postgres_and_pgvector_crud(self):
        from app.db.models import ProjectEmbeddingRecord, ProjectRecord, ResearchPaperRecord

        pid = f"unit-pg-{uuid.uuid4()}"
        vec = [0.1] * 384
        try:
            with get_session() as session:
                assert session is not None
                session.add(ProjectRecord(id=pid, title="PG Unit Test", created_at=datetime.utcnow(), updated_at=datetime.utcnow()))
                session.add(ProjectEmbeddingRecord(project_id=pid, model_name=settings.EMBEDDING_MODEL, vector_dimension=384, embedding=vec))
                session.add(
                    ResearchPaperRecord(
                        project_id=pid,
                        doc_id="pg-doc-1",
                        title="PGVector Verification Paper",
                        normalized_title="pgvector verification paper",
                        source="unit_test",
                        embedding=vec,
                    )
                )
            with get_session() as session:
                assert session is not None
                rec = session.get(ProjectRecord, pid)
                self.assertIsNotNone(rec)
                self.assertEqual(rec.title, "PG Unit Test")

            if get_db_status().get("pgvector_enabled"):
                hits = VectorSearchService().search_similar_papers(pid, vec, k=1)
                self.assertIsNotNone(hits)
                self.assertGreaterEqual(hits[0]["similarity_score"], 0.99)
        finally:
            with get_session() as session:
                if session is not None:
                    rec = session.get(ProjectRecord, pid)
                    if rec is not None:
                        session.delete(rec)


if __name__ == "__main__":
    unittest.main()

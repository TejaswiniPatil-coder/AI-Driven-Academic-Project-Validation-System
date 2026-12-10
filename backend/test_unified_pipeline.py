"""
Unified Pipeline Test
=====================
Validates all merged Member 1 + Member 2 components end-to-end:
1. Project submission and understanding
2. SBERT embeddings
3. Academic and GitHub retrieval
4. Similarity scoring & relevance ranking
5. Concept overlap analysis
6. Originality analysis & evidence package
7. EvidenceAdapter normalization
8. Novelty analysis & Feature comparison
9. Novelty scoring
10. Feasibility assessment & weighted scoring
11. RAG reasoning & Multi-agent supervision
12. Explainability cards
13. Final Decision recommendation
14. Implementation roadmap
15. ReportLab PDF report generation
"""

import shutil
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.models.contracts import (
    ProjectProposal,
    ResearchEvidence,
    FinalValidationResult,
)
from app.services.evidence_adapter import EvidenceAdapter
from app.services.evidence_service import EvidenceService
from app.services.overlap_analysis import OverlapAnalysisService
from app.services.novelty_analysis import NoveltyAnalyzer
from app.services.feature_comparison import FeatureComparator
from app.services.novelty_scoring import NoveltyScorer
from app.services.feasibility_analysis import FeasibilityAnalyzer
from app.services.feasibility_scoring import WeightedFeasibilityScorer
from app.services.rag_service import RagService
from app.agents.multi_agent import Supervisor
from app.services.explainability import ExplainabilityService
from app.services.decision_service import DecisionService
from app.services.roadmap_service import RoadmapService
from app.services.dashboard_service import DashboardService
from app.services.report_service import ReportService
from app.services.validation_pipeline import run_validation_pipeline


class TestUnifiedPipeline(unittest.TestCase):
    def setUp(self):
        self.sample_evidence_dict = {
            "project": {
                "title": "AI-Based Crop Disease Detection Using Deep Learning",
                "problem": "Crop diseases cause major losses in agricultural yield. Farmers need automated leaf diagnosis.",
                "objectives": [
                    "Detect crop leaf disease from images",
                    "Provide explainable predictions",
                    "Optimize for mobile edge deployment",
                ],
                "domain": "Agriculture",
                "technologies": ["Python", "TensorFlow", "OpenCV", "Flask"],
                "keywords": ["crop disease", "deep learning", "CNN", "computer vision"],
            },
            "academic_evidence": {
                "top_papers": [
                    {
                        "title": "Deep Learning for Plant Disease Detection: A Survey",
                        "authors": ["A. Mohanty", "D. P. Hughes"],
                        "year": 2022,
                        "url": "https://doi.org/10.3389/fpls.2016.01419",
                        "source": "academic_index",
                        "similarity_score": 0.84,
                    }
                ]
            },
            "opensource_evidence": {
                "top_repos": [
                    {
                        "name": "plant-disease-detector",
                        "description": "Leaf disease image classifier using PyTorch.",
                        "stars": 128,
                        "language": "Python",
                        "url": "https://github.com/example/plant-disease-detector",
                        "topics": ["computer-vision", "agriculture"],
                        "similarity_score": 0.76,
                    }
                ]
            },
            "overlap_analysis": {
                "aggregate": {
                    "most_common_shared_technologies": ["Python", "TensorFlow"],
                    "most_common_shared_concepts": ["Deep Learning", "Image Classification"],
                }
            },
            "originality_analysis": {
                "originality_score": 0.28,
                "overlap_score": 0.72,
                "indicator": "Moderate Overlap",
            },
        }

    def test_evidence_adapter_normalization(self):
        adapter = EvidenceAdapter()
        evidence = adapter.normalize(self.sample_evidence_dict)
        self.assertIsInstance(evidence, ResearchEvidence)
        self.assertEqual(evidence.project.title, "AI-Based Crop Disease Detection Using Deep Learning")
        self.assertEqual(len(evidence.similar_papers), 1)
        self.assertEqual(len(evidence.similar_projects), 1)
        self.assertIn("Python", evidence.common_technologies)

    def test_novelty_and_feature_comparison(self):
        adapter = EvidenceAdapter()
        evidence = adapter.normalize(self.sample_evidence_dict)

        novelty_analysis = NoveltyAnalyzer().analyze(evidence)
        self.assertGreater(len(novelty_analysis.existing_elements) + len(novelty_analysis.novel_elements), 0)

        comparisons = FeatureComparator().compare(evidence)
        self.assertGreater(len(comparisons), 0)

        novelty_res = NoveltyScorer().calculate(comparisons)
        self.assertGreaterEqual(novelty_res.novelty_score, 0)
        self.assertLessEqual(novelty_res.novelty_score, 100)

    def test_feasibility_assessment_and_scoring(self):
        adapter = EvidenceAdapter()
        evidence = adapter.normalize(self.sample_evidence_dict)

        assessment = FeasibilityAnalyzer().assess(evidence)
        self.assertGreater(len(assessment.criteria), 0)

        scored = WeightedFeasibilityScorer().calculate(assessment)
        self.assertIsNotNone(scored.feasibility_score)
        self.assertGreaterEqual(scored.feasibility_score, 0)
        self.assertLessEqual(scored.feasibility_score, 100)

    def test_rag_and_multi_agent(self):
        adapter = EvidenceAdapter()
        evidence = adapter.normalize(self.sample_evidence_dict)
        comparisons = FeatureComparator().compare(evidence)
        novelty_res = NoveltyScorer().calculate(comparisons)
        feasibility_assessment = FeasibilityAnalyzer().assess(evidence)
        feasibility_res = WeightedFeasibilityScorer().calculate(feasibility_assessment)

        rag_res = RagService().reason(evidence, novelty_res, feasibility_res)
        self.assertEqual(rag_res.mode, "fallback")
        self.assertIn("AI-Based Crop Disease Detection", rag_res.context)

        agent_res = Supervisor().run(evidence, rag_res)
        self.assertEqual(len(agent_res.agents), 4)

    def test_decision_and_roadmap(self):
        adapter = EvidenceAdapter()
        evidence = adapter.normalize(self.sample_evidence_dict)
        comparisons = FeatureComparator().compare(evidence)
        novelty_res = NoveltyScorer().calculate(comparisons)
        feasibility_assessment = FeasibilityAnalyzer().assess(evidence)
        feasibility_res = WeightedFeasibilityScorer().calculate(feasibility_assessment)
        explainability = ExplainabilityService().explain(novelty_res, feasibility_res)

        decision = DecisionService().decide(novelty_res, feasibility_res, explainability, originality_score=28.0)
        self.assertIn(decision.recommendation, ["PROCEED", "PROCEED WITH MODIFICATIONS", "RECONSIDER"])
        self.assertEqual(decision.originality_score, 28.0)

        roadmap = RoadmapService().generate(evidence.project, novelty_res, feasibility_res, decision)
        self.assertEqual(len(roadmap.phases), 6)

    def test_full_pipeline_and_pdf_generation(self):
        output_dir = Path("output") / "test_run"
        res = run_validation_pipeline(self.sample_evidence_dict, originality_score=28.0, output_dir=output_dir)

        self.assertIn("novelty", res)
        self.assertIn("feasibility", res)
        self.assertIn("decision", res)
        self.assertIn("roadmap", res)
        self.assertIn("dashboard_html", res)
        self.assertIsNotNone(res["pdf_path"])
        self.assertTrue(Path(res["pdf_path"]).exists())
        self.assertGreater(Path(res["pdf_path"]).stat().st_size, 500)

    def test_overlap_and_evidence_service_preserves_scores_and_metadata(self):
        understanding = {
            "domain": "Deep Learning",
            "main_task": "classification",
            "problem": "Automated crop leaf disease detection.",
            "objectives": ["Detect crop leaf diseases from images using CNN"],
            "methodology": ["Transfer learning with ResNet50 on PlantVillage"],
            "technologies": ["Python", "TensorFlow"],
            "keywords": ["crop disease", "deep learning", "plantvillage"],
            "key_concepts": ["crop disease", "cnn", "transfer learning"],
        }
        paper = {
            "title": "Deep Learning for Crop Leaf Disease Detection",
            "authors": ["A. Researcher"],
            "year": 2023,
            "venue": "IEEE",
            "abstract": "Detect crop leaf diseases from images using CNN transfer learning on PlantVillage.",
            "doi": "10.1109/test.123",
            "url": "https://doi.org/10.1109/test.123",
            "source": "openalex",
            "similarity_score": 0.88,
        }
        repo = {
            "name": "crop-leaf-cnn",
            "full_name": "org/crop-leaf-cnn",
            "owner": "org",
            "description": "TensorFlow CNN for crop leaf disease classification.",
            "url": "https://github.com/org/crop-leaf-cnn",
            "stars": 450,
            "language": "Python",
            "topics": ["cnn", "crop-disease"],
            "similarity_score": 0.79,
        }
        overlap_svc = OverlapAnalysisService()
        overlaps = overlap_svc.analyze_all_overlaps(understanding, [paper, repo])
        agg = overlap_svc.compute_aggregate_overlap(overlaps)
        self.assertIn("Transfer learning with ResNet50 on PlantVillage", agg["most_common_shared_methodology"])
        self.assertIn("Detect crop leaf diseases from images using CNN", agg["most_common_shared_objectives"])

        ev = EvidenceService().generate_evidence(
            project_data={"title": "Crop Leaf Disease Classifier", "description": "Classify leaf diseases"},
            understanding=understanding,
            research_results={"documents": [paper], "sources": {"openalex": 1}, "queries_used": ["crop disease"]},
            github_results={"repositories": [repo], "queries_used": ["crop disease"]},
            similarity_results={"research": [paper], "github": [repo], "statistics": {"count": 2, "highest": 0.88, "top_5_avg": 0.835}},
            overlap_results=overlaps,
            overlap_aggregate=agg,
            originality={"originality_score": 0.35, "overlap_score": 0.65, "indicator": "Moderate Overlap", "interpretation": "Test", "reasons": []},
        )
        self.assertEqual(ev["opensource_evidence"]["top_repos"][0]["similarity_score"], 0.79)
        self.assertEqual(ev["academic_evidence"]["top_papers"][0]["doi"], "10.1109/test.123")
        self.assertIn("PlantVillage", ev["academic_evidence"]["top_papers"][0]["abstract"])

    def test_fastapi_end_to_end_endpoints(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/api/system/status").status_code, 200)

            payload = {
                "title": "Smart Campus Energy Forecasting Using LSTM",
                "description": "Predicts hourly building electricity usage with LSTM neural networks and IoT smart meter data.",
                "problem_statement": "Campus buildings waste energy due to unmonitored peak loads.",
                "objectives": "Collect smart meter data. Train LSTM forecasting model. Build interactive energy dashboard.",
                "methodology": "Time-series windowing and LSTM regression on hourly smart meter readings.",
                "technologies": "Python, PyTorch, FastAPI, React",
                "dataset": "Campus smart meter telemetry dataset",
                "keywords": "energy forecasting, LSTM, smart campus, time series",
                "application_area": "Smart Grid & Sustainability",
            }
            create_resp = client.post("/api/projects", json=payload)
            self.assertEqual(create_resp.status_code, 201)
            pid = create_resp.json()["id"]

            try:
                und_resp = client.post(f"/api/projects/{pid}/understand")
                self.assertEqual(und_resp.status_code, 200)

                fake_vec = [0.1] * 384
                fake_research = {
                    "project_id": pid,
                    "project_title": payload["title"],
                    "queries_used": ["smart campus energy forecasting"],
                    "total_results": 1,
                    "sources": {"openalex": 1},
                    "documents": [
                        {
                            "doc_id": "doc-1",
                            "title": "Building Electricity Load Forecasting with LSTM",
                            "authors": ["J. Doe"],
                            "abstract": "Hourly building electricity forecasting using LSTM time-series models and smart meter data.",
                            "year": 2023,
                            "venue": "Energy & Buildings",
                            "url": "https://doi.org/10.1016/test.1",
                            "doi": "10.1016/test.1",
                            "source": "openalex",
                            "embedding": fake_vec,
                        }
                    ],
                    "search_duration_seconds": 0.1,
                }
                fake_github = {
                    "project_id": pid,
                    "project_title": payload["title"],
                    "queries_used": ["energy forecasting lstm"],
                    "total_results": 1,
                    "repositories": [
                        {
                            "repo_id": "repo-1",
                            "name": "campus-energy-lstm",
                            "full_name": "demo/campus-energy-lstm",
                            "owner": "demo",
                            "description": "PyTorch LSTM energy load predictor for smart campus buildings.",
                            "url": "https://github.com/demo/campus-energy-lstm",
                            "stars": 75,
                            "language": "Python",
                            "topics": ["lstm", "energy-forecasting"],
                            "embedding": fake_vec,
                        }
                    ],
                    "search_duration_seconds": 0.1,
                }

                with patch("app.routers.embeddings.embedding_service.generate_embedding", return_value=fake_vec), \
                     patch("app.routers.analysis.embedding_service.generate_embedding", return_value=fake_vec), \
                     patch("app.routers.analysis.research_service.search_for_project", new=AsyncMock(return_value=fake_research)), \
                     patch("app.routers.analysis.github_service.search_for_project", new=AsyncMock(return_value=fake_github)):
                    emb_resp = client.post(f"/api/embeddings/project/{pid}")
                    self.assertEqual(emb_resp.status_code, 200)

                    full_resp = client.post(f"/api/analysis/full/{pid}", json={"max_academic_results": 5, "max_github_results": 5, "top_k": 5})
                    self.assertEqual(full_resp.status_code, 200)
                    data = full_resp.json()
                    self.assertIn("explainability", data)
                    self.assertIn("rag_summary", data)
                    self.assertIn("llm_explanation", data)
                    self.assertTrue(data["has_pdf_report"])
                    self.assertTrue(data["has_html_dashboard"])
                    self.assertEqual(data["top_similar_repos"][0]["similarity_score"], 1.0)

                self.assertEqual(client.get(f"/api/analysis/result/{pid}").status_code, 200)
                self.assertEqual(client.get(f"/api/analysis/evidence/{pid}").status_code, 200)
                self.assertEqual(client.get(f"/api/analysis/validation/{pid}").status_code, 200)
                pdf_resp = client.get(f"/api/analysis/report/{pid}/pdf")
                self.assertEqual(pdf_resp.status_code, 200)
                self.assertTrue(pdf_resp.content.startswith(b"%PDF"))
                html_resp = client.get(f"/api/analysis/report/{pid}/html")
                self.assertEqual(html_resp.status_code, 200)
                self.assertIn("<!doctype html>", html_resp.text)
                self.assertEqual(client.get("/api/analysis/history").status_code, 200)
            finally:
                client.delete(f"/api/projects/{pid}")
                shutil.rmtree(Path(__file__).resolve().parent / "output" / pid, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

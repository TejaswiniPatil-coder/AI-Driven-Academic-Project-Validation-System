"""Comprehensive unit and API integration tests for the 3 EDI enhancements:
1. Role-Based Project Search & Recommendations (Researcher / Final-Year / First-Year)
2. Industry Project Novelty Enhancement (Healthcare / FinTech domain awareness)
3. Three-Project Comparison & Transparent Weighted Ranking
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient

from app.main import app
from app.models import (
    DecisionResult,
    ExistingProject,
    FeasibilityCriterion,
    FeasibilityResult,
    FeatureComparison,
    NoveltyResult,
    ProjectProposal,
    ResearchEvidence,
    ResearchPaper,
)
from app.services.comparison_service import comparison_service
from app.services.industry_novelty_service import industry_novelty_service
from app.services.role_recommendation_service import role_recommendation_service


def _sample_evidence_bundle():
    proposal = ProjectProposal(
        title="Federated Transformer System for Smart Healthcare Triage",
        description="Use PyTorch, BERT, Solidity, IPFS, and React to automate patient clinical triage and consent.",
        objectives=["Automate emergency clinical triage", "Ensure decentralized consent audit"],
        domain="Healthcare",
        technologies=["Python", "PyTorch", "BERT", "Solidity", "IPFS", "Docker", "React"],
        keywords=["healthcare", "triage", "bert", "blockchain"],
    )
    evidence = ResearchEvidence(
        project=proposal,
        similar_papers=[
            ResearchPaper(
                title="Transformer Models in Emergency Clinical Triage",
                year=2024,
                similarity_score=0.72,
                shared_keywords=["triage", "bert", "healthcare"],
                shared_methodology=["transformer"],
            ),
            ResearchPaper(
                title="Blockchain Consent Auditing for Hospital Records",
                year=2023,
                similarity_score=0.61,
                shared_keywords=["blockchain", "consent"],
            ),
        ],
        similar_projects=[
            ExistingProject(
                name="clinical-triage-bert",
                language="Python",
                stars=120,
                similarity_score=0.65,
            )
        ],
        common_objectives=["Automate emergency clinical triage"],
        common_methods=["transformer"],
        common_technologies=["Python", "BERT"],
        evidence_source="member_1_api",
    )
    novelty = NoveltyResult(
        novelty_score=58.0,
        components={"new_objective": 50.0, "new_methodology": 65.0, "new_technology": 60.0},
        weights={"new_objective": 0.25, "new_methodology": 0.25, "new_technology": 0.15},
        novel_elements=["Technology: PyTorch", "Technology: IPFS", "Technology: Solidity"],
        existing_elements=["Objective: Automate emergency clinical triage", "Technology: BERT"],
        differences=["Combines triage NLP with decentralized IPFS consent"],
        explanation="Deterministic test novelty.",
    )
    feasibility = FeasibilityResult(
        feasibility_score=52.0,
        criteria=[
            FeasibilityCriterion(
                name="Technical complexity",
                score=42.0,
                status="assessed",
                reason="7 technologies require multi-tier integration.",
            ),
            FeasibilityCriterion(
                name="Dataset availability",
                score=None,
                status="unknown",
                reason="No benchmark license verified.",
            ),
        ],
    )
    comparisons = [
        FeatureComparison(
            feature="Technology: BERT",
            proposed="BERT",
            existing="BERT",
            difference="Direct text overlap with Transformer Models paper",
            is_novel=False,
        ),
        FeatureComparison(
            feature="Objective: Decentralized consent audit",
            proposed="Ensure decentralized consent audit",
            existing="No direct match",
            difference="No direct text match found in retrieved work",
            is_novel=True,
        ),
    ]
    decision = DecisionResult(
        overall_score=55.0,
        recommendation="PROCEED WITH MODIFICATIONS",
        reasons=["Moderate novelty with elevated 7-technology integration complexity."],
    )
    originality = {"originality_score": 0.48, "overlap_score": 0.52}
    understanding = {
        "domain": "Healthcare",
        "problem": "Hospital triage delay and fragmented patient consent records",
        "objectives": proposal.objectives,
        "methodology": ["transformer", "smart contracts"],
        "technologies": proposal.technologies,
    }
    return understanding, evidence, originality, novelty, feasibility, comparisons, decision


class TestRoleRecommendations(unittest.TestCase):
    def test_role_recommendations_differ_by_category(self):
        understanding, evidence, originality, novelty, feasibility, comparisons, decision = _sample_evidence_bundle()

        with patch("app.services.role_recommendation_service.llm_service.is_configured", return_value=False):
            researcher = role_recommendation_service.recommend(
                user_category="researcher",
                understanding=understanding,
                evidence=evidence,
                originality=originality,
                novelty=novelty,
                feasibility=feasibility,
                feature_comparisons=comparisons,
                decision=decision,
            )
            final_yr = role_recommendation_service.recommend(
                user_category="final_year_student",
                understanding=understanding,
                evidence=evidence,
                originality=originality,
                novelty=novelty,
                feasibility=feasibility,
                feature_comparisons=comparisons,
                decision=decision,
            )
            first_yr = role_recommendation_service.recommend(
                user_category="first_year_student",
                understanding=understanding,
                evidence=evidence,
                originality=originality,
                novelty=novelty,
                feasibility=feasibility,
                feature_comparisons=comparisons,
                decision=decision,
            )

        self.assertEqual(researcher["role_label"], "Researcher")
        self.assertEqual(final_yr["role_label"], "Final-Year Engineering Student")
        self.assertEqual(first_yr["role_label"], "First-Year Engineering Student")

        # Summaries and actionable recommendations must genuinely differ by user category
        self.assertNotEqual(researcher["summary"], final_yr["summary"])
        self.assertNotEqual(final_yr["summary"], first_yr["summary"])
        self.assertNotEqual(researcher["actionable_recommendations"], first_yr["actionable_recommendations"])

        # First-year student recommendation must flag advanced stack items & suggest simpler alternatives
        self.assertIn("Too Complex for 1st Year", first_yr["suitability_verdict"])
        self.assertTrue(any("Instead of" in r for r in first_yr["actionable_recommendations"]))
        self.assertLess(len(first_yr["recommended_tech_adjustments"]), len(researcher["recommended_tech_adjustments"]))


class TestIndustryNoveltyService(unittest.TestCase):
    def test_industry_domain_specificity(self):
        understanding, evidence, originality, novelty, feasibility, comparisons, decision = _sample_evidence_bundle()

        with patch("app.services.industry_novelty_service.llm_service.is_configured", return_value=False):
            hc_res = industry_novelty_service.analyze(
                industry_domain="Healthcare",
                current_solution="Manual hospital SQL portal with PDF attachments",
                industry_requirements="HIPAA compliance audit trail and clinician interpretability",
                current_technologies=["Python", "PyTorch", "React"],
                understanding=understanding,
                evidence=evidence,
                originality=originality,
                novelty=novelty,
                feasibility=feasibility,
                feature_comparisons=comparisons,
                decision=decision,
            )
            fin_res = industry_novelty_service.analyze(
                industry_domain="FinTech",
                current_solution="Static SQL fraud threshold batch rules",
                industry_requirements="Sub-100ms fraud SLA and adverse-action reason codes",
                current_technologies=["Python", "Scikit-learn", "PostgreSQL"],
                understanding={**understanding, "domain": "FinTech"},
                evidence=evidence,
                originality=originality,
                novelty=novelty,
                feasibility=feasibility,
                feature_comparisons=comparisons,
                decision=decision,
            )

        self.assertEqual(hc_res["detected_domain_category"], "healthcare")
        self.assertEqual(fin_res["detected_domain_category"], "fintech")
        self.assertTrue(len(hc_res["existing_in_industry"]) >= 2)
        self.assertTrue(len(hc_res["current_limitations"]) >= 2)
        self.assertTrue(len(hc_res["proposed_innovative_features"]) >= 3)

        hc_titles = " ".join(f["feature"] for f in hc_res["proposed_innovative_features"]).lower()
        fin_titles = " ".join(f["feature"] for f in fin_res["proposed_innovative_features"]).lower()
        self.assertNotEqual(hc_titles, fin_titles)
        self.assertTrue("clinical" in hc_titles or "fhir" in hc_titles or "privacy" in hc_titles)
        self.assertTrue("drift" in fin_titles or "reason-code" in fin_titles or "entity-linkage" in fin_titles)


class TestThreeProjectComparison(unittest.TestCase):
    def test_ranking_is_weighted_and_not_blindly_highest_originality(self):
        # Idea 1 has HIGHEST originality (90), but terrible feasibility (20) & huge 9-tech stack
        idea_high_orig_low_feas = {
            "project_id": "p-orig",
            "project_title": "Quantum Neuromorphic Blockchain Mesh",
            "originality_score": 90.0,
            "novelty_score": 45.0,
            "feasibility_score": 20.0,
            "decision": "RECONSIDER",
            "top_similar_papers": [{"title": "Related Quantum Net"}],
            "top_similar_repos": [],
            "similarity_stats": {"avg_similarity": 0.25},
            "novel_elements": ["Quantum Routing"],
            "existing_elements": ["Blockchain", "Mesh"],
            "feasibility_criteria": [{"name": "Technical complexity", "score": 20.0}],
            "technologies": ["Qiskit", "CUDA", "Solidity", "Rust", "Kubernetes", "IPFS", "gRPC", "C++", "PyTorch"],
            "understanding": {"objectives": ["Build prototype"]},
            "has_dataset": False,
            "has_expected_outcome": False,
            "role_recommendations": {"actionable_recommendations": ["Reduce stack size"]},
        }
        # Idea 2 has moderate originality (62) + high feasibility (85) + good novelty (74) + dataset & outcome
        idea_balanced_winner = {
            "project_id": "p-best",
            "project_title": "Explainable Early Sepsis Screening Assistant",
            "originality_score": 62.0,
            "novelty_score": 74.0,
            "feasibility_score": 85.0,
            "decision": "PROCEED",
            "top_similar_papers": [{"title": "Sepsis ML Baseline"}, {"title": "ICU Alert Systems"}],
            "top_similar_repos": [{"name": "icu-risk-score"}],
            "similarity_stats": {"avg_similarity": 0.35},
            "novel_elements": ["SHAP Alerting", "Calibration Gate", "FHIR Hook"],
            "existing_elements": ["Logistic Baseline"],
            "feasibility_criteria": [{"name": "Technical complexity", "score": 80.0}],
            "technologies": ["Python", "Scikit-learn", "FastAPI", "React"],
            "understanding": {"objectives": ["Predict sepsis risk", "Provide SHAP explanation", "Export FHIR alerts"]},
            "has_dataset": True,
            "has_expected_outcome": True,
            "role_recommendations": {"actionable_recommendations": ["Add temporal AUC ablation"]},
        }
        # Idea 3 has weak originality (30) and low novelty (28)
        idea_weak_clone = {
            "project_id": "p-clone",
            "project_title": "Standard To-Do Web App",
            "originality_score": 30.0,
            "novelty_score": 28.0,
            "feasibility_score": 90.0,
            "decision": "REJECT",
            "top_similar_papers": [{"title": "CRUD Web Frameworks"}],
            "top_similar_repos": [{"name": "todo-react"}, {"name": "todo-app"}, {"name": "task-crud"}],
            "similarity_stats": {"avg_similarity": 0.80},
            "novel_elements": [],
            "existing_elements": ["CRUD", "React", "REST"],
            "feasibility_criteria": [{"name": "Technical complexity", "score": 92.0}],
            "technologies": ["React", "FastAPI"],
            "understanding": {"objectives": ["Manage tasks"]},
            "has_dataset": False,
            "has_expected_outcome": True,
            "role_recommendations": {"actionable_recommendations": ["Add real domain novelty"]},
        }

        with patch("app.services.comparison_service.llm_service.is_configured", return_value=False):
            result = comparison_service.compare(
                evaluated_projects=[idea_high_orig_low_feas, idea_balanced_winner, idea_weak_clone],
                user_category="final_year_student",
            )

        self.assertEqual(result["recommended_project"]["project_id"], "p-best")
        self.assertEqual(result["ranked_projects"][0]["rank"], 1)
        self.assertEqual(result["ranked_projects"][1]["rank"], 2)
        self.assertEqual(result["ranked_projects"][2]["rank"], 3)
        self.assertIn("NOT selected merely on originality", result["recommended_project"]["why_recommended"])

        # Custom weight validation
        norm = comparison_service.resolve_weights("researcher", {"novelty": 0.5, "feasibility": 0.5})
        self.assertAlmostEqual(sum(norm.values()), 1.0, places=3)
        with self.assertRaises(ValueError):
            comparison_service.resolve_weights("researcher", {"novelty": -0.2})


class TestEnhancementEndpoints(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_role_industry_and_compare_api_endpoints(self):
        fake_vec = [0.05] * 384
        fake_papers = {
            "project_id": "mock",
            "total_found": 2,
            "documents": [
                {
                    "title": "Deep Learning Approaches for Automated Radiology Screening",
                    "abstract": "CNN and Vision Transformer screening on Chest X-Ray datasets with PyTorch.",
                    "authors": ["A. Researcher"],
                    "year": 2024,
                    "venue": "IEEE TMI",
                    "source": "Semantic Scholar",
                    "url": "https://example.org/paper1",
                    "embedding": fake_vec,
                },
                {
                    "title": "Explainable Clinical Decision Support Systems in Hospital Triage",
                    "abstract": "SHAP explainability integrated with Python FastAPI clinical workflows.",
                    "authors": ["B. Scientist"],
                    "year": 2023,
                    "venue": "AMIA",
                    "source": "OpenAlex",
                    "url": "https://example.org/paper2",
                    "embedding": [0.04] * 384,
                },
            ],
        }
        fake_repos = {
            "project_id": "mock",
            "total_found": 1,
            "repositories": [
                {
                    "name": "medical-xray-cnn",
                    "full_name": "org/medical-xray-cnn",
                    "description": "PyTorch chest x-ray classifier in Python",
                    "language": "Python",
                    "stars": 85,
                    "url": "https://github.com/org/medical-xray-cnn",
                    "topics": ["healthcare", "pytorch"],
                    "embedding": fake_vec,
                }
            ],
        }

        with (
            patch("app.routers.analysis.embedding_service.generate_embedding", return_value=fake_vec),
            patch("app.routers.embeddings.embedding_service.generate_embedding", return_value=fake_vec),
            patch("app.routers.analysis.research_service.search_for_project", new=AsyncMock(return_value=fake_papers)),
            patch("app.routers.analysis.github_service.search_for_project", new=AsyncMock(return_value=fake_repos)),
            patch("app.services.llm_service.llm_service.is_configured", return_value=False),
            patch("app.services.role_recommendation_service.llm_service.is_configured", return_value=False),
            patch("app.services.industry_novelty_service.llm_service.is_configured", return_value=False),
            patch("app.services.comparison_service.llm_service.is_configured", return_value=False),
        ):
            # 1. Existing project -> understand -> full analysis with user_category
            create_resp = self.client.post(
                "/api/projects",
                json={
                    "title": "Explainable Pneumonia Detection Dashboard",
                    "description": "Build a chest X-ray screening dashboard using PyTorch and Grad-CAM heatmaps.",
                    "problem_statement": "Doctors distrust opaque CNN lung classification tools without heatmaps.",
                    "objectives": "1. Train classifier 2. Render Grad-CAM heatmaps 3. Export clinical report",
                    "technologies": "Python, PyTorch, FastAPI, React, Grad-CAM",
                    "dataset": "NIH ChestX-ray8 dataset",
                    "expected_outcome": "Interactive web prototype with AUROC evaluation",
                    "application_area": "Healthcare",
                    "user_category": "researcher",
                },
            )
            self.assertEqual(create_resp.status_code, 201, create_resp.text)
            pid = create_resp.json()["id"]

            und_resp = self.client.post(f"/api/projects/{pid}/understand")
            self.assertEqual(und_resp.status_code, 200)

            full_resp = self.client.post(f"/api/analysis/full/{pid}", json={"top_k": 5})
            self.assertEqual(full_resp.status_code, 200, full_resp.text)
            full_data = full_resp.json()
            self.assertEqual(full_data["user_category"], "researcher")
            self.assertEqual(full_data["role_recommendations"]["role_label"], "Researcher")
            self.assertTrue(full_data["has_pdf_report"])
            self.assertTrue(full_data["has_html_dashboard"])

            # Check existing PDF/HTML report & history still succeed
            self.assertEqual(self.client.get(f"/api/analysis/report/{pid}/pdf").status_code, 200)
            self.assertEqual(self.client.get(f"/api/analysis/report/{pid}/html").status_code, 200)
            self.assertEqual(self.client.get("/api/analysis/history").status_code, 200)

            # 2. Switch role on the same project via POST /api/analysis/role-recommend
            role_resp = self.client.post(
                "/api/analysis/role-recommend",
                json={"project_id": pid, "user_category": "first_year_student"},
            )
            self.assertEqual(role_resp.status_code, 200, role_resp.text)
            self.assertEqual(role_resp.json()["role_recommendations"]["role_label"], "First-Year Engineering Student")
            self.assertNotEqual(
                role_resp.json()["role_recommendations"]["summary"],
                full_data["role_recommendations"]["summary"],
            )

            # 3. Industry novelty enhancement endpoint
            ind_resp = self.client.post(
                "/api/analysis/industry",
                json={
                    "industry_domain": "Healthcare",
                    "title": "Clinical X-Ray Triage Queue and Consent Portal",
                    "description": "Automate radiology triage queues and capture patient sharing consent in clinics.",
                    "problem_statement": "Radiology clinics suffer from unprioritized image backlogs and manual consent forms.",
                    "current_solution": "Hospital PACS folder queue with manual Excel logging",
                    "industry_requirements": "HL7 FHIR integration, clinician explainability, audit trail",
                    "technologies": "Python, PyTorch, FastAPI, PostgreSQL",
                    "user_category": "final_year_student",
                },
            )
            self.assertEqual(ind_resp.status_code, 200, ind_resp.text)
            ind_data = ind_resp.json()
            self.assertEqual(ind_data["industry_novelty"]["detected_domain_category"], "healthcare")
            self.assertTrue(len(ind_data["industry_novelty"]["proposed_innovative_features"]) >= 3)

            # 4. Three-project comparison endpoint
            cmp_resp = self.client.post(
                "/api/analysis/compare",
                json={
                    "user_category": "final_year_student",
                    "projects": [
                        {
                            "title": "Chest X-Ray Screening with Grad-CAM",
                            "description": "Classify lung nodules from X-ray scans and show heatmaps in React.",
                            "objectives": "Train CNN and build web viewer",
                            "technologies": "Python, PyTorch, FastAPI, React",
                            "dataset": "NIH ChestX-ray8",
                            "expected_outcome": "Tested web screening prototype",
                            "application_area": "Healthcare",
                        },
                        {
                            "title": "Smart Campus Energy Dashboard",
                            "description": "Monitor classroom electricity consumption with Raspberry Pi sensors and Python.",
                            "objectives": "Collect sensor metrics and plot anomaly charts",
                            "technologies": "Python, SQLite, Flask",
                            "application_area": "IoT",
                        },
                        {
                            "title": "Distributed Zero-Knowledge Supply Ledger",
                            "description": "Track supply shipments using zk-SNARKs, Solidity, Rust, IPFS, and Kafka.",
                            "objectives": "Implement custom zero-knowledge proofs over blockchain",
                            "technologies": "Rust, Solidity, IPFS, Kafka, Kubernetes, React, Go",
                            "application_area": "Blockchain",
                        },
                    ],
                },
            )
            self.assertEqual(cmp_resp.status_code, 200, cmp_resp.text)
            cmp_data = cmp_resp.json()
            self.assertEqual(len(cmp_data["comparison"]["comparison_table"]), 3)
            self.assertEqual(len(cmp_data["comparison"]["ranked_projects"]), 3)
            self.assertEqual(len(cmp_data["project_analyses"]), 3)
            self.assertTrue(cmp_data["comparison"]["recommended_project"]["why_recommended"])


if __name__ == "__main__":
    unittest.main()

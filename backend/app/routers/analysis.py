"""
Unified Analysis Router
=======================
Complete academic validation pipeline connecting:
Member 1: Project -> Understand -> Search -> Similarity -> Overlap -> Originality -> Evidence
Member 2: Evidence -> Novelty -> Feasibility -> RAG -> LLM -> Agents -> Decision -> Roadmap -> PDF

Endpoints:
    POST /analysis/full/{project_id}       - Run complete unified pipeline
    GET  /analysis/history                 - List previously completed analyses
    GET  /analysis/result/{project_id}     - Get cached/persisted AnalysisResponse
    GET  /analysis/evidence/{project_id}   - Get full Member 1 evidence package
    GET  /analysis/validation/{project_id} - Get full Member 2 validation result
    GET  /analysis/report/{project_id}/pdf  - Download ReportLab PDF report
    GET  /analysis/report/{project_id}/html - View standalone HTML dashboard
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
from pathlib import Path
import time
import logging

from app.db.database import get_db_status
from app.db.repository import project_repository
from app.routers.projects import projects_store
from app.services.embedding_service import embedding_service
from app.services.research_retrieval import research_service
from app.services.github_retrieval import github_service
from app.services.similarity_service import similarity_service
from app.services.vector_search_service import vector_search_service
from app.services.overlap_analysis import overlap_service
from app.services.originality_service import originality_service
from app.services.evidence_service import evidence_service
from app.services.validation_pipeline import run_validation_pipeline
from app.services.storage_service import OUTPUT_DIR

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analysis", tags=["Analysis"])

# In-memory caches backed by PostgreSQL + JSON persistence
evidence_cache: Dict[str, Dict] = {}
validation_cache: Dict[str, Dict] = {}
analysis_cache: Dict[str, Dict] = {}


class AnalysisRequest(BaseModel):
    max_academic_results: int = Field(default=10, ge=1, le=50)
    max_github_results: int = Field(default=10, ge=1, le=30)
    top_k: int = Field(default=10, ge=1, le=50)


class AnalysisResponse(BaseModel):
    project_id: str
    project_title: str
    originality_score: float
    overlap_score: float
    indicator: str
    interpretation: str
    reasons: List[str]
    disclaimer: str
    top_similar_papers: List[Dict[str, Any]]
    top_similar_repos: List[Dict[str, Any]]
    similarity_stats: Dict[str, Any]
    overlap_aggregate: Dict[str, Any]
    pipeline_duration_seconds: float
    originality_components: Optional[Dict[str, float]] = None
    storage_backend: str = "json_fallback"
    vector_retrieval_backend: str = "in_memory_cosine"
    similar_past_projects: List[Dict[str, Any]] = Field(default_factory=list)

    # Member 2 Unified Validation Additions
    novelty_score: Optional[float] = None
    feasibility_score: Optional[float] = None
    overall_score: Optional[float] = None
    recommendation: Optional[str] = None
    decision_reasons: Optional[List[str]] = None
    decision_factors: Optional[Dict[str, List[str]]] = None
    decision_unknown_factors: Optional[List[str]] = None
    feature_comparisons: Optional[List[Dict[str, Any]]] = None
    feasibility_criteria: Optional[List[Dict[str, Any]]] = None
    explainability: Optional[Dict[str, Any]] = None
    rag_summary: Optional[Dict[str, Any]] = None
    llm_explanation: Optional[Dict[str, Any]] = None
    agents: Optional[List[Dict[str, Any]]] = None
    supervisor_summary: Optional[str] = None
    roadmap_phases: Optional[List[Dict[str, Any]]] = None
    roadmap_considerations: Optional[List[str]] = None
    has_pdf_report: bool = False
    has_html_dashboard: bool = False


@router.post(
    "/full/{project_id}",
    response_model=AnalysisResponse,
    summary="Run complete unified analysis and validation pipeline",
)
async def run_full_analysis(project_id: str, request: AnalysisRequest = AnalysisRequest()):
    """Run the complete unified Member 1 + Member 2 academic validation pipeline."""
    start = time.time()

    if project_id not in projects_store:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")

    project = projects_store[project_id]
    understanding = project.get("understanding")
    if not understanding:
        raise HTTPException(
            status_code=400,
            detail="Project not understood. Run POST /api/projects/{id}/understand first.",
        )

    try:
        # Step 1: Project embedding
        canonical = project.get("canonical_representation", "")
        project_embedding = project.get("embedding")
        if not project_embedding and canonical:
            project_embedding = embedding_service.generate_embedding(canonical)
            project["embedding"] = project_embedding
            project_repository.upsert_project(project, projects_store)

        # Step 2: Academic search
        research_results = research_service.get_cached_results(project_id)
        if not research_results:
            research_results = await research_service.search_for_project(
                project_data=project,
                understanding=understanding,
                max_results_per_source=request.max_academic_results,
                generate_embeddings=True,
            )

        # Step 3: GitHub search
        github_results = github_service.get_cached_results(project_id)
        if not github_results:
            github_results = await github_service.search_for_project(
                project_data=project,
                understanding=understanding,
                max_results=request.max_github_results,
                generate_embeddings=True,
            )

        research_docs = research_results.get("documents", [])
        github_repos = github_results.get("repositories", [])

        # Store retrieved docs/repos + 384-D embeddings in PostgreSQL/pgvector when active
        project_repository.save_retrieval_vectors(project_id, research_docs, github_repos)

        # Step 4: Similarity ranking (pgvector Top-K when available, else in-memory cosine)
        research_scored = []
        github_scored = []
        similar_past_projects = []
        sim_stats = {}
        vector_backend = "in_memory_cosine"

        if project_embedding:
            pgvec_papers = vector_search_service.search_similar_papers(
                project_id, project_embedding, k=request.top_k, understanding=understanding
            )
            pgvec_repos = vector_search_service.search_similar_repos(
                project_id, project_embedding, k=request.top_k, understanding=understanding
            )
            similar_past_projects = vector_search_service.search_similar_projects(
                project_embedding, exclude_project_id=project_id, k=5
            )

            if pgvec_papers is not None and pgvec_repos is not None:
                research_scored = pgvec_papers
                github_scored = pgvec_repos
                vector_backend = "pgvector_cosine"
            else:
                research_scored = similarity_service.get_top_k(
                    project_embedding, research_docs, k=request.top_k, understanding=understanding
                )
                github_scored = similarity_service.get_top_k(
                    project_embedding, github_repos, k=request.top_k, understanding=understanding
                )

            sim_stats = similarity_service.compute_statistics(
                research_scored + github_scored
            )

        # Step 5: Overlap analysis
        all_scored = research_scored + github_scored
        overlap_results = overlap_service.analyze_all_overlaps(
            understanding, all_scored
        )
        overlap_aggregate = overlap_service.compute_aggregate_overlap(overlap_results)

        # Step 6: Originality analysis
        originality = originality_service.analyze(
            similarity_stats=sim_stats,
            overlap_aggregate=overlap_aggregate,
            top_similar=overlap_results,
            project_concepts=understanding,
        )

        # Step 7: Evidence package (Member 1 final deliverable)
        similarity_combined = {
            "research": research_scored,
            "github": github_scored,
            "statistics": sim_stats,
        }
        evidence = evidence_service.generate_evidence(
            project_data=project,
            understanding=understanding,
            research_results=research_results,
            github_results=github_results,
            similarity_results=similarity_combined,
            overlap_results=overlap_results,
            overlap_aggregate=overlap_aggregate,
            originality=originality,
        )
        evidence_cache[project_id] = evidence

        # Step 8: Member 2 Validation Pipeline + External LLM grounded explanations
        output_dir = OUTPUT_DIR / project_id
        orig_score_100 = round(float(originality.get("originality_score", 0.0)) * 100, 2)
        member2_results = run_validation_pipeline(
            evidence_input=evidence,
            originality_score=orig_score_100,
            output_dir=output_dir,
        )
        validation_cache[project_id] = member2_results

        duration = round(time.time() - start, 2)
        db_status = get_db_status()

        novelty_res = member2_results["novelty"]
        feasibility_res = member2_results["feasibility"]
        explainability_res = member2_results["explainability"]
        rag_res = member2_results["rag"]
        llm_expl = member2_results.get("llm_explanation")
        multi_agent_res = member2_results["multi_agent"]
        decision_res = member2_results["decision"]
        roadmap_res = member2_results["roadmap"]
        feature_comparisons_list = [fc.model_dump() for fc in member2_results["feature_comparisons"]]
        feasibility_criteria_list = [c.model_dump() for c in feasibility_res.criteria]
        agents_list = [a.model_dump() for a in multi_agent_res.agents]
        roadmap_phases_list = [p.model_dump() for p in roadmap_res.phases]
        has_pdf = bool(member2_results.get("pdf_path") and Path(member2_results["pdf_path"]).exists())
        has_html = bool(member2_results.get("dashboard_html"))

        response_obj = AnalysisResponse(
            project_id=project_id,
            project_title=project.get("title", ""),
            originality_score=originality["originality_score"],
            overlap_score=originality["overlap_score"],
            indicator=originality["indicator"],
            interpretation=originality["interpretation"],
            reasons=originality["reasons"],
            disclaimer=originality["disclaimer"],
            originality_components=originality.get("component_scores"),
            storage_backend=db_status["backend"],
            vector_retrieval_backend=vector_backend,
            similar_past_projects=similar_past_projects,
            top_similar_papers=[
                {
                    "title": d.get("title", ""),
                    "authors": d.get("authors", [])[:3],
                    "venue": d.get("venue", ""),
                    "source": d.get("source", ""),
                    "similarity_score": d.get("similarity_score", 0),
                    "year": d.get("year"),
                    "url": d.get("url", ""),
                }
                for d in research_scored[:6]
            ],
            top_similar_repos=[
                {
                    "name": d.get("name", d.get("title", "")),
                    "full_name": d.get("full_name", ""),
                    "description": d.get("description", ""),
                    "language": d.get("language", ""),
                    "url": d.get("url", ""),
                    "stars": d.get("stars", 0),
                    "similarity_score": d.get("similarity_score", 0),
                }
                for d in github_scored[:6]
            ],
            similarity_stats=sim_stats,
            overlap_aggregate=overlap_aggregate,
            pipeline_duration_seconds=duration,
            novelty_score=novelty_res.novelty_score,
            feasibility_score=feasibility_res.feasibility_score,
            overall_score=decision_res.overall_score,
            recommendation=decision_res.recommendation,
            decision_reasons=decision_res.reasons,
            decision_factors=decision_res.factors,
            decision_unknown_factors=decision_res.unknown_factors,
            feature_comparisons=feature_comparisons_list,
            feasibility_criteria=feasibility_criteria_list,
            explainability=explainability_res.model_dump(),
            rag_summary={
                "reasoning": rag_res.reasoning,
                "mode": rag_res.mode,
                "evidence_used": rag_res.evidence_used,
                "limitations": rag_res.limitations,
            },
            llm_explanation=llm_expl,
            agents=agents_list,
            supervisor_summary=multi_agent_res.supervisor_summary,
            roadmap_phases=roadmap_phases_list,
            roadmap_considerations=roadmap_res.considerations,
            has_pdf_report=has_pdf,
            has_html_dashboard=has_html,
        )

        response_dict = response_obj.model_dump()
        analysis_cache[project_id] = response_dict
        project_repository.save_full_analysis(
            project_id=project_id,
            project_title=project.get("title", ""),
            research_scored=research_scored,
            github_scored=github_scored,
            overlap_results=overlap_results,
            originality=originality,
            member2_results=member2_results,
            evidence=evidence,
            analysis_response=response_dict,
        )

        return response_obj

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.get("/history", summary="List previously completed validation analyses")
async def get_analysis_history():
    """Return a list of all previously completed project analyses (PostgreSQL or JSON)."""
    return {"analyses": project_repository.list_history()}


@router.get("/result/{project_id}", response_model=AnalysisResponse, summary="Get saved analysis result")
async def get_analysis_result(project_id: str):
    """Retrieve a cached or persisted AnalysisResponse for a project."""
    if project_id in analysis_cache:
        return analysis_cache[project_id]
    persisted = project_repository.get_saved_artifact(project_id, "analysis_response")
    if persisted:
        analysis_cache[project_id] = persisted
        return persisted
    raise HTTPException(status_code=404, detail="No analysis result found. Run POST /api/analysis/full/{id} first.")


@router.get("/evidence/{project_id}", summary="Get full evidence package")
async def get_evidence(project_id: str):
    """Get the full structured Member 1 evidence package for a project."""
    if project_id in evidence_cache:
        return evidence_cache[project_id]
    persisted = project_repository.get_saved_artifact(project_id, "evidence")
    if persisted:
        evidence_cache[project_id] = persisted
        return persisted
    raise HTTPException(status_code=404, detail="No evidence found. Run POST /api/analysis/full/{id} first.")


@router.get("/validation/{project_id}", summary="Get full Member 2 validation result")
async def get_validation(project_id: str):
    """Get the complete Member 2 validation result contract."""
    if project_id in validation_cache:
        return validation_cache[project_id]["final_result"].model_dump()
    persisted = project_repository.get_saved_artifact(project_id, "validation")
    if persisted:
        return persisted
    raise HTTPException(status_code=404, detail="No validation result found. Run POST /api/analysis/full/{id} first.")


@router.get("/report/{project_id}/pdf", summary="Download official PDF report")
async def download_pdf_report(project_id: str):
    """Download the official ReportLab academic evaluation PDF report."""
    pdf_path = None
    if project_id in validation_cache:
        pdf_path = validation_cache[project_id].get("pdf_path")
    if not pdf_path:
        candidate = OUTPUT_DIR / project_id / "report.pdf"
        if candidate.exists():
            pdf_path = candidate

    if not pdf_path or not Path(pdf_path).exists():
        raise HTTPException(status_code=404, detail="PDF report artifact not found on server.")

    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"{project_id}_academic_validation_report.pdf",
    )


@router.get("/report/{project_id}/html", summary="View standalone HTML dashboard")
async def view_html_dashboard(project_id: str):
    """View the standalone HTML validation dashboard."""
    dashboard_html = None
    if project_id in validation_cache:
        dashboard_html = validation_cache[project_id].get("dashboard_html")
    if not dashboard_html:
        candidate = OUTPUT_DIR / project_id / "dashboard.html"
        if candidate.exists():
            dashboard_html = candidate.read_text(encoding="utf-8")

    if not dashboard_html:
        raise HTTPException(status_code=404, detail="Dashboard HTML not found.")

    return HTMLResponse(content=dashboard_html)

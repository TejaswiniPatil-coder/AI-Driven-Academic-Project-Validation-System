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
from datetime import datetime
from pathlib import Path
import time
import uuid
import logging

from app.db.database import get_db_status
from app.db.repository import project_repository
from app.routers.projects import projects_store
from app.schemas.project import ProjectCreate, UserCategoryType
from app.services.project_understanding import project_understanding
from app.services.embedding_service import embedding_service
from app.services.research_retrieval import research_service
from app.services.github_retrieval import github_service
from app.services.similarity_service import similarity_service
from app.services.vector_search_service import vector_search_service
from app.services.overlap_analysis import overlap_service
from app.services.originality_service import originality_service
from app.services.evidence_service import evidence_service
from app.services.validation_pipeline import run_validation_pipeline
from app.services.role_recommendation_service import role_recommendation_service
from app.services.industry_novelty_service import industry_novelty_service
from app.services.comparison_service import comparison_service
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
    user_category: Optional[UserCategoryType] = Field(
        default=None,
        description="Optional override for user category: researcher, final_year_student, first_year_student",
    )


class RoleRecommendRequest(BaseModel):
    user_category: UserCategoryType = Field(default="final_year_student")
    project_id: Optional[str] = None
    project: Optional[ProjectCreate] = None
    max_academic_results: int = Field(default=8, ge=1, le=30)
    max_github_results: int = Field(default=8, ge=1, le=20)
    top_k: int = Field(default=8, ge=1, le=30)


class IndustryProjectRequest(BaseModel):
    industry_domain: str = Field(..., min_length=2, max_length=200)
    title: str = Field(..., min_length=5, max_length=500)
    description: str = Field(..., min_length=20, max_length=5000)
    problem_statement: Optional[str] = Field(default=None, max_length=3000)
    current_solution: str = Field(default="", max_length=3000)
    industry_requirements: str = Field(default="", max_length=3000)
    technologies: Optional[str] = Field(default=None, max_length=2000)
    objectives: Optional[str] = Field(default=None, max_length=3000)
    methodology: Optional[str] = Field(default=None, max_length=3000)
    dataset: Optional[str] = Field(default=None, max_length=2000)
    expected_outcome: Optional[str] = Field(default=None, max_length=2000)
    user_category: UserCategoryType = Field(default="final_year_student")
    max_academic_results: int = Field(default=8, ge=1, le=30)
    max_github_results: int = Field(default=8, ge=1, le=20)
    top_k: int = Field(default=8, ge=1, le=30)


class ProjectComparisonRequest(BaseModel):
    projects: List[ProjectCreate] = Field(..., min_length=3, max_length=3)
    user_category: UserCategoryType = Field(default="final_year_student")
    weights: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional custom scoring weights (e.g. originality, novelty, research_gap, feasibility, complexity_manageability, impact, role_suitability)",
    )
    max_academic_results: int = Field(default=6, ge=1, le=30)
    max_github_results: int = Field(default=6, ge=1, le=20)
    top_k: int = Field(default=6, ge=1, le=30)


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
    user_category: str = "final_year_student"
    role_recommendations: Optional[Dict[str, Any]] = None


def _store_and_understand_project(payload: ProjectCreate, application_area_override: Optional[str] = None) -> tuple[str, Dict[str, Any]]:
    """Create a project record, run project understanding, and store it."""
    project_id = str(uuid.uuid4())
    now = datetime.utcnow()
    project_data: Dict[str, Any] = {
        "id": project_id,
        "title": payload.title,
        "description": payload.description,
        "problem_statement": payload.problem_statement,
        "objectives": payload.objectives,
        "methodology": payload.methodology,
        "technologies": payload.technologies,
        "dataset": payload.dataset,
        "expected_outcome": payload.expected_outcome,
        "application_area": application_area_override or payload.application_area,
        "keywords": payload.keywords,
        "abstract": payload.abstract,
        "user_category": payload.user_category or "final_year_student",
        "domain": None,
        "extracted_keywords": None,
        "extracted_concepts": None,
        "canonical_representation": None,
        "understanding": None,
        "created_at": now,
        "updated_at": now,
    }
    understanding = project_understanding.analyze(project_data)
    project_data["domain"] = understanding["domain"]
    project_data["extracted_keywords"] = understanding["keywords"]
    project_data["extracted_concepts"] = {
        "domain": understanding["domain"],
        "problem": understanding["problem"],
        "main_task": understanding["main_task"],
        "objectives": understanding["objectives"],
        "methodology": understanding["methodology"],
        "technologies": understanding["technologies"],
        "key_concepts": understanding["key_concepts"],
    }
    project_data["canonical_representation"] = understanding["canonical_representation"]
    project_data["understanding"] = understanding
    projects_store[project_id] = project_data
    project_repository.upsert_project(project_data, projects_store)
    return project_id, project_data


async def _execute_pipeline_for_project(
    project_id: str,
    project: Dict[str, Any],
    *,
    max_academic_results: int = 10,
    max_github_results: int = 10,
    top_k: int = 10,
    user_category: Optional[UserCategoryType] = None,
) -> tuple[AnalysisResponse, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Execute the full Member 1 + Member 2 + Role Recommendation pipeline."""
    start = time.time()
    understanding = project.get("understanding")
    if not understanding:
        raise HTTPException(
            status_code=400,
            detail="Project not understood. Run POST /api/projects/{id}/understand first.",
        )

    effective_role: UserCategoryType = user_category or project.get("user_category") or "final_year_student"
    project["user_category"] = effective_role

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
            max_results_per_source=max_academic_results,
            generate_embeddings=True,
        )

    # Step 3: GitHub search
    github_results = github_service.get_cached_results(project_id)
    if not github_results:
        github_results = await github_service.search_for_project(
            project_data=project,
            understanding=understanding,
            max_results=max_github_results,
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
            project_id, project_embedding, k=top_k, understanding=understanding
        )
        pgvec_repos = vector_search_service.search_similar_repos(
            project_id, project_embedding, k=top_k, understanding=understanding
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
                project_embedding, research_docs, k=top_k, understanding=understanding
            )
            github_scored = similarity_service.get_top_k(
                project_embedding, github_repos, k=top_k, understanding=understanding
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

    # Step 9: Role-tailored recommendations using computed evidence & scores
    role_recs = role_recommendation_service.recommend(
        user_category=effective_role,
        understanding=understanding,
        evidence=member2_results["evidence"],
        originality=originality,
        novelty=member2_results["novelty"],
        feasibility=member2_results["feasibility"],
        feature_comparisons=member2_results["feature_comparisons"],
        decision=member2_results["decision"],
    )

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
        user_category=effective_role,
        role_recommendations=role_recs,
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

    return response_obj, evidence, member2_results, originality


@router.post(
    "/full/{project_id}",
    response_model=AnalysisResponse,
    summary="Run complete unified analysis and validation pipeline",
)
async def run_full_analysis(project_id: str, request: AnalysisRequest = AnalysisRequest()):
    """Run the complete unified Member 1 + Member 2 academic validation pipeline."""
    if project_id not in projects_store:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")

    project = projects_store[project_id]
    try:
        response_obj, _, _, _ = await _execute_pipeline_for_project(
            project_id,
            project,
            max_academic_results=request.max_academic_results,
            max_github_results=request.max_github_results,
            top_k=request.top_k,
            user_category=request.user_category,
        )
        return response_obj
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.post(
    "/role-recommend",
    summary="Generate role-tailored recommendations for an existing or inline project",
)
async def recommend_for_role(request: RoleRecommendRequest):
    """Return recommendations tailored specifically to Researcher, Final-Year, or First-Year Student."""
    try:
        if request.project_id:
            if request.project_id not in projects_store:
                raise HTTPException(status_code=404, detail=f"Project '{request.project_id}' not found")
            project = projects_store[request.project_id]
            if not project.get("understanding"):
                understanding = project_understanding.analyze(project)
                project["understanding"] = understanding
                project["canonical_representation"] = understanding["canonical_representation"]
                project["domain"] = understanding["domain"]
            response_obj, _, _, _ = await _execute_pipeline_for_project(
                request.project_id,
                project,
                max_academic_results=request.max_academic_results,
                max_github_results=request.max_github_results,
                top_k=request.top_k,
                user_category=request.user_category,
            )
            return {
                "project_id": request.project_id,
                "user_category": request.user_category,
                "role_recommendations": response_obj.role_recommendations,
                "analysis": response_obj.model_dump(),
            }

        if request.project is not None:
            payload = request.project.model_copy(update={"user_category": request.user_category})
            pid, project_data = _store_and_understand_project(payload)
            response_obj, _, _, _ = await _execute_pipeline_for_project(
                pid,
                project_data,
                max_academic_results=request.max_academic_results,
                max_github_results=request.max_github_results,
                top_k=request.top_k,
                user_category=request.user_category,
            )
            return {
                "project_id": pid,
                "user_category": request.user_category,
                "role_recommendations": response_obj.role_recommendations,
                "analysis": response_obj.model_dump(),
            }

        raise HTTPException(status_code=400, detail="Provide either 'project_id' or 'project'.")
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Role recommendation failed: {str(e)}")


@router.post(
    "/industry",
    summary="Analyze an industry project and recommend evidence-backed novelty enhancements",
)
async def analyze_industry_project(request: IndustryProjectRequest):
    """Run the full pipeline plus Industry Novelty Enhancement analysis."""
    try:
        enriched_description = request.description.strip()
        if request.current_solution.strip():
            enriched_description += f"\n\nCurrent Industry Solution: {request.current_solution.strip()}"
        if request.industry_requirements.strip():
            enriched_description += f"\n\nIndustry Requirements & Constraints: {request.industry_requirements.strip()}"

        payload = ProjectCreate(
            title=request.title,
            description=enriched_description[:5000],
            problem_statement=request.problem_statement,
            objectives=request.objectives,
            methodology=request.methodology,
            technologies=request.technologies,
            dataset=request.dataset,
            expected_outcome=request.expected_outcome,
            application_area=request.industry_domain,
            user_category=request.user_category,
        )
        project_id, project_data = _store_and_understand_project(
            payload, application_area_override=request.industry_domain
        )
        response_obj, _, member2_results, originality = await _execute_pipeline_for_project(
            project_id,
            project_data,
            max_academic_results=request.max_academic_results,
            max_github_results=request.max_github_results,
            top_k=request.top_k,
            user_category=request.user_category,
        )

        raw_techs = [t.strip() for t in (request.technologies or "").split(",") if t.strip()]
        industry_analysis = industry_novelty_service.analyze(
            industry_domain=request.industry_domain,
            current_solution=request.current_solution,
            industry_requirements=request.industry_requirements,
            current_technologies=raw_techs,
            understanding=project_data["understanding"],
            evidence=member2_results["evidence"],
            originality=originality,
            novelty=member2_results["novelty"],
            feasibility=member2_results["feasibility"],
            feature_comparisons=member2_results["feature_comparisons"],
            decision=member2_results["decision"],
        )

        return {
            "project_id": project_id,
            "analysis": response_obj.model_dump(),
            "industry_novelty": industry_analysis,
        }
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Industry novelty analysis failed: {str(e)}")


@router.post(
    "/compare",
    summary="Independently evaluate 3 project ideas and recommend the best one",
)
async def compare_three_projects(request: ProjectComparisonRequest):
    """Run Member 1 + Member 2 pipelines on 3 ideas and rank them with configurable weights."""
    try:
        evaluated_items: List[Dict[str, Any]] = []
        full_analyses: List[Dict[str, Any]] = []

        for proj_payload in request.projects:
            payload_with_role = proj_payload.model_copy(update={"user_category": request.user_category})
            pid, project_data = _store_and_understand_project(payload_with_role)
            response_obj, _, member2_results, _ = await _execute_pipeline_for_project(
                pid,
                project_data,
                max_academic_results=request.max_academic_results,
                max_github_results=request.max_github_results,
                top_k=request.top_k,
                user_category=request.user_category,
            )
            resp_dict = response_obj.model_dump()
            full_analyses.append(resp_dict)

            understanding = project_data.get("understanding") or {}
            novelty_res = member2_results["novelty"]
            evaluated_items.append({
                "project_id": pid,
                "project_title": response_obj.project_title,
                "originality_score": round(float(response_obj.originality_score) * 100, 2),
                "novelty_score": response_obj.novelty_score,
                "feasibility_score": response_obj.feasibility_score,
                "overall_pipeline_score": response_obj.overall_score,
                "decision": response_obj.recommendation,
                "top_similar_papers": response_obj.top_similar_papers,
                "top_similar_repos": response_obj.top_similar_repos,
                "similarity_stats": response_obj.similarity_stats,
                "novel_elements": novelty_res.novel_elements,
                "existing_elements": novelty_res.existing_elements,
                "feasibility_criteria": response_obj.feasibility_criteria or [],
                "technologies": understanding.get("technologies") or [],
                "understanding": understanding,
                "has_dataset": bool(proj_payload.dataset and proj_payload.dataset.strip()),
                "has_expected_outcome": bool(proj_payload.expected_outcome and proj_payload.expected_outcome.strip()),
                "role_recommendations": response_obj.role_recommendations,
            })

        try:
            comparison_result = comparison_service.compare(
                evaluated_projects=evaluated_items,
                user_category=request.user_category,
                custom_weights=request.weights,
            )
        except ValueError as ve:
            raise HTTPException(status_code=422, detail=str(ve))

        return {
            "comparison": comparison_result,
            "project_analyses": full_analyses,
        }
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Project comparison failed: {str(e)}")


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

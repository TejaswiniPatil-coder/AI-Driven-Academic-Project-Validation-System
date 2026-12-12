"""
Projects Router
===============
API endpoints for project submission, retrieval, and understanding.

Endpoints:
    POST /projects          — Submit a new project proposal
    GET  /projects          — List all submitted projects
    GET  /projects/{id}     — Get a specific project
    POST /projects/{id}/understand — Run project understanding pipeline
    DELETE /projects/{id}   — Delete a project
"""

from fastapi import APIRouter, HTTPException, status
from typing import Dict, Any
from datetime import datetime
import uuid

from app.schemas.project import (
    ProjectCreate,
    ProjectResponse,
    ProjectUnderstandingResponse,
    ExtractedConcepts,
    ProjectListResponse,
    ProjectSummary,
)
from app.services.text_processing import text_processor
from app.services.project_understanding import project_understanding
from app.db.repository import project_repository


router = APIRouter(prefix="/projects", tags=["Projects"])


# ═══════════════════════════════════════════════════
# Persisted Project Store (PostgreSQL primary, JSON fallback)
# ═══════════════════════════════════════════════════
projects_store: Dict[str, Dict[str, Any]] = project_repository.load_all_projects()


# ═══════════════════════════════════════════════════
# POST /projects — Submit a new project
# ═══════════════════════════════════════════════════
@router.post(
    "",
    response_model=ProjectResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a new project proposal",
    description="Accepts a student's project proposal, validates it, and stores it for analysis."
)
async def create_project(project: ProjectCreate):
    """
    Submit a new project proposal for analysis.
    
    Required fields:
    - title (5-500 characters)
    - description (20-5000 characters)
    
    Optional but recommended:
    - problem_statement, objectives, methodology, technologies,
      dataset, expected_outcome, application_area, keywords, abstract
    """
    project_id = str(uuid.uuid4())
    now = datetime.utcnow()

    project_data = {
        "id": project_id,
        "title": project.title,
        "description": project.description,
        "problem_statement": project.problem_statement,
        "objectives": project.objectives,
        "methodology": project.methodology,
        "technologies": project.technologies,
        "dataset": project.dataset,
        "expected_outcome": project.expected_outcome,
        "application_area": project.application_area,
        "keywords": project.keywords,
        "abstract": project.abstract,
        "user_category": project.user_category or "final_year_student",
        # Fields populated by understanding pipeline
        "domain": None,
        "extracted_keywords": None,
        "extracted_concepts": None,
        "canonical_representation": None,
        "understanding": None,
        "created_at": now,
        "updated_at": now,
    }

    projects_store[project_id] = project_data
    project_repository.upsert_project(project_data, projects_store)

    return ProjectResponse(**project_data)


# ═══════════════════════════════════════════════════
# GET /projects — List all projects
# ═══════════════════════════════════════════════════
@router.get(
    "",
    response_model=ProjectListResponse,
    summary="List all submitted projects"
)
async def list_projects():
    """Return a list of all submitted projects (summary view)."""
    summaries = [
        ProjectSummary(
            id=p["id"],
            title=p["title"],
            domain=p.get("domain"),
            created_at=p["created_at"]
        )
        for p in projects_store.values()
    ]

    # Sort by creation date (newest first)
    summaries.sort(key=lambda x: x.created_at, reverse=True)

    return ProjectListResponse(projects=summaries, total=len(summaries))


# ═══════════════════════════════════════════════════
# GET /projects/{id} — Get a specific project
# ═══════════════════════════════════════════════════
@router.get(
    "/{project_id}",
    response_model=ProjectResponse,
    summary="Get a specific project by ID"
)
async def get_project(project_id: str):
    """Retrieve a project and its current analysis state."""
    if project_id not in projects_store:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID '{project_id}' not found"
        )

    return ProjectResponse(**projects_store[project_id])


# ═══════════════════════════════════════════════════
# POST /projects/{id}/understand — Run understanding
# ═══════════════════════════════════════════════════
@router.post(
    "/{project_id}/understand",
    response_model=ProjectUnderstandingResponse,
    summary="Run the project understanding pipeline",
    description="Analyzes the project proposal to extract domain, keywords, concepts, and build a canonical representation."
)
async def understand_project(project_id: str):
    """
    Run the project understanding pipeline on a submitted project.
    
    This endpoint:
    1. Retrieves the project data
    2. Runs text processing (cleaning, normalization)
    3. Identifies the project domain
    4. Extracts the core problem
    5. Identifies the main task
    6. Parses objectives
    7. Extracts methodology components
    8. Identifies technologies
    9. Compiles key concepts
    10. Builds canonical representation for embedding
    
    The results are stored back on the project record.
    """
    if project_id not in projects_store:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID '{project_id}' not found"
        )

    project_data = projects_store[project_id]

    try:
        # Run the understanding pipeline
        understanding = project_understanding.analyze(project_data)

        # Update the project record with understanding results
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
        project_data["updated_at"] = datetime.utcnow()
        project_repository.upsert_project(project_data, projects_store)

        # Build response
        concepts = ExtractedConcepts(
            domain=understanding["domain"],
            problem=understanding["problem"],
            main_task=understanding["main_task"],
            objectives=understanding["objectives"],
            methodology=understanding["methodology"],
            technologies=understanding["technologies"],
            dataset=understanding.get("dataset"),
            application_area=understanding.get("application_area", ""),
            keywords=understanding["keywords"],
            key_concepts=understanding["key_concepts"],
            canonical_representation=understanding["canonical_representation"],
        )

        return ProjectUnderstandingResponse(
            project_id=project_id,
            title=project_data["title"],
            concepts=concepts,
            preprocessing_summary=understanding.get("preprocessing_summary", {}),
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Project understanding failed: {str(e)}"
        )


# ═══════════════════════════════════════════════════
# DELETE /projects/{id} — Delete a project
# ═══════════════════════════════════════════════════
@router.delete(
    "/{project_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a project"
)
async def delete_project(project_id: str):
    """Remove a project and its associated data."""
    if project_id not in projects_store:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID '{project_id}' not found"
        )

    del projects_store[project_id]
    project_repository.delete_project(project_id, projects_store)
    return None

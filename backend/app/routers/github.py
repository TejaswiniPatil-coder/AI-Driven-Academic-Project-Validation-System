"""
GitHub Router
=============
API endpoints for GitHub repository retrieval.

Endpoints:
    POST /github/search       - Search for repos related to a project
    GET  /github/{project_id} - Get cached results
    GET  /github              - List all retrieved repos
"""

from fastapi import APIRouter, HTTPException, status
from typing import Optional

from app.schemas.github import (
    GitHubSearchRequest, GitHubSearchResponse,
    GitHubRepo, GitHubListResponse,
)
from app.services.github_retrieval import github_service
from app.routers.projects import projects_store

router = APIRouter(prefix="/github", tags=["GitHub"])


@router.post("/search", response_model=GitHubSearchResponse, summary="Search GitHub repos for a project")
async def search_github(request: GitHubSearchRequest):
    """Search GitHub for repositories related to a project. Project must be understood first."""
    if request.project_id not in projects_store:
        raise HTTPException(status_code=404, detail=f"Project '{request.project_id}' not found")

    project = projects_store[request.project_id]
    understanding = project.get("understanding")
    if not understanding:
        raise HTTPException(status_code=400, detail="Project not understood yet. Run POST /api/projects/{id}/understand first.")

    try:
        result = await github_service.search_for_project(
            project_data=project,
            understanding=understanding,
            max_results=request.max_results,
            fetch_readmes=request.fetch_readmes,
            generate_embeddings=request.generate_embeddings,
        )
        repos = [GitHubRepo(**{k: v for k, v in r.items() if k != "embedding"}) for r in result["repositories"]]
        return GitHubSearchResponse(
            project_id=result["project_id"],
            project_title=result["project_title"],
            queries_used=result["queries_used"],
            total_results=result["total_results"],
            repositories=repos,
            search_duration_seconds=result["search_duration_seconds"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"GitHub search failed: {str(e)}")


@router.get("/{project_id}", response_model=GitHubSearchResponse, summary="Get cached GitHub results")
async def get_github_results(project_id: str):
    cached = github_service.get_cached_results(project_id)
    if not cached:
        raise HTTPException(status_code=404, detail="No GitHub results. Run POST /api/github/search first.")
    repos = [GitHubRepo(**{k: v for k, v in r.items() if k != "embedding"}) for r in cached["repositories"]]
    return GitHubSearchResponse(
        project_id=cached["project_id"],
        project_title=cached["project_title"],
        queries_used=cached["queries_used"],
        total_results=cached["total_results"],
        repositories=repos,
        search_duration_seconds=cached["search_duration_seconds"],
    )


@router.get("", response_model=GitHubListResponse, summary="List all retrieved repos")
async def list_github(project_id: Optional[str] = None):
    repos_data = github_service.get_all_repos(project_id)
    repos = [GitHubRepo(**{k: v for k, v in r.items() if k != "embedding"}) for r in repos_data]
    return GitHubListResponse(project_id=project_id, total=len(repos), repositories=repos)

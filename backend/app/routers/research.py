"""
Research Router
===============
API endpoints for academic research retrieval and management.

Endpoints:
    POST /research/search       - Search for papers related to a project
    GET  /research/{project_id} - Get cached research results for a project
    GET  /research              - List all retrieved documents
"""

from fastapi import APIRouter, HTTPException, status
from typing import Optional

from app.schemas.research import (
    ResearchSearchRequest,
    ResearchSearchResponse,
    ResearchDocument,
    ResearchListResponse,
)
from app.services.research_retrieval import research_service
from app.routers.projects import projects_store

router = APIRouter(prefix="/research", tags=["Research"])


# ================================================================
# POST /research/search - Search for academic papers
# ================================================================
@router.post(
    "/search",
    response_model=ResearchSearchResponse,
    summary="Search for academic papers related to a project",
    description=(
        "Queries Semantic Scholar and OpenAlex APIs to find academic papers "
        "related to the given project. The project must be 'understood' first."
    ),
)
async def search_research(request: ResearchSearchRequest):
    """
    Search for academic papers related to a project.
    
    Prerequisites:
    - Project must exist (POST /api/projects)
    - Project must be understood (POST /api/projects/{id}/understand)
    
    What happens:
    1. Generates focused search queries from project concepts
    2. Queries Semantic Scholar and OpenAlex
    3. Deduplicates results  
    4. Generates embeddings for paper abstracts
    5. Returns structured research documents
    """
    # Validate project exists
    if request.project_id not in projects_store:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{request.project_id}' not found"
        )

    project = projects_store[request.project_id]
    understanding = project.get("understanding")

    if not understanding:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Project has not been analyzed yet. "
                "Run POST /api/projects/{id}/understand first."
            )
        )

    try:
        result = await research_service.search_for_project(
            project_data=project,
            understanding=understanding,
            max_results_per_source=request.max_results_per_source,
            generate_embeddings=request.generate_embeddings,
        )

        # Build response documents
        documents = []
        for doc in result["documents"]:
            documents.append(ResearchDocument(
                doc_id=doc["doc_id"],
                title=doc["title"],
                authors=doc.get("authors", []),
                abstract=doc.get("abstract"),
                year=doc.get("year"),
                venue=doc.get("venue"),
                url=doc.get("url"),
                doi=doc.get("doi"),
                external_id=doc.get("external_id"),
                source=doc["source"],
                citation_count=doc.get("citation_count"),
                embedding=None,  # Don't send embeddings in response (too large)
                metadata=doc.get("metadata"),
            ))

        return ResearchSearchResponse(
            project_id=result["project_id"],
            project_title=result["project_title"],
            queries_used=result["queries_used"],
            total_results=result["total_results"],
            sources=result["sources"],
            documents=documents,
            search_duration_seconds=result["search_duration_seconds"],
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Research search failed: {str(e)}"
        )


# ================================================================
# GET /research/{project_id} - Get cached results
# ================================================================
@router.get(
    "/{project_id}",
    response_model=ResearchSearchResponse,
    summary="Get cached research results for a project",
)
async def get_research_results(project_id: str):
    """Retrieve previously fetched research results for a project."""
    cached = research_service.get_cached_results(project_id)

    if not cached:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No research results found for project '{project_id}'. "
                "Run POST /api/research/search first."
            )
        )

    documents = []
    for doc in cached["documents"]:
        documents.append(ResearchDocument(
            doc_id=doc["doc_id"],
            title=doc["title"],
            authors=doc.get("authors", []),
            abstract=doc.get("abstract"),
            year=doc.get("year"),
            venue=doc.get("venue"),
            url=doc.get("url"),
            doi=doc.get("doi"),
            external_id=doc.get("external_id"),
            source=doc["source"],
            citation_count=doc.get("citation_count"),
            embedding=None,
            metadata=doc.get("metadata"),
        ))

    return ResearchSearchResponse(
        project_id=cached["project_id"],
        project_title=cached["project_title"],
        queries_used=cached["queries_used"],
        total_results=cached["total_results"],
        sources=cached["sources"],
        documents=documents,
        search_duration_seconds=cached["search_duration_seconds"],
    )


# ================================================================
# GET /research - List all documents
# ================================================================
@router.get(
    "",
    response_model=ResearchListResponse,
    summary="List all retrieved research documents",
)
async def list_research(project_id: Optional[str] = None):
    """List all retrieved research documents, optionally filtered by project."""
    docs = research_service.get_all_documents(project_id)

    documents = []
    for doc in docs:
        documents.append(ResearchDocument(
            doc_id=doc["doc_id"],
            title=doc["title"],
            authors=doc.get("authors", []),
            abstract=doc.get("abstract"),
            year=doc.get("year"),
            venue=doc.get("venue"),
            url=doc.get("url"),
            doi=doc.get("doi"),
            external_id=doc.get("external_id"),
            source=doc["source"],
            citation_count=doc.get("citation_count"),
            embedding=None,
            metadata=doc.get("metadata"),
        ))

    return ResearchListResponse(
        project_id=project_id,
        total=len(documents),
        documents=documents,
    )

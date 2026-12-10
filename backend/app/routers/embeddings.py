"""
Embeddings Router
=================
API endpoints for generating and managing semantic embeddings.

Endpoints:
    POST /embeddings/generate     — Generate embedding for text
    POST /embeddings/project/{id} — Generate embedding for a project
    POST /embeddings/batch        — Generate embeddings for multiple texts
    GET  /embeddings/model-info   — Get embedding model information
    POST /embeddings/similarity   — Compare two texts using cosine similarity
"""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Optional

from app.services.embedding_service import embedding_service
from app.db.repository import project_repository
from app.routers.projects import projects_store

router = APIRouter(prefix="/embeddings", tags=["Embeddings"])


# ═══════════════════════════════════════════════════
# Request/Response Schemas
# ═══════════════════════════════════════════════════

class EmbeddingRequest(BaseModel):
    """Request to generate an embedding for a single text."""
    text: str = Field(..., min_length=5, description="Text to embed")


class EmbeddingResponse(BaseModel):
    """Response containing the generated embedding."""
    text_preview: str = Field(..., description="First 100 chars of input text")
    vector_dimension: int
    embedding: List[float]


class BatchEmbeddingRequest(BaseModel):
    """Request to generate embeddings for multiple texts."""
    texts: List[str] = Field(..., min_length=1, max_length=50)


class BatchEmbeddingResponse(BaseModel):
    """Response for batch embedding generation."""
    count: int
    vector_dimension: int
    embeddings: List[Optional[List[float]]]


class SimilarityRequest(BaseModel):
    """Request to compare two texts."""
    text_a: str = Field(..., min_length=5, description="First text")
    text_b: str = Field(..., min_length=5, description="Second text")


class SimilarityResponse(BaseModel):
    """Response for similarity comparison."""
    text_a_preview: str
    text_b_preview: str
    cosine_similarity: float
    interpretation: str


class ProjectEmbeddingResponse(BaseModel):
    """Response after generating embedding for a project."""
    project_id: str
    title: str
    canonical_representation_preview: str
    vector_dimension: int
    embedding_generated: bool


# ═══════════════════════════════════════════════════
# POST /embeddings/generate — Embed single text
# ═══════════════════════════════════════════════════
@router.post(
    "/generate",
    response_model=EmbeddingResponse,
    summary="Generate embedding for a text"
)
async def generate_embedding(request: EmbeddingRequest):
    """
    Generate a semantic embedding vector for a given text.
    
    The text is converted into a 384-dimensional vector using
    the all-MiniLM-L6-v2 sentence-transformer model.
    """
    try:
        embedding = embedding_service.generate_embedding(request.text)
        if embedding is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not generate embedding for the provided text"
            )

        return EmbeddingResponse(
            text_preview=request.text[:100],
            vector_dimension=len(embedding),
            embedding=embedding,
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ═══════════════════════════════════════════════════
# POST /embeddings/project/{id} — Embed a project
# ═══════════════════════════════════════════════════
@router.post(
    "/project/{project_id}",
    response_model=ProjectEmbeddingResponse,
    summary="Generate embedding for a project's canonical representation"
)
async def generate_project_embedding(project_id: str):
    """
    Generate an embedding for a project using its canonical representation.
    
    Prerequisites: The project must have been 'understood' first
    (POST /projects/{id}/understand) so that a canonical representation exists.
    """
    if project_id not in projects_store:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found"
        )

    project = projects_store[project_id]
    canonical = project.get("canonical_representation")

    if not canonical:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Project has no canonical representation. Run understanding first: POST /api/projects/{id}/understand"
        )

    try:
        embedding = embedding_service.generate_embedding(canonical)
        if embedding is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to generate embedding"
            )

        # Store embedding on project
        project["embedding"] = embedding
        project_repository.upsert_project(project, projects_store)

        return ProjectEmbeddingResponse(
            project_id=project_id,
            title=project["title"],
            canonical_representation_preview=canonical[:150] + "...",
            vector_dimension=len(embedding),
            embedding_generated=True,
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ═══════════════════════════════════════════════════
# POST /embeddings/batch — Embed multiple texts
# ═══════════════════════════════════════════════════
@router.post(
    "/batch",
    response_model=BatchEmbeddingResponse,
    summary="Generate embeddings for multiple texts"
)
async def generate_batch_embeddings(request: BatchEmbeddingRequest):
    """Generate embeddings for a batch of texts (up to 50 at once)."""
    try:
        embeddings = embedding_service.generate_embeddings(request.texts)
        dim = embedding_service.vector_dimension

        return BatchEmbeddingResponse(
            count=len(embeddings),
            vector_dimension=dim,
            embeddings=embeddings,
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ═══════════════════════════════════════════════════
# POST /embeddings/similarity — Compare two texts
# ═══════════════════════════════════════════════════
@router.post(
    "/similarity",
    response_model=SimilarityResponse,
    summary="Compare two texts using cosine similarity"
)
async def compare_texts(request: SimilarityRequest):
    """
    Generate embeddings for two texts and return their cosine similarity.
    
    Interpretation guide:
    - 0.85+ : Very high similarity (likely same topic)
    - 0.70-0.85 : High similarity (closely related topics)
    - 0.50-0.70 : Moderate similarity (some shared concepts)
    - 0.30-0.50 : Low similarity (loosely related)
    - Below 0.30 : Very low similarity (likely different topics)
    """
    try:
        emb_a = embedding_service.generate_embedding(request.text_a)
        emb_b = embedding_service.generate_embedding(request.text_b)

        if emb_a is None or emb_b is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not generate embeddings"
            )

        score = embedding_service.cosine_similarity(emb_a, emb_b)

        # Interpret the score
        if score >= 0.85:
            interpretation = "Very high similarity — likely discussing the same topic or concept"
        elif score >= 0.70:
            interpretation = "High similarity — closely related topics with significant conceptual overlap"
        elif score >= 0.50:
            interpretation = "Moderate similarity — some shared concepts or related domains"
        elif score >= 0.30:
            interpretation = "Low similarity — loosely related, few shared concepts"
        else:
            interpretation = "Very low similarity — likely different topics"

        return SimilarityResponse(
            text_a_preview=request.text_a[:100],
            text_b_preview=request.text_b[:100],
            cosine_similarity=round(score, 4),
            interpretation=interpretation,
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ═══════════════════════════════════════════════════
# GET /embeddings/model-info — Model information
# ═══════════════════════════════════════════════════
@router.get(
    "/model-info",
    summary="Get embedding model information"
)
async def get_model_info():
    """Return information about the embedding model being used."""
    return embedding_service.get_model_info()

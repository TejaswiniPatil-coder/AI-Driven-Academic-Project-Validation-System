"""
Research Document Schemas
=========================
Pydantic models for academic research documents and search results.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class ResearchDocument(BaseModel):
    """A single academic research document (paper/article)."""
    doc_id: str = Field(..., description="Internal unique ID")
    title: str = Field(..., description="Paper title")
    authors: List[str] = Field(default_factory=list, description="Author names")
    abstract: Optional[str] = Field(None, description="Paper abstract")
    year: Optional[int] = Field(None, description="Publication year")
    venue: Optional[str] = Field(None, description="Journal or conference")
    url: Optional[str] = Field(None, description="URL to the paper")
    doi: Optional[str] = Field(None, description="Digital Object Identifier")
    external_id: Optional[str] = Field(None, description="External identifier (S2 ID, OpenAlex ID)")
    source: str = Field(..., description="Retrieval source: semantic_scholar, openalex")
    citation_count: Optional[int] = Field(None, description="Number of citations")
    embedding: Optional[List[float]] = Field(None, description="Semantic embedding of abstract")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)


class ResearchSearchRequest(BaseModel):
    """Request to search for academic papers related to a project."""
    project_id: str = Field(..., description="Project ID to search for")
    max_results_per_source: int = Field(default=10, ge=1, le=50)
    generate_embeddings: bool = Field(default=True, description="Generate embeddings for abstracts")


class ResearchSearchResponse(BaseModel):
    """Response from academic research search."""
    project_id: str
    project_title: str
    queries_used: List[str]
    total_results: int
    sources: Dict[str, int]
    documents: List[ResearchDocument]
    search_duration_seconds: float


class ResearchListResponse(BaseModel):
    """List all stored research documents."""
    project_id: Optional[str] = None
    total: int
    documents: List[ResearchDocument]

"""
GitHub Repository Schemas
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class GitHubRepo(BaseModel):
    repo_id: str
    name: str
    full_name: str = ""
    owner: str = ""
    description: str = ""
    url: str = ""
    stars: int = 0
    language: str = ""
    topics: List[str] = Field(default_factory=list)
    readme_content: str = ""
    source: str = "github"
    embedding: Optional[List[float]] = None
    metadata: Optional[Dict[str, Any]] = None


class GitHubSearchRequest(BaseModel):
    project_id: str
    max_results: int = Field(default=10, ge=1, le=30)
    fetch_readmes: bool = False
    generate_embeddings: bool = True


class GitHubSearchResponse(BaseModel):
    project_id: str
    project_title: str
    queries_used: List[str]
    total_results: int
    repositories: List[GitHubRepo]
    search_duration_seconds: float


class GitHubListResponse(BaseModel):
    project_id: Optional[str] = None
    total: int
    repositories: List[GitHubRepo]

"""
Project Schemas
===============
Pydantic models for validating project input/output.
These schemas define what data the API accepts and returns.

Why Pydantic?
- Automatic validation of user input
- Clear error messages for invalid data
- Type safety throughout the application
- Auto-generated API documentation
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Literal
from datetime import datetime


UserCategoryType = Literal["researcher", "final_year_student", "first_year_student"]


# ─── Request Schemas (what the user sends) ───

class ProjectCreate(BaseModel):
    """Schema for submitting a new project proposal.
    
    The student fills in these fields to describe their proposed project.
    Only 'title' and 'description' are required; everything else is optional
    but providing more information leads to better analysis.
    """
    title: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Project title",
        examples=["AI-Based Crop Disease Detection Using Deep Learning"]
    )
    description: str = Field(
        ...,
        min_length=20,
        max_length=5000,
        description="Detailed project description",
        examples=["This project aims to develop a deep learning model that can identify crop diseases from leaf images..."]
    )
    problem_statement: Optional[str] = Field(
        None,
        max_length=3000,
        description="What problem does this project solve?"
    )
    objectives: Optional[str] = Field(
        None,
        max_length=3000,
        description="Project objectives (can be comma-separated or newline-separated)"
    )
    methodology: Optional[str] = Field(
        None,
        max_length=3000,
        description="Proposed methodology or approach"
    )
    technologies: Optional[str] = Field(
        None,
        max_length=2000,
        description="Technologies, frameworks, and tools to be used"
    )
    dataset: Optional[str] = Field(
        None,
        max_length=2000,
        description="Dataset to be used (name, source, description)"
    )
    expected_outcome: Optional[str] = Field(
        None,
        max_length=2000,
        description="Expected results or outcomes"
    )
    application_area: Optional[str] = Field(
        None,
        max_length=1000,
        description="Application area or domain"
    )
    keywords: Optional[str] = Field(
        None,
        max_length=1000,
        description="Keywords (comma-separated)"
    )
    abstract: Optional[str] = Field(
        None,
        max_length=5000,
        description="Optional abstract"
    )
    user_category: Optional[UserCategoryType] = Field(
        "final_year_student",
        description="User category for tailored recommendations (researcher, final_year_student, first_year_student)"
    )


# ─── Understanding Response ───

class ExtractedConcepts(BaseModel):
    """Structured concepts extracted from the project proposal."""
    domain: str = Field(..., description="Identified academic/technical domain")
    problem: str = Field(..., description="Core problem being addressed")
    main_task: str = Field(..., description="Primary task the project performs")
    objectives: List[str] = Field(default_factory=list, description="List of project objectives")
    methodology: List[str] = Field(default_factory=list, description="Methodology components")
    technologies: List[str] = Field(default_factory=list, description="Technologies and tools")
    dataset: Optional[str] = Field(None, description="Dataset information")
    application_area: str = Field("", description="Application domain")
    keywords: List[str] = Field(default_factory=list, description="Extracted keywords")
    key_concepts: List[str] = Field(default_factory=list, description="Important technical concepts")
    canonical_representation: str = Field(..., description="Canonical text for embedding")


class ProjectUnderstandingResponse(BaseModel):
    """Full response from project understanding pipeline."""
    project_id: str
    title: str
    concepts: ExtractedConcepts
    preprocessing_summary: Dict[str, Any] = Field(
        default_factory=dict,
        description="Summary of text processing steps applied"
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ─── Project Response ───

class ProjectResponse(BaseModel):
    """Response after creating/retrieving a project."""
    id: str
    title: str
    description: str
    problem_statement: Optional[str] = None
    objectives: Optional[str] = None
    methodology: Optional[str] = None
    technologies: Optional[str] = None
    dataset: Optional[str] = None
    expected_outcome: Optional[str] = None
    application_area: Optional[str] = None
    keywords: Optional[str] = None
    abstract: Optional[str] = None
    user_category: Optional[UserCategoryType] = "final_year_student"
    domain: Optional[str] = None
    extracted_keywords: Optional[List[str]] = None
    extracted_concepts: Optional[Dict[str, Any]] = None
    canonical_representation: Optional[str] = None
    understanding: Optional[Dict[str, Any]] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: Optional[datetime] = None


# ─── List/Summary ───

class ProjectSummary(BaseModel):
    """Brief project info for listing."""
    id: str
    title: str
    domain: Optional[str] = None
    created_at: datetime


class ProjectListResponse(BaseModel):
    """Response for listing all projects."""
    projects: List[ProjectSummary]
    total: int

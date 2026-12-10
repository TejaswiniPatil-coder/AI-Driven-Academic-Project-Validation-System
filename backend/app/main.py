"""
FastAPI Application Entry Point
================================
Main application for the AI-Driven Academic Project Validation Framework.

Unified Capabilities:
- Project understanding and structuring (NLP)
- Text processing and semantic representation (384-dim SBERT)
- Academic research retrieval (Semantic Scholar, OpenAlex, Domain Index)
- GitHub / open-source repository retrieval
- Vector similarity search and relevance ranking
- Feature / concept overlap analysis
- Originality screening & evidence generation
- Feature-level comparison & novelty analysis
- Technical complexity, risk, and weighted feasibility evaluation
- Multi-agent reasoning (Novelty, Feasibility, Planning, Supervisor)
- Final academic validation decision & roadmap generation
- Automated ReportLab PDF report generation
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.database import get_db_status, init_db
from app.routers import projects, embeddings, research, github, analysis
from app.services.embedding_service import embedding_service
from app.services.llm_service import llm_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize PostgreSQL / pgvector and pre-warm SBERT in background."""
    db_info = init_db()
    if db_info.get("postgres_connected"):
        from app.db.repository import project_repository

        projects.projects_store.update(project_repository.load_all_projects())
    embedding_service.prewarm_async()
    yield


# ═══════════════════════════════════════════════════
# Create FastAPI Application
# ═══════════════════════════════════════════════════
app = FastAPI(
    title="AI-Driven Academic Project Validation Framework",
    description=(
        "AI-Driven Academic Project Validation Framework — Semantic Research, "
        "Originality, Novelty & Feasibility Analysis.\n\n"
        "An end-to-end framework that analyzes student project proposals to find "
        "related academic and open-source work, measure semantic similarity, "
        "identify conceptual overlap, evaluate novelty and feasibility, perform "
        "multi-agent reasoning, and generate actionable academic decisions and roadmaps."
    ),
    version="2.0.0",
    docs_url="/docs",       # Swagger UI at /docs
    redoc_url="/redoc",     # ReDoc at /redoc
    lifespan=lifespan,
)


# ═══════════════════════════════════════════════════
# CORS Middleware
# ═══════════════════════════════════════════════════
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════
# Include Routers
# ═══════════════════════════════════════════════════
app.include_router(projects.router, prefix="/api")
app.include_router(embeddings.router, prefix="/api")
app.include_router(research.router, prefix="/api")
app.include_router(github.router, prefix="/api")
app.include_router(analysis.router, prefix="/api")


# ═══════════════════════════════════════════════════
# Health Check
# ═══════════════════════════════════════════════════
@app.get("/", tags=["Health"])
async def root():
    """Root endpoint — confirms the API is running."""
    return {
        "service": "AI-Driven Academic Project Validation Framework",
        "status": "running",
        "version": "2.0.0",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint with database, pgvector, SBERT, and LLM status."""
    return {
        "status": "healthy",
        "database": get_db_status(),
        "llm": llm_service.get_status(),
        "embeddings": {
            "model": embedding_service.model_name,
            "dimension": embedding_service.vector_dimension,
            "loaded": embedding_service._model is not None,
            "loading_status": embedding_service._loading_status,
            "load_duration_seconds": embedding_service._load_duration_seconds,
            "last_error": embedding_service._last_error,
        },
    }


@app.get("/api/system/status", tags=["Health"])
async def system_status():
    """Detailed live system status for PostgreSQL, pgvector, LLM, and SBERT."""
    return {
        "status": "healthy",
        "database": get_db_status(refresh=True),
        "llm": llm_service.get_status(),
        "embeddings": embedding_service.get_model_info(),
    }

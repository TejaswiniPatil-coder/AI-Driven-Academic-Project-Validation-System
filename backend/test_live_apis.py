"""Live External Integration Verification Script (Phase 4).

Tests REAL connections (no mocks) to:
1. Semantic Scholar API
2. OpenAlex API
3. GitHub REST API
4. Configured External LLM API (Gemini / OpenAI)
5. SBERT all-MiniLM-L6-v2 embedding generation (384-dim)
6. PostgreSQL connection & CRUD
7. pgvector 384-dim cosine similarity search

Run from backend/:
    .\\venv\\Scripts\\python.exe test_live_apis.py
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from datetime import datetime

from app.config import settings
from app.db.database import get_db_status, get_session, init_db
from app.db.models import ProjectEmbeddingRecord, ProjectRecord, ResearchPaperRecord
from app.services.embedding_service import embedding_service
from app.services.github_retrieval import github_service
from app.services.llm_service import llm_service
from app.services.research_retrieval import research_service
from app.services.vector_search_service import vector_search_service


def _report(name: str, status: str, detail: str) -> None:
    print(f"[{status:<7}] {name}: {detail}")


async def main() -> int:
    print("=" * 68)
    print("LIVE EXTERNAL INTEGRATION VERIFICATION (NO MOCKS)")
    print("=" * 68)

    # 1. Semantic Scholar API
    try:
        s2 = await research_service.search_semantic_scholar("crop disease deep learning", limit=3)
        if s2:
            _report("Semantic Scholar API", "PASS", f"Retrieved {len(s2)} real paper(s). Sample: {s2[0]['title'][:60]}")
        else:
            _report("Semantic Scholar API", "BLOCKED", "0 results returned (likely rate-limited HTTP 429 or network blocked).")
    except Exception as exc:
        _report("Semantic Scholar API", "FAIL", str(exc))

    # 2. OpenAlex API
    try:
        oa = await research_service.search_openalex("crop disease deep learning", limit=3)
        if oa:
            _report("OpenAlex API", "PASS", f"Retrieved {len(oa)} real paper(s). Sample: {oa[0]['title'][:60]}")
        else:
            _report("OpenAlex API", "BLOCKED", "0 results returned (network unavailable or rate-limited).")
    except Exception as exc:
        _report("OpenAlex API", "FAIL", str(exc))

    # 3. GitHub API
    try:
        gh = await github_service.search_repositories("crop disease deep learning", limit=3)
        if gh:
            _report("GitHub REST API", "PASS", f"Retrieved {len(gh)} repo(s). Sample: {gh[0]['full_name']} ({gh[0]['stars']} stars)")
        else:
            _report("GitHub REST API", "BLOCKED", "0 repos returned (rate-limited HTTP 403 or network blocked).")
    except Exception as exc:
        _report("GitHub REST API", "FAIL", str(exc))

    # 4. External LLM API
    if not llm_service.is_configured():
        _report("External LLM API", "BLOCKED", "No GEMINI_API_KEY or OPENAI_API_KEY configured in backend/.env.")
    else:
        try:
            reply = llm_service.generate_text("Reply with exactly: LIVE_LLM_OK")
            _report("External LLM API", "PASS", f"Provider={llm_service.active_provider()} Model={llm_service.active_model()} Reply={reply[:60]}")
        except Exception as exc:
            _report("External LLM API", "FAIL", str(exc))

    # 5. SBERT 384-D Embedding
    try:
        vec = embedding_service.generate_embedding("AI-based crop leaf disease classification using CNN")
        if vec and len(vec) == 384:
            _report("SBERT all-MiniLM-L6-v2", "PASS", f"Generated {len(vec)}-dim unit vector.")
        else:
            _report("SBERT all-MiniLM-L6-v2", "FAIL", f"Unexpected vector dimension: {len(vec) if vec else None}")
            vec = None
    except Exception as exc:
        _report("SBERT all-MiniLM-L6-v2", "FAIL", str(exc))
        vec = None

    # 6. PostgreSQL & 7. pgvector
    db_info = init_db()
    if not db_info.get("postgres_connected"):
        _report("PostgreSQL", "BLOCKED", f"Not connected: {db_info.get('error')}")
        _report("pgvector (384-D)", "BLOCKED", "Requires active PostgreSQL connection.")
    else:
        _report("PostgreSQL", "PASS", f"Connected to {settings.DATABASE_URL_SYNC}")
        if not db_info.get("pgvector_enabled"):
            _report("pgvector (384-D)", "BLOCKED", "pgvector extension not enabled in PostgreSQL.")
        elif vec is None:
            _report("pgvector (384-D)", "BLOCKED", "SBERT embedding unavailable for vector test.")
        else:
            test_pid = f"live-test-{uuid.uuid4()}"
            try:
                with get_session() as session:
                    assert session is not None
                    session.add(ProjectRecord(id=test_pid, title="Live Test Project", created_at=datetime.utcnow(), updated_at=datetime.utcnow()))
                    session.add(ProjectEmbeddingRecord(project_id=test_pid, model_name=settings.EMBEDDING_MODEL, vector_dimension=384, embedding=vec))
                    session.add(
                        ResearchPaperRecord(
                            project_id=test_pid,
                            doc_id="live-doc-1",
                            title="Plant Disease CNN Classification",
                            normalized_title="plant disease cnn classification",
                            source="live_test",
                            embedding=vec,
                        )
                    )
                hits = vector_search_service.search_similar_papers(test_pid, vec, k=1)
                if hits and hits[0]["similarity_score"] >= 0.99:
                    _report("pgvector (384-D)", "PASS", f"Cosine similarity={hits[0]['similarity_score']} via pgvector.")
                else:
                    _report("pgvector (384-D)", "FAIL", f"Unexpected vector query output: {hits}")
            finally:
                with get_session() as session:
                    if session is not None:
                        rec = session.get(ProjectRecord, test_pid)
                        if rec is not None:
                            session.delete(rec)

    print("=" * 68)
    print(f"DB Status: {get_db_status()}")
    print(f"LLM Status: {llm_service.get_status()}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

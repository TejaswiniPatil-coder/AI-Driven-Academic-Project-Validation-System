"""JSON-to-PostgreSQL Migration Script with Timestamped Backup & Verification.

Usage (from backend/):
    .\\venv\\Scripts\\python.exe migrate_json_to_postgres.py
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from app.db.database import get_db_status, get_session, init_db
from app.db.models import (
    AnalysisHistoryRecord,
    FeasibilityResultRecord,
    GitHubRepoRecord,
    OriginalityNoveltyRecord,
    ProjectEmbeddingRecord,
    ProjectRecord,
    ResearchPaperRecord,
    SimilarityResultRecord,
    ValidationDecisionRecord,
)
from app.db.repository import project_repository, _normalize_title
from app.services.storage_service import DATA_DIR, OUTPUT_DIR, PROJECTS_FILE, load_projects_store


def backup_existing_json() -> Path:
    """Create a timestamped backup of all JSON persistence files before migration."""
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    backup_dir = DATA_DIR / "backups" / ts
    backup_dir.mkdir(parents=True, exist_ok=True)

    if PROJECTS_FILE.exists():
        shutil.copy2(PROJECTS_FILE, backup_dir / "projects_store.json")

    if OUTPUT_DIR.exists():
        out_backup = backup_dir / "output"
        for entry in OUTPUT_DIR.iterdir():
            if not entry.is_dir():
                continue
            for name in ("analysis_response.json", "evidence.json", "validation.json"):
                src = entry / name
                if src.exists():
                    dest_dir = out_backup / entry.name
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest_dir / name)

    print(f"[Backup] Created JSON backup at: {backup_dir}")
    return backup_dir


def migrate() -> int:
    backup_existing_json()

    db_info = init_db()
    if not db_info.get("postgres_connected"):
        print(f"[ERROR] PostgreSQL is not reachable: {db_info.get('error')}")
        print("Ensure PostgreSQL is running, pgvector is installed, and backend/.env DATABASE_URL_SYNC is configured.")
        return 1

    print(f"[DB] Connected to PostgreSQL (pgvector_enabled={db_info.get('pgvector_enabled')})")

    projects_store = load_projects_store()
    migrated_projects = 0
    for pid, pdata in projects_store.items():
        project_repository.upsert_project(pdata, projects_store)
        migrated_projects += 1

    migrated_analyses = 0
    if OUTPUT_DIR.exists():
        for entry in OUTPUT_DIR.iterdir():
            if not entry.is_dir():
                continue
            resp_file = entry / "analysis_response.json"
            ev_file = entry / "evidence.json"
            val_file = entry / "validation.json"
            if not resp_file.exists():
                continue
            try:
                resp = json.loads(resp_file.read_text(encoding="utf-8"))
                ev = json.loads(ev_file.read_text(encoding="utf-8")) if ev_file.exists() else {}
                val = json.loads(val_file.read_text(encoding="utf-8")) if val_file.exists() else {}
                pid = resp.get("project_id", entry.name)

                # Ensure parent project exists in projects table
                if pid not in projects_store:
                    synthetic = {
                        "id": pid,
                        "title": resp.get("project_title", "Migrated Project"),
                        "description": ev.get("project", {}).get("description")
                        or ev.get("project", {}).get("problem")
                        or resp.get("project_title", "Migrated Project"),
                        "created_at": datetime.utcnow(),
                        "updated_at": datetime.utcnow(),
                    }
                    project_repository.upsert_project(synthetic, projects_store)

                with get_session() as session:
                    if session is not None:
                        # Populate papers & repos from evidence.json
                        session.query(ResearchPaperRecord).filter_by(project_id=pid).delete()
                        for paper in (ev.get("academic_evidence") or {}).get("top_papers", []):
                            session.add(
                                ResearchPaperRecord(
                                    project_id=pid,
                                    doc_id=str(paper.get("doi") or paper.get("title", "")[:60]),
                                    title=paper.get("title", ""),
                                    normalized_title=_normalize_title(paper.get("title", "")),
                                    authors=paper.get("authors") or [],
                                    abstract=paper.get("abstract"),
                                    year=paper.get("year"),
                                    venue=paper.get("venue"),
                                    url=paper.get("url"),
                                    doi=paper.get("doi"),
                                    source=paper.get("source", "academic"),
                                )
                            )
                        session.query(GitHubRepoRecord).filter_by(project_id=pid).delete()
                        for repo in (ev.get("opensource_evidence") or {}).get("top_repos", []):
                            session.add(
                                GitHubRepoRecord(
                                    project_id=pid,
                                    repo_id=str(repo.get("full_name") or repo.get("name", ""))[:64],
                                    name=repo.get("name", ""),
                                    full_name=repo.get("full_name") or repo.get("name", ""),
                                    owner=repo.get("owner"),
                                    description=repo.get("description"),
                                    url=repo.get("url"),
                                    stars=int(repo.get("stars") or 0),
                                    language=repo.get("language"),
                                    topics=repo.get("topics") or [],
                                )
                            )

                        session.query(SimilarityResultRecord).filter_by(project_id=pid).delete()
                        for p in resp.get("top_similar_papers") or []:
                            session.add(
                                SimilarityResultRecord(
                                    project_id=pid,
                                    item_type="paper",
                                    item_title=p.get("title", ""),
                                    similarity_score=float(p.get("similarity_score", 0.0)),
                                    composite_rank=float(p.get("similarity_score", 0.0)),
                                )
                            )

                        session.query(OriginalityNoveltyRecord).filter_by(project_id=pid).delete()
                        session.add(
                            OriginalityNoveltyRecord(
                                project_id=pid,
                                originality_score=float(resp.get("originality_score", 0.0)),
                                overlap_score=float(resp.get("overlap_score", 0.0)),
                                indicator=str(resp.get("indicator", "Unknown")),
                                novelty_score=resp.get("novelty_score"),
                                feature_comparisons=resp.get("feature_comparisons"),
                                originality_payload=ev.get("originality_analysis"),
                            )
                        )

                        session.query(FeasibilityResultRecord).filter_by(project_id=pid).delete()
                        session.add(
                            FeasibilityResultRecord(
                                project_id=pid,
                                feasibility_score=resp.get("feasibility_score"),
                                criteria_json=resp.get("feasibility_criteria"),
                            )
                        )

                        session.query(ValidationDecisionRecord).filter_by(project_id=pid).delete()
                        session.add(
                            ValidationDecisionRecord(
                                project_id=pid,
                                overall_score=resp.get("overall_score"),
                                recommendation=str(resp.get("recommendation") or "RECONSIDER"),
                                reasons_json=resp.get("decision_reasons"),
                                factors_json=resp.get("decision_factors"),
                                unknown_factors_json=resp.get("decision_unknown_factors"),
                                rag_json=resp.get("rag_summary"),
                                llm_json=resp.get("llm_explanation"),
                                explainability_json=resp.get("explainability"),
                                agents_json=resp.get("agents"),
                                roadmap_json=resp.get("roadmap_phases"),
                            )
                        )

                        session.query(AnalysisHistoryRecord).filter_by(project_id=pid).delete()
                        session.add(
                            AnalysisHistoryRecord(
                                project_id=pid,
                                project_title=resp.get("project_title", "Migrated Project"),
                                originality_score=float(resp.get("originality_score", 0.0)),
                                novelty_score=resp.get("novelty_score"),
                                feasibility_score=resp.get("feasibility_score"),
                                overall_score=resp.get("overall_score"),
                                recommendation=resp.get("recommendation"),
                                pipeline_duration_seconds=float(resp.get("pipeline_duration_seconds", 0.0)),
                                has_pdf_report=(entry / "report.pdf").exists(),
                                has_html_dashboard=(entry / "dashboard.html").exists(),
                                analysis_response_json=resp,
                                evidence_json=ev,
                                validation_json=val,
                            )
                        )
                        migrated_analyses += 1
            except Exception as exc:
                print(f"[WARN] Skipped {entry.name}: {exc}")

    # Verify counts in PostgreSQL
    with get_session() as session:
        if session is None:
            print("[ERROR] Verification session unavailable.")
            return 1
        db_projects = session.query(ProjectRecord).count()
        db_embeddings = session.query(ProjectEmbeddingRecord).count()
        db_history = session.query(AnalysisHistoryRecord).count()

    print("\n--- Migration Verification ---")
    print(f"JSON projects read:        {migrated_projects}")
    print(f"PostgreSQL projects:       {db_projects}")
    print(f"PostgreSQL embeddings:     {db_embeddings}")
    print(f"JSON analyses migrated:    {migrated_analyses}")
    print(f"PostgreSQL history rows:   {db_history}")
    print(f"DB status:                 {get_db_status()}")
    return 0


if __name__ == "__main__":
    sys.exit(migrate())

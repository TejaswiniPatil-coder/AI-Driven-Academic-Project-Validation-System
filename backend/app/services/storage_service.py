"""Lightweight JSON persistence for projects and analysis artifacts.

Ensures submitted proposals, evidence packages, and validation results
survive server restarts without requiring an external PostgreSQL daemon.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BACKEND_ROOT / "data"
OUTPUT_DIR = BACKEND_ROOT / "output"
PROJECTS_FILE = DATA_DIR / "projects_store.json"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def load_projects_store() -> Dict[str, Dict[str, Any]]:
    """Load persisted projects from disk into memory on startup."""
    if not PROJECTS_FILE.exists():
        return {}
    try:
        raw = json.loads(PROJECTS_FILE.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        for pid, proj in raw.items():
            for dt_field in ("created_at", "updated_at"):
                val = proj.get(dt_field)
                if isinstance(val, str):
                    try:
                        proj[dt_field] = datetime.fromisoformat(val)
                    except ValueError:
                        pass
        return raw
    except Exception as exc:
        logger.warning("Could not load persisted projects_store: %s", exc)
        return {}


def save_projects_store(store: Dict[str, Dict[str, Any]]) -> None:
    """Persist projects_store safely to JSON."""
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        PROJECTS_FILE.write_text(
            json.dumps(store, indent=2, default=_json_default),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Failed to persist projects_store: %s", exc)


def save_analysis_artifacts(
    project_id: str,
    evidence: Dict[str, Any],
    analysis_response: Dict[str, Any],
    final_validation_dict: Dict[str, Any],
) -> None:
    """Persist evidence, analysis response, and final validation JSON to output/{id}/."""
    try:
        proj_out = OUTPUT_DIR / project_id
        proj_out.mkdir(parents=True, exist_ok=True)
        (proj_out / "evidence.json").write_text(
            json.dumps(evidence, indent=2, default=_json_default), encoding="utf-8"
        )
        (proj_out / "analysis_response.json").write_text(
            json.dumps(analysis_response, indent=2, default=_json_default), encoding="utf-8"
        )
        (proj_out / "validation.json").write_text(
            json.dumps(final_validation_dict, indent=2, default=_json_default), encoding="utf-8"
        )
    except Exception as exc:
        logger.warning("Failed to persist analysis artifacts for %s: %s", project_id, exc)


def load_json_artifact(project_id: str, filename: str) -> Optional[Dict[str, Any]]:
    """Load a persisted JSON artifact for a project if present on disk."""
    path = OUTPUT_DIR / project_id / filename
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to load %s for %s: %s", filename, project_id, exc)
        return None


def list_saved_analyses() -> list[Dict[str, Any]]:
    """Return summary metadata of all previously completed analyses on disk."""
    if not OUTPUT_DIR.exists():
        return []
    items = []
    for entry in OUTPUT_DIR.iterdir():
        if not entry.is_dir():
            continue
        resp_file = entry / "analysis_response.json"
        if resp_file.exists():
            try:
                data = json.loads(resp_file.read_text(encoding="utf-8"))
                items.append({
                    "project_id": data.get("project_id", entry.name),
                    "project_title": data.get("project_title", "Untitled"),
                    "originality_score": data.get("originality_score"),
                    "novelty_score": data.get("novelty_score"),
                    "feasibility_score": data.get("feasibility_score"),
                    "overall_score": data.get("overall_score"),
                    "recommendation": data.get("recommendation"),
                    "has_pdf_report": (entry / "report.pdf").exists(),
                    "mtime": resp_file.stat().st_mtime,
                })
            except Exception:
                continue
    items.sort(key=lambda x: x.get("mtime", 0), reverse=True)
    for item in items:
        item.pop("mtime", None)
    return items

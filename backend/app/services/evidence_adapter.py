"""Normalize Member 1 retrieval output for Member 2 analysis modules."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from app.models import ResearchEvidence, ProjectProposal, ResearchPaper, ExistingProject


class EvidenceAdapter:
    """Converts raw Member 1 payloads into the stable ResearchEvidence contract."""

    _LIST_FIELDS = (
        "similar_papers",
        "similar_projects",
        "common_objectives",
        "common_methods",
        "common_technologies",
    )
    _PROJECT_LIST_FIELDS = ("objectives", "technologies", "keywords")

    def normalize(self, raw_evidence: Mapping[str, Any]) -> ResearchEvidence:
        """Return validated evidence without inventing unavailable values.

        Supports both standard ResearchEvidence structure and Member 1's native
        evidence package dictionary.
        """
        raw_dict = dict(raw_evidence)

        # Check if raw_evidence is already in standard format or Member 1 format
        normalized: dict[str, Any] = {}

        # 1. Project normalization
        proj_raw = raw_dict.get("project", {})
        if not isinstance(proj_raw, Mapping):
            proj_raw = {}

        title = str(proj_raw.get("title", "")).strip() or "Untitled Project Proposal"
        description = (
            str(proj_raw.get("description", "")).strip()
            or str(proj_raw.get("problem", "")).strip()
            or str(proj_raw.get("main_task", "")).strip()
            or f"Project proposal for {title}"
        )
        if len(description) < 5:
            description = f"Project proposal for {title} addressing technical requirements."

        objectives = proj_raw.get("objectives", [])
        if isinstance(objectives, str):
            objectives = [o.strip() for o in objectives.split(";") if o.strip()]
        elif not isinstance(objectives, list):
            objectives = []

        technologies = proj_raw.get("technologies", [])
        if isinstance(technologies, str):
            technologies = [t.strip() for t in technologies.split(",") if t.strip()]
        elif not isinstance(technologies, list):
            technologies = []

        keywords = proj_raw.get("keywords", [])
        if isinstance(keywords, str):
            keywords = [k.strip() for k in keywords.split(",") if k.strip()]
        elif not isinstance(keywords, list):
            keywords = []

        domain = proj_raw.get("domain") or proj_raw.get("application_area") or None

        normalized["project"] = {
            "title": title,
            "description": description,
            "objectives": objectives,
            "domain": str(domain) if domain else None,
            "technologies": technologies,
            "keywords": keywords,
        }

        # 2. Similar Papers
        papers_input = raw_dict.get("similar_papers")
        if papers_input is None:
            # Look in Member 1 academic_evidence
            academic = raw_dict.get("academic_evidence", {})
            if isinstance(academic, Mapping):
                papers_input = academic.get("top_papers", [])

        normalized_papers = []
        if isinstance(papers_input, list):
            for p in papers_input:
                if isinstance(p, Mapping):
                    p_title = str(p.get("title", "")).strip()
                    if not p_title:
                        continue
                    url_val = p.get("url")
                    if not url_val or not isinstance(url_val, str) or not url_val.strip():
                        url_val = None
                    else:
                        url_val = url_val.strip()

                    authors = p.get("authors", [])
                    if isinstance(authors, str):
                        authors = [a.strip() for a in authors.split(",") if a.strip()]
                    elif not isinstance(authors, list):
                        authors = []

                    year_val = p.get("year")
                    try:
                        year_val = int(year_val) if year_val and 1900 <= int(year_val) <= 2100 else None
                    except (ValueError, TypeError):
                        year_val = None

                    sim_score = p.get("similarity_score")
                    try:
                        sim_score = float(sim_score) if sim_score is not None and 0 <= float(sim_score) <= 1 else None
                    except (ValueError, TypeError):
                        sim_score = None

                    overlap_score = p.get("overlap_score")
                    try:
                        overlap_score = float(overlap_score) if overlap_score is not None and 0 <= float(overlap_score) <= 1 else None
                    except (ValueError, TypeError):
                        overlap_score = None

                    normalized_papers.append({
                        "title": p_title,
                        "authors": authors,
                        "year": year_val,
                        "venue": p.get("venue") or None,
                        "abstract": p.get("abstract") or None,
                        "url": url_val,
                        "doi": p.get("doi") or None,
                        "source": p.get("source") or None,
                        "similarity_score": sim_score,
                        "shared_keywords": list(p.get("shared_keywords") or []),
                        "shared_concepts": list(p.get("shared_concepts") or []),
                        "shared_methodology": list(p.get("shared_methodology") or []),
                        "overlap_level": p.get("overlap_level") or None,
                        "overlap_score": overlap_score,
                    })

        normalized["similar_papers"] = normalized_papers

        # 3. Similar Projects
        projects_input = raw_dict.get("similar_projects")
        if projects_input is None:
            # Look in Member 1 opensource_evidence
            opensource = raw_dict.get("opensource_evidence", {})
            if isinstance(opensource, Mapping):
                projects_input = opensource.get("top_repos", [])

        normalized_projects = []
        if isinstance(projects_input, list):
            for proj in projects_input:
                if isinstance(proj, Mapping):
                    name_val = str(proj.get("name") or proj.get("full_name") or proj.get("title", "")).strip()
                    if not name_val:
                        continue
                    url_val = proj.get("url")
                    if not url_val or not isinstance(url_val, str) or not url_val.strip():
                        url_val = None
                    else:
                        url_val = url_val.strip()

                    stars_val = proj.get("stars")
                    try:
                        stars_val = int(stars_val) if stars_val is not None and int(stars_val) >= 0 else None
                    except (ValueError, TypeError):
                        stars_val = None

                    sim_score = proj.get("similarity_score")
                    try:
                        sim_score = float(sim_score) if sim_score is not None and 0 <= float(sim_score) <= 1 else None
                    except (ValueError, TypeError):
                        sim_score = None

                    topics = proj.get("topics", [])
                    if isinstance(topics, str):
                        topics = [t.strip() for t in topics.split(",") if t.strip()]
                    elif not isinstance(topics, list):
                        topics = []

                    normalized_projects.append({
                        "name": name_val,
                        "description": proj.get("description") or None,
                        "stars": stars_val,
                        "language": proj.get("language") or None,
                        "url": url_val,
                        "readme": proj.get("readme") or None,
                        "topics": topics,
                        "similarity_score": sim_score,
                    })

        normalized["similar_projects"] = normalized_projects

        # 4. Common Elements
        common_objectives = raw_dict.get("common_objectives") or []
        common_methods = raw_dict.get("common_methods") or []
        common_technologies = raw_dict.get("common_technologies") or []

        # Check Member 1 overlap_analysis aggregate
        overlap_analysis = raw_dict.get("overlap_analysis", {})
        if isinstance(overlap_analysis, Mapping):
            agg = overlap_analysis.get("aggregate", {})
            if isinstance(agg, Mapping):
                if not common_objectives:
                    common_objectives = agg.get("most_common_shared_objectives", [])
                if not common_technologies:
                    common_technologies = agg.get("most_common_shared_technologies", [])
                if not common_methods:
                    shared_meth = agg.get("most_common_shared_methodology", []) or []
                    shared_concepts = agg.get("most_common_shared_concepts", []) or []
                    common_methods = list(dict.fromkeys([*shared_meth, *shared_concepts]))

        normalized["common_objectives"] = list(common_objectives) if isinstance(common_objectives, (list, set)) else []
        normalized["common_methods"] = list(common_methods) if isinstance(common_methods, (list, set)) else []
        normalized["common_technologies"] = list(common_technologies) if isinstance(common_technologies, (list, set)) else []
        normalized["evidence_source"] = raw_dict.get("evidence_source", "member_1_api")

        return ResearchEvidence.model_validate(normalized)

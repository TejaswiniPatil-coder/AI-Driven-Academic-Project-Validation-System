"""
Evidence Generation Service (Phase J)
=======================================
Creates a structured evidence package combining all analysis results.
This is the final output of Member 1's subsystem.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime


class EvidenceService:
    """Generates structured evidence packages from analysis results."""

    def generate_evidence(
        self,
        project_data: Dict,
        understanding: Dict,
        research_results: Optional[Dict],
        github_results: Optional[Dict],
        similarity_results: Dict,
        overlap_results: List[Dict],
        overlap_aggregate: Dict,
        originality: Dict,
    ) -> Dict:
        """
        Generate a complete evidence package.
        
        This is the final deliverable of the Research Intelligence subsystem.
        It contains all traceable evidence supporting the originality analysis.
        """
        # Project summary
        project_evidence = {
            "title": project_data.get("title", ""),
            "description": project_data.get("description", ""),
            "domain": understanding.get("domain", ""),
            "main_task": understanding.get("main_task", ""),
            "problem": understanding.get("problem", ""),
            "objectives": understanding.get("objectives", []),
            "methodology": understanding.get("methodology", []),
            "technologies": understanding.get("technologies", []),
            "keywords": understanding.get("keywords", []),
            "key_concepts": understanding.get("key_concepts", []),
        }

        # Academic evidence (prioritize similarity-ranked top papers)
        academic_evidence = []
        research_docs = research_results.get("documents", []) if research_results else []
        ranked_research = similarity_results.get("research", [])
        papers_to_include = ranked_research[:10] if ranked_research else research_docs[:10]

        overlap_by_title = {
            o.get("title", ""): o.get("overlap", {})
            for o in overlap_results
            if o.get("title")
        }

        for doc in papers_to_include:
            title = doc.get("title", "")
            overlap_info = overlap_by_title.get(title, {})

            academic_evidence.append({
                "title": title,
                "authors": doc.get("authors", [])[:5],
                "year": doc.get("year"),
                "venue": doc.get("venue", ""),
                "abstract": doc.get("abstract", ""),
                "doi": doc.get("doi", ""),
                "url": doc.get("url", ""),
                "source": doc.get("source", ""),
                "similarity_score": doc.get("similarity_score", 0),
                "shared_keywords": overlap_info.get("shared_keywords", []),
                "shared_concepts": overlap_info.get("shared_concepts", []),
                "shared_methodology": overlap_info.get("shared_methodology", []),
                "overlap_level": overlap_info.get("overlap_level", "Unknown"),
                "overlap_score": overlap_info.get("overlap_score"),
            })

        # GitHub evidence (prioritize similarity-ranked top repos)
        github_evidence = []
        github_repos = github_results.get("repositories", []) if github_results else []
        ranked_github = similarity_results.get("github", [])
        repos_to_include = ranked_github[:10] if ranked_github else github_repos[:10]

        for repo in repos_to_include:
            github_evidence.append({
                "name": repo.get("name", ""),
                "full_name": repo.get("full_name", ""),
                "owner": repo.get("owner", ""),
                "description": repo.get("description", ""),
                "url": repo.get("url", ""),
                "stars": repo.get("stars", 0),
                "language": repo.get("language", ""),
                "topics": repo.get("topics", []),
                "similarity_score": repo.get("similarity_score", 0),
            })

        # Similarity statistics
        sim_stats = similarity_results.get("statistics", {})

        # Full evidence package
        evidence = {
            "generated_at": datetime.utcnow().isoformat(),
            "project": project_evidence,
            "academic_evidence": {
                "total_papers_retrieved": len(research_docs),
                "sources_used": research_results.get("sources", {}) if research_results else {},
                "queries_used": research_results.get("queries_used", []) if research_results else [],
                "top_papers": academic_evidence,
            },
            "opensource_evidence": {
                "total_repos_retrieved": len(github_repos),
                "queries_used": github_results.get("queries_used", []) if github_results else [],
                "top_repos": github_evidence,
            },
            "similarity_statistics": sim_stats,
            "overlap_analysis": {
                "aggregate": overlap_aggregate,
                "details": overlap_results[:10],  # Top 10 with overlap details
            },
            "originality_analysis": originality,
            "summary": self._generate_summary(originality, sim_stats, overlap_aggregate),
        }

        return evidence

    def _generate_summary(self, originality: Dict, sim_stats: Dict, overlap_agg: Dict) -> str:
        """Generate a human-readable summary of the evidence."""
        indicator = originality.get("indicator", "Unknown")
        highest = sim_stats.get("highest", 0)
        total = overlap_agg.get("total_docs_analyzed", 0)
        high_count = overlap_agg.get("high_overlap_count", 0)

        summary = (
            f"Originality Indicator: {indicator}. "
            f"Analyzed {total} retrieved documents. "
            f"Highest semantic similarity: {highest:.2f}. "
            f"{high_count} document(s) with high concept overlap. "
            f"{originality.get('interpretation', '')}"
        )
        return summary


evidence_service = EvidenceService()

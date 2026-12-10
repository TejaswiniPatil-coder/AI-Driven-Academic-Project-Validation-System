"""
Overlap Analysis Service (Phase H)
====================================
Identifies meaningful concept overlap between the student's project
and retrieved academic/open-source work.

Goes beyond raw similarity scores to explain WHY something is similar:
- Shared keywords and concepts
- Common methodology
- Same technologies
- Overlapping problem domain
- Related objectives

Viva Explanation:
    A similarity score of 0.87 alone is not useful. We need to explain
    WHAT concepts overlap. This module compares extracted concepts from
    the student's project against retrieved papers/repos to produce
    human-readable overlap evidence.
"""

from typing import List, Dict, Set, Any
import re


class OverlapAnalysisService:
    """Analyzes feature/concept overlap between project and retrieved work."""

    def analyze_overlap_with_document(
        self,
        project_concepts: Dict,
        doc: Dict,
    ) -> Dict:
        """
        Analyze concept overlap between project and a single document.
        
        Compares: keywords, technologies, methodology, domain, problem concepts.
        Returns structured overlap evidence.
        """
        doc_text = " ".join([
            str(doc.get("title", "")),
            str(doc.get("abstract", "")),
            str(doc.get("description", "")),
            str(doc.get("readme_content", "")),
        ]).lower()

        doc_words = set(re.findall(r'\b\w{3,}\b', doc_text))

        overlap = {}

        # 1. Keyword overlap
        project_kw = set(k.lower() for k in project_concepts.get("keywords", []))
        shared_keywords = []
        for kw in project_kw:
            kw_words = kw.split()
            if any(w in doc_text for w in kw_words if len(w) > 3):
                shared_keywords.append(kw)
        overlap["shared_keywords"] = shared_keywords

        # 2. Technology overlap
        project_tech = set(t.lower() for t in project_concepts.get("technologies", []))
        shared_tech = [t for t in project_tech if t in doc_text or t in doc_words]
        overlap["shared_technologies"] = shared_tech

        # 3. Methodology overlap
        project_meth = project_concepts.get("methodology", [])
        shared_meth = []
        for m in project_meth:
            m_words = [w for w in re.findall(r'\b\w{4,}\b', m.lower())]
            if m_words and any(w in doc_text for w in m_words):
                shared_meth.append(m)
        overlap["shared_methodology"] = shared_meth

        # 3b. Objective overlap (check if >=50% of meaningful terms in an objective appear in doc)
        project_objectives = project_concepts.get("objectives", [])
        shared_objectives = []
        stop_terms = {"with", "using", "from", "that", "this", "into", "over", "across", "build", "develop", "create", "system", "model", "achieve", "provide"}
        for obj in project_objectives:
            obj_words = [w for w in re.findall(r'\b\w{4,}\b', str(obj).lower()) if w not in stop_terms]
            if len(obj_words) >= 2:
                matched_count = sum(1 for w in obj_words if w in doc_text)
                if matched_count / len(obj_words) >= 0.5:
                    shared_objectives.append(obj)
        overlap["shared_objectives"] = shared_objectives

        # 4. Domain match
        project_domain = project_concepts.get("domain", "").lower()
        domain_match = project_domain in doc_text if project_domain else False
        overlap["domain_match"] = domain_match

        # 5. Key concepts overlap
        project_key = set(c.lower() for c in project_concepts.get("key_concepts", []))
        shared_concepts = [c for c in project_key if c in doc_text or c in doc_words]
        overlap["shared_concepts"] = shared_concepts

        # 6. Problem similarity (check if problem terms appear)
        problem = project_concepts.get("problem", "").lower()
        problem_words = [w for w in re.findall(r'\b\w{4,}\b', problem)]
        problem_matches = [w for w in problem_words if w in doc_words]
        overlap["problem_term_matches"] = problem_matches[:10]

        # 7. Compute overlap score (weighted)
        score = 0.0
        score += min(len(shared_keywords) * 0.1, 0.3)      # Max 0.3
        score += min(len(shared_tech) * 0.1, 0.2)           # Max 0.2
        score += min(len(shared_meth) * 0.1, 0.15)          # Max 0.15
        score += 0.1 if domain_match else 0.0                # Max 0.1
        score += min(len(shared_concepts) * 0.05, 0.15)     # Max 0.15
        score += min(len(problem_matches) * 0.02, 0.1)      # Max 0.1
        overlap["overlap_score"] = round(min(score, 1.0), 4)

        # 8. Summary
        total_shared = (len(shared_keywords) + len(shared_tech) + 
                       len(shared_meth) + len(shared_concepts))
        if total_shared >= 8:
            overlap["overlap_level"] = "High"
        elif total_shared >= 4:
            overlap["overlap_level"] = "Moderate"
        elif total_shared >= 1:
            overlap["overlap_level"] = "Low"
        else:
            overlap["overlap_level"] = "Minimal"

        return overlap

    def analyze_all_overlaps(
        self,
        project_concepts: Dict,
        documents: List[Dict],
    ) -> List[Dict]:
        """Analyze overlap for all documents and attach results."""
        results = []
        for doc in documents:
            overlap = self.analyze_overlap_with_document(project_concepts, doc)
            doc_result = {
                "title": doc.get("title") or doc.get("name", ""),
                "source": doc.get("source", ""),
                "similarity_score": doc.get("similarity_score", 0),
                "overlap": overlap,
            }
            results.append(doc_result)

        # Sort by overlap score
        results.sort(key=lambda x: x["overlap"]["overlap_score"], reverse=True)
        return results

    def compute_aggregate_overlap(self, overlap_results: List[Dict]) -> Dict:
        """Compute aggregate overlap statistics across all documents."""
        if not overlap_results:
            return {"total_docs": 0}

        all_shared_kw = set()
        all_shared_tech = set()
        all_shared_concepts = set()
        all_shared_meth = set()
        all_shared_obj = set()
        overlap_scores = []

        for r in overlap_results:
            o = r.get("overlap", {})
            all_shared_kw.update(o.get("shared_keywords", []))
            all_shared_tech.update(o.get("shared_technologies", []))
            all_shared_concepts.update(o.get("shared_concepts", []))
            all_shared_meth.update(o.get("shared_methodology", []))
            all_shared_obj.update(o.get("shared_objectives", []))
            overlap_scores.append(o.get("overlap_score", 0))

        high_overlap = sum(1 for s in overlap_scores if s >= 0.4)
        moderate_overlap = sum(1 for s in overlap_scores if 0.2 <= s < 0.4)

        return {
            "total_docs_analyzed": len(overlap_results),
            "high_overlap_count": high_overlap,
            "moderate_overlap_count": moderate_overlap,
            "most_common_shared_keywords": sorted(all_shared_kw)[:10],
            "most_common_shared_technologies": sorted(all_shared_tech)[:10],
            "most_common_shared_concepts": sorted(all_shared_concepts)[:10],
            "most_common_shared_methodology": sorted(all_shared_meth)[:10],
            "most_common_shared_objectives": sorted(all_shared_obj)[:10],
            "avg_overlap_score": round(sum(overlap_scores) / len(overlap_scores), 4) if overlap_scores else 0,
        }


overlap_service = OverlapAnalysisService()

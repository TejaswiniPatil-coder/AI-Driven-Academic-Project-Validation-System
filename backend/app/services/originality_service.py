"""
Originality Analysis Service (Phase I)
========================================
Estimates how much a proposed project overlaps with existing work.

IMPORTANT: This is NOT a plagiarism detector. 
A similarity score is EVIDENCE of relatedness, NOT proof of copying.

The originality indicator combines:
- Semantic similarity scores
- Concept overlap analysis
- Number of highly similar works found

Output: An originality indicator with transparent scoring and explanation.

Viva Explanation:
    We combine multiple signals (semantic similarity, keyword overlap,
    methodology overlap) into a single originality indicator. The weights
    are configurable and transparent. High overlap means the student
    should acknowledge existing work and clearly explain what is NEW
    about their approach.
"""

from typing import List, Dict, Any

# Configurable weights for originality components
DEFAULT_WEIGHTS = {
    "semantic_similarity": 0.40,   # How semantically similar is the most similar work?
    "concept_overlap": 0.25,       # How many concepts are shared?
    "methodology_overlap": 0.15,   # Same methodology?
    "technology_overlap": 0.10,    # Same technologies?
    "volume_of_similar": 0.10,     # How many similar works exist?
}


class OriginalityService:
    """Computes transparent originality indicators."""

    def __init__(self, weights: Dict[str, float] = None):
        self.weights = weights or DEFAULT_WEIGHTS

    def analyze(
        self,
        similarity_stats: Dict,
        overlap_aggregate: Dict,
        top_similar: List[Dict],
        project_concepts: Dict,
    ) -> Dict:
        """
        Compute originality analysis.
        
        Args:
            similarity_stats: Stats from similarity_service (highest, average, etc.)
            overlap_aggregate: Aggregate overlap from overlap_service
            top_similar: Top-K most similar documents with overlap info
            project_concepts: Extracted project concepts
            
        Returns:
            Originality analysis with score, indicator, and explanations
        """
        # Component 1: Semantic similarity (0-1, higher = more overlap)
        highest_sim = similarity_stats.get("highest", 0)
        top5_avg = similarity_stats.get("top_5_avg", 0)
        sim_component = (highest_sim * 0.6 + top5_avg * 0.4)

        # Component 2: Concept overlap (0-1)
        avg_overlap = overlap_aggregate.get("avg_overlap_score", 0)
        concept_component = avg_overlap

        # Component 3: Methodology overlap
        meth_count = 0
        for doc in top_similar[:5]:
            overlap = doc.get("overlap", {})
            if overlap.get("shared_methodology"):
                meth_count += 1
        meth_component = min(meth_count / 5.0, 1.0)

        # Component 4: Technology overlap
        shared_tech_count = len(overlap_aggregate.get("most_common_shared_technologies", []))
        total_tech = len(project_concepts.get("technologies", []))
        tech_component = min(shared_tech_count / max(total_tech, 1), 1.0)

        # Component 5: Volume of similar works
        high_overlap = overlap_aggregate.get("high_overlap_count", 0)
        total_docs = overlap_aggregate.get("total_docs_analyzed", 1)
        volume_component = min(high_overlap / max(total_docs * 0.3, 1), 1.0)

        # Weighted combination (0-1, higher = more overlap = less original)
        overlap_score = (
            self.weights["semantic_similarity"] * sim_component +
            self.weights["concept_overlap"] * concept_component +
            self.weights["methodology_overlap"] * meth_component +
            self.weights["technology_overlap"] * tech_component +
            self.weights["volume_of_similar"] * volume_component
        )
        overlap_score = round(min(overlap_score, 1.0), 4)

        # Originality = inverse of overlap
        originality_score = round(1.0 - overlap_score, 4)

        # Determine indicator level
        if overlap_score >= 0.7:
            indicator = "High Overlap"
            interpretation = (
                "Significant existing work found with similar concepts, methodology, "
                "and problem domain. The student should clearly differentiate their "
                "contribution from existing work."
            )
        elif overlap_score >= 0.4:
            indicator = "Moderate Overlap"
            interpretation = (
                "Some related work exists. The project shares concepts with existing "
                "research but may have unique aspects. The student should acknowledge "
                "prior work and highlight novel contributions."
            )
        elif overlap_score >= 0.2:
            indicator = "Lower Overlap"
            interpretation = (
                "Limited similar work found. The project appears to have a relatively "
                "unique combination of problem, methodology, or application area."
            )
        else:
            indicator = "Minimal Overlap"
            interpretation = (
                "Very little similar work found. The project appears to address a "
                "relatively unexplored area or uses a novel approach."
            )

        # Build strongest overlap reasons
        reasons = []
        if highest_sim >= 0.7:
            reasons.append(f"Highest semantic similarity: {highest_sim:.2f} (closely related work exists)")
        if high_overlap >= 3:
            reasons.append(f"{high_overlap} documents with high concept overlap")
        shared_kw = overlap_aggregate.get("most_common_shared_keywords", [])
        if shared_kw:
            reasons.append(f"Shared keywords: {', '.join(shared_kw[:5])}")
        shared_tech = overlap_aggregate.get("most_common_shared_technologies", [])
        if shared_tech:
            reasons.append(f"Shared technologies: {', '.join(shared_tech[:5])}")
        if meth_count > 0:
            reasons.append(f"{meth_count} of top-5 papers share methodology elements")

        return {
            "originality_score": originality_score,
            "overlap_score": overlap_score,
            "indicator": indicator,
            "interpretation": interpretation,
            "reasons": reasons,
            "component_scores": {
                "semantic_similarity": round(sim_component, 4),
                "concept_overlap": round(concept_component, 4),
                "methodology_overlap": round(meth_component, 4),
                "technology_overlap": round(tech_component, 4),
                "volume_of_similar": round(volume_component, 4),
            },
            "weights_used": self.weights,
            "disclaimer": (
                "This is a similarity-based originality screening tool, NOT a plagiarism detector. "
                "High semantic overlap indicates related existing work, not academic misconduct. "
                "Students should use this evidence to acknowledge prior work and clarify their "
                "unique contributions."
            ),
        }


originality_service = OriginalityService()

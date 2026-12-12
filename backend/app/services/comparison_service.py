"""Three-Project Comparison & Best-Project Ranking Service.

Compares three evaluated project analyses using transparent, configurable,
role-aware weighted scoring. Never selects blindly by originality alone;
integrates feasibility, research gap, complexity manageability, existing
solution ecosystem, potential impact, and role suitability.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from app.services.llm_service import llm_service
from app.services.role_recommendation_service import UserCategory

logger = logging.getLogger(__name__)

# Transparent configurable weights per user category (each sums to 1.00).
# Notice originality is only 12-18% of the final weighted decision so balanced,
# high-feasibility, role-appropriate ideas win appropriately.
DEFAULT_COMPARISON_WEIGHTS: Dict[UserCategory, Dict[str, float]] = {
    "researcher": {
        "originality": 0.16,
        "novelty": 0.24,
        "research_gap": 0.24,
        "feasibility": 0.12,
        "complexity_manageability": 0.04,
        "impact": 0.12,
        "role_suitability": 0.08,
    },
    "final_year_student": {
        "originality": 0.14,
        "novelty": 0.18,
        "research_gap": 0.12,
        "feasibility": 0.22,
        "complexity_manageability": 0.12,
        "impact": 0.12,
        "role_suitability": 0.10,
    },
    "first_year_student": {
        "originality": 0.08,
        "novelty": 0.10,
        "research_gap": 0.05,
        "feasibility": 0.27,
        "complexity_manageability": 0.25,
        "impact": 0.10,
        "role_suitability": 0.15,
    },
}

_WEIGHT_LABELS: Dict[str, str] = {
    "originality": "Originality",
    "novelty": "Novelty",
    "research_gap": "Research Gap",
    "feasibility": "Technical Feasibility",
    "complexity_manageability": "Complexity Manageability",
    "impact": "Potential Impact",
    "role_suitability": "Role Suitability",
}


class ProjectComparisonService:
    """Compares 3 analyzed project evaluations and computes explainable 1st/2nd/3rd rankings."""

    def resolve_weights(
        self,
        user_category: UserCategory,
        custom_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Return normalized comparison weights (sum == 1.0) for the selected role."""
        base = dict(DEFAULT_COMPARISON_WEIGHTS.get(user_category, DEFAULT_COMPARISON_WEIGHTS["final_year_student"]))
        if not custom_weights:
            return base

        merged = dict(base)
        for key in base:
            if key in custom_weights and custom_weights[key] is not None:
                val = float(custom_weights[key])
                if val < 0:
                    raise ValueError(f"Weight for '{key}' cannot be negative.")
                merged[key] = val

        total = sum(merged.values())
        if total <= 0:
            raise ValueError("Sum of comparison weights must be greater than 0.")
        return {k: round(v / total, 4) for k, v in merged.items()}

    def compare(
        self,
        *,
        evaluated_projects: List[Dict[str, Any]],
        user_category: UserCategory = "final_year_student",
        custom_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Compute per-project comparison metrics, weighted scores, and 1st/2nd/3rd recommendation."""
        if len(evaluated_projects) != 3:
            raise ValueError("Exactly 3 evaluated projects are required for comparison.")

        weights = self.resolve_weights(user_category, custom_weights)
        scored_items: List[Dict[str, Any]] = []

        for idx, item in enumerate(evaluated_projects):
            metrics = self._extract_project_metrics(item, user_category)
            breakdown = {
                dim: round(metrics[dim] * weights[dim], 2)
                for dim in weights
            }
            overall_score = round(sum(breakdown.values()), 2)

            strengths, weaknesses = self._build_strengths_weaknesses(item, metrics, user_category)
            risks = self._build_risks(item, metrics)
            improvements = self._build_improvements(item, metrics, user_category)

            scored_items.append({
                "input_index": idx + 1,
                "project_id": item.get("project_id", f"idea-{idx + 1}"),
                "project_title": item.get("project_title", f"Project Idea {idx + 1}"),
                "decision": item.get("decision", "UNKNOWN"),
                "overall_score": overall_score,
                "metrics": metrics,
                "score_breakdown": breakdown,
                "technologies": item.get("technologies", []),
                "technology_count": metrics["technology_count"],
                "existing_papers_count": metrics["existing_papers_count"],
                "existing_repos_count": metrics["existing_repos_count"],
                "existing_solutions_summary": metrics["existing_solutions_summary"],
                "metric_explanations": metrics["explanations"],
                "strengths": strengths,
                "weaknesses": weaknesses,
                "risks_and_limitations": risks,
                "suggested_improvements": improvements,
                "role_summary": (item.get("role_recommendations") or {}).get("summary", ""),
            })

        # Sort deterministically by overall_score desc, then feasibility, then novelty, then input order
        ranked = sorted(
            scored_items,
            key=lambda x: (
                -x["overall_score"],
                -x["metrics"]["feasibility"],
                -x["metrics"]["novelty"],
                x["input_index"],
            ),
        )

        labels = ["1st Ranked (Best Recommended)", "2nd Ranked", "3rd Ranked"]
        for rank_idx, entry in enumerate(ranked):
            entry["rank"] = rank_idx + 1
            entry["rank_label"] = labels[rank_idx]
            entry["ranking_reasons"] = self._build_ranking_reasons(entry, ranked, weights)

        winner = ranked[0]
        runner_up = ranked[1]
        third = ranked[2]
        why_recommended = self._build_winner_explanation(winner, runner_up, third, user_category, weights)

        if llm_service.is_configured():
            refined = self._try_llm_comparison_synthesis(
                ranked=ranked,
                user_category=user_category,
                weights=weights,
                fallback_explanation=why_recommended,
            )
            if refined:
                why_recommended = refined

        comparison_table = [
            {
                "rank": entry["rank"],
                "rank_label": entry["rank_label"],
                "project_id": entry["project_id"],
                "project_title": entry["project_title"],
                "overall_score": entry["overall_score"],
                "decision": entry["decision"],
                "originality": entry["metrics"]["originality"],
                "novelty": entry["metrics"]["novelty"],
                "research_gap": entry["metrics"]["research_gap"],
                "feasibility": entry["metrics"]["feasibility"],
                "complexity_manageability": entry["metrics"]["complexity_manageability"],
                "impact": entry["metrics"]["impact"],
                "role_suitability": entry["metrics"]["role_suitability"],
                "technology_requirements": entry["technologies"],
                "existing_solutions_summary": entry["existing_solutions_summary"],
                "metric_explanations": entry["metric_explanations"],
            }
            for entry in ranked
        ]

        return {
            "user_category": user_category,
            "weights_used": weights,
            "weight_labels": _WEIGHT_LABELS,
            "ranking_methodology": (
                "Each project is independently analyzed through Member 1 (SBERT + Academic/GitHub retrieval + "
                "Overlap + Originality) and Member 2 (Novelty + Feasibility + Multi-Agent Decision). "
                "The final score is a transparent weighted sum across 7 dimensions rather than selecting "
                "by originality alone."
            ),
            "comparison_table": comparison_table,
            "ranked_projects": ranked,
            "recommended_project": {
                "project_id": winner["project_id"],
                "project_title": winner["project_title"],
                "overall_score": winner["overall_score"],
                "decision": winner["decision"],
                "why_recommended": why_recommended,
            },
        }

    def _extract_project_metrics(self, item: Dict[str, Any], user_category: UserCategory) -> Dict[str, Any]:
        orig = round(float(item.get("originality_score", 0.0)), 2)
        nov = round(float(item.get("novelty_score") or 0.0), 2)
        feas = round(float(item.get("feasibility_score") or 0.0), 2)

        top_papers = item.get("top_similar_papers") or []
        top_repos = item.get("top_similar_repos") or []
        avg_sim = float((item.get("similarity_stats") or {}).get("avg_similarity", 0.0) or 0.0)

        novel_elements = item.get("novel_elements") or []
        existing_elements = item.get("existing_elements") or []
        total_elem = len(novel_elements) + len(existing_elements)
        distinct_ratio = (len(novel_elements) / total_elem) if total_elem > 0 else 0.5

        # Research gap combines (1 - average literature overlap) with distinct-to-existing element ratio
        sim_gap_component = max(0.0, min(100.0, (1.0 - avg_sim) * 100.0))
        research_gap = round(0.55 * sim_gap_component + 0.45 * (distinct_ratio * 100.0), 2)

        # Complexity manageability from Member 2 Technical complexity criterion + declared stack size
        techs = item.get("technologies") or []
        tech_count = len(techs)
        feas_criteria = item.get("feasibility_criteria") or []
        comp_crit = next(
            (c for c in feas_criteria if (c.get("name") or "") == "Technical complexity"),
            None,
        )
        if comp_crit and comp_crit.get("score") is not None:
            complexity_manageability = round(float(comp_crit["score"]), 2)
        else:
            complexity_manageability = round(max(20.0, min(95.0, 95.0 - tech_count * 7.5)), 2)

        # Potential impact derived from objectives richness, dataset/outcome grounding, and novelty/gap
        understanding = item.get("understanding") or {}
        obj_count = len(understanding.get("objectives") or [])
        has_dataset = bool(item.get("has_dataset"))
        has_outcome = bool(item.get("has_expected_outcome"))
        scope_grounding = min(100.0, 40.0 + min(obj_count, 4) * 10.0 + (10.0 if has_dataset else 0.0) + (10.0 if has_outcome else 0.0))
        impact = round(0.45 * scope_grounding + 0.30 * nov + 0.25 * research_gap, 2)

        # Role suitability reflects genuine needs of each user category
        if user_category == "researcher":
            role_suitability = round(0.45 * research_gap + 0.35 * nov + 0.20 * feas, 2)
        elif user_category == "first_year_student":
            # Penalize very large stacks for 1st-year students; reward manageable complexity & high feasibility
            stack_bonus = 90.0 if tech_count <= 4 else max(25.0, 90.0 - (tech_count - 4) * 15.0)
            role_suitability = round(0.45 * complexity_manageability + 0.35 * feas + 0.20 * stack_bonus, 2)
        else:
            # Final-year capstone balances solid feasibility with meaningful originality/novelty
            role_suitability = round(0.40 * feas + 0.30 * nov + 0.15 * orig + 0.15 * complexity_manageability, 2)

        papers_cnt = len(top_papers)
        repos_cnt = len(top_repos)
        if papers_cnt + repos_cnt == 0:
            existing_summary = "Sparse retrieval evidence (0 papers, 0 repos)"
        else:
            existing_summary = f"{papers_cnt} similar paper(s), {repos_cnt} similar GitHub repo(s) (avg sim {round(avg_sim * 100, 1)}%)"

        explanations = {
            "originality": f"Originality screening score is {orig}/100 against retrieved academic & GitHub literature.",
            "novelty": f"Weighted novelty indicator is {nov}/100 ({len(novel_elements)} distinct vs {len(existing_elements)} overlapping element(s)).",
            "research_gap": f"Research gap index is {research_gap}/100 based on inverse average similarity and distinct feature ratio.",
            "feasibility": f"Deterministic feasibility score is {feas}/100 across assessed engineering criteria.",
            "complexity_manageability": f"Complexity manageability is {complexity_manageability}/100 across {tech_count} declared technology item(s).",
            "impact": f"Potential impact is {impact}/100 combining scope grounding, novelty, and literature gap.",
            "role_suitability": f"Suitability for {user_category.replace('_', ' ')} is {role_suitability}/100.",
        }

        return {
            "originality": orig,
            "novelty": nov,
            "research_gap": research_gap,
            "feasibility": feas,
            "complexity_manageability": complexity_manageability,
            "impact": impact,
            "role_suitability": role_suitability,
            "technology_count": tech_count,
            "existing_papers_count": papers_cnt,
            "existing_repos_count": repos_cnt,
            "existing_solutions_summary": existing_summary,
            "explanations": explanations,
        }

    def _build_strengths_weaknesses(
        self,
        item: Dict[str, Any],
        metrics: Dict[str, Any],
        user_category: UserCategory,
    ) -> tuple[List[str], List[str]]:
        strengths: List[str] = []
        weaknesses: List[str] = []

        if metrics["feasibility"] >= 60:
            strengths.append(f"Strong technical feasibility ({metrics['feasibility']}/100) supports reliable execution.")
        else:
            weaknesses.append(f"Lower feasibility score ({metrics['feasibility']}/100) indicates delivery or resource gaps.")

        if metrics["novelty"] >= 50:
            strengths.append(f"Meaningful novelty differentiation ({metrics['novelty']}/100) vs retrieved prior work.")
        else:
            weaknesses.append(f"Moderate/low novelty score ({metrics['novelty']}/100) with notable overlap.")

        if metrics["research_gap"] >= 60:
            strengths.append(f"Clear research gap ({metrics['research_gap']}/100) with room for original contribution.")
        elif metrics["research_gap"] < 40:
            weaknesses.append(f"Crowded research area (research gap {metrics['research_gap']}/100); needs sharper focus.")

        if metrics["complexity_manageability"] >= 70:
            strengths.append(f"Manageable technical stack ({metrics['technology_count']} technologies, score {metrics['complexity_manageability']}/100).")
        elif metrics["complexity_manageability"] < 50:
            weaknesses.append(f"High integration complexity across {metrics['technology_count']} components (manageability {metrics['complexity_manageability']}/100).")

        if metrics["role_suitability"] >= 65:
            strengths.append(f"Well aligned with {user_category.replace('_', ' ')} constraints ({metrics['role_suitability']}/100).")
        else:
            weaknesses.append(f"Sub-optimal fit for {user_category.replace('_', ' ')} ({metrics['role_suitability']}/100).")

        if not strengths:
            strengths.append("Balanced baseline scope with identifiable improvement hooks.")
        if not weaknesses:
            weaknesses.append("Ensure benchmark datasets and baseline evaluations are documented early.")
        return strengths, weaknesses

    def _build_risks(self, item: Dict[str, Any], metrics: Dict[str, Any]) -> List[str]:
        risks: List[str] = []
        if item.get("decision") == "REJECT":
            risks.append("Pipeline flagged REJECT due to low originality/novelty or severe feasibility constraints.")
        elif item.get("decision") == "RECONSIDER":
            risks.append("Pipeline flagged RECONSIDER — requires scope refinement or stronger differentiation before approval.")

        if metrics["existing_papers_count"] + metrics["existing_repos_count"] == 0:
            risks.append("Limited retrieval evidence returned — verify domain keywords and literature manually.")
        if not item.get("has_dataset"):
            risks.append("No dataset explicitly verified in submission — data acquisition risk during implementation.")
        if metrics["technology_count"] > 6:
            risks.append(f"Stack sprawl risk ({metrics['technology_count']} tools to integrate and test).")
        if not risks:
            risks.append("Standard execution risk — validate baseline metrics in Phase 3 prototype.")
        return risks

    def _build_improvements(
        self,
        item: Dict[str, Any],
        metrics: Dict[str, Any],
        user_category: UserCategory,
    ) -> List[str]:
        role_recs = (item.get("role_recommendations") or {}).get("actionable_recommendations") or []
        improvements = list(role_recs[:3])
        if metrics["feasibility"] < 50 and "Dataset" not in " ".join(improvements):
            improvements.append("Specify exact public dataset, hardware requirements, and semester milestone plan to raise feasibility.")
        if metrics["originality"] < 40:
            improvements.append("Narrow the problem statement to a specific underserved niche or add quantitative baseline comparison.")
        if user_category == "first_year_student" and metrics["technology_count"] > 4:
            improvements.append("Trim the implementation to 3–4 core technologies so a beginner team can deliver a working demo.")
        return improvements[:4]

    def _build_ranking_reasons(
        self,
        entry: Dict[str, Any],
        ranked: List[Dict[str, Any]],
        weights: Dict[str, float],
    ) -> List[str]:
        top_contributors = sorted(
            entry["score_breakdown"].items(),
            key=lambda kv: -kv[1],
        )[:3]
        reasons = [
            f"Overall weighted score: {entry['overall_score']}/100 (Pipeline decision: {entry['decision']}).",
            "Top weighted score drivers: " + ", ".join(
                f"{_WEIGHT_LABELS.get(k, k)} (+{v})" for k, v in top_contributors
            ) + ".",
        ]
        if entry["rank"] == 1:
            lead_over_2 = round(entry["overall_score"] - ranked[1]["overall_score"], 2)
            reasons.append(f"Leads #2 ('{ranked[1]['project_title']}') by +{lead_over_2} weighted points.")
        else:
            gap_behind_1 = round(ranked[0]["overall_score"] - entry["overall_score"], 2)
            reasons.append(f"Trails #1 ('{ranked[0]['project_title']}') by {gap_behind_1} weighted points.")
        return reasons

    def _build_winner_explanation(
        self,
        winner: Dict[str, Any],
        runner_up: Dict[str, Any],
        third: Dict[str, Any],
        user_category: UserCategory,
        weights: Dict[str, float],
    ) -> str:
        role_display = user_category.replace("_", " ").title()
        w_m = winner["metrics"]
        r_m = runner_up["metrics"]
        max_orig = max(winner["metrics"]["originality"], runner_up["metrics"]["originality"], third["metrics"]["originality"])
        not_just_orig = ""
        if w_m["originality"] < max_orig:
            not_just_orig = (
                f" Notably, it was NOT selected merely on originality (highest originality among the three was "
                f"{max_orig}/100 vs {w_m['originality']}/100 here); it won because higher feasibility, role fit, "
                f"and overall balance produced a superior weighted score."
            )
        return (
            f"'{winner['project_title']}' ranks #1 for a {role_display} with an overall weighted score of "
            f"{winner['overall_score']}/100, outperforming '{runner_up['project_title']}' ({runner_up['overall_score']}/100) "
            f"and '{third['project_title']}' ({third['overall_score']}/100). "
            f"It pairs Feasibility {w_m['feasibility']}/100, Novelty {w_m['novelty']}/100, and Role Suitability "
            f"{w_m['role_suitability']}/100 (compared to #{2}: Feasibility {r_m['feasibility']}/100, Novelty "
            f"{r_m['novelty']}/100).{not_just_orig}"
        )

    def _try_llm_comparison_synthesis(
        self,
        *,
        ranked: List[Dict[str, Any]],
        user_category: UserCategory,
        weights: Dict[str, float],
        fallback_explanation: str,
    ) -> Optional[str]:
        summary_payload = [
            {
                "rank": r["rank"],
                "title": r["project_title"],
                "overall_score": r["overall_score"],
                "decision": r["decision"],
                "metrics": {k: v for k, v in r["metrics"].items() if isinstance(v, (int, float))},
            }
            for r in ranked
        ]
        prompt = (
            f"Write ONE concise 3-4 sentence comparative explanation justifying why Rank #1 is recommended over "
            f"Rank #2 and Rank #3 for a '{user_category}'. Use ONLY the exact numbers below.\n"
            f"Weights: {json.dumps(weights)}\n"
            f"Ranked Results: {json.dumps(summary_payload)}"
        )
        try:
            text = llm_service.generate_text(prompt, temperature=0.2)
            cleaned = (text or "").strip()
            if len(cleaned) >= 40:
                return cleaned
        except Exception as exc:
            logger.debug("LLM comparison synthesis skipped, using deterministic explanation: %s", exc)
        return fallback_explanation


comparison_service = ProjectComparisonService()

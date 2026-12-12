"""Role-Based Project Search & Recommendation Service.

Tailors recommendations, gap analysis, complexity guidance, and next steps
specifically to the selected user category:
- researcher: literature gaps, unexplored intersections, research contributions
- final_year_student: major project feasibility vs novelty trade-offs, capstone features
- first_year_student: beginner-friendly scope, simplified concepts, achievable MVP
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional

from app.models import (
    DecisionResult,
    FeatureComparison,
    FeasibilityResult,
    NoveltyResult,
    ResearchEvidence,
)
from app.services.llm_service import llm_service

logger = logging.getLogger(__name__)

UserCategory = Literal["researcher", "final_year_student", "first_year_student"]

_BEGINNER_TECH_ALTERNATIVES = {
    "tensorflow": "scikit-learn or Teachable Machine / prebuilt Python APIs",
    "pytorch": "scikit-learn for tabular/basic ML or HuggingFace inference pipelines",
    "solidity": "Python + SQLite hash-chain simulation before deploying smart contracts",
    "ethereum": "local JSON/SQLite ledger prototype before Ethereum testnet",
    "ipfs": "local file storage with SHA-256 checksums before decentralized IPFS",
    "kubernetes": "single Docker container or direct local uvicorn/Flask server",
    "docker": "standard Python virtual environment (venv)",
    "react native": "simple responsive web UI with HTML/CSS or basic React",
    "bert": "TF-IDF + Logistic Regression or VADER baseline before Transformers",
    "roberta": "TF-IDF + Logistic Regression baseline before Transformers",
    "llm": "rule-based NLP + keyword matching or hosted API calls",
}

_ADVANCED_TECH_KEYWORDS = set(_BEGINNER_TECH_ALTERNATIVES.keys()) | {
    "cnn",
    "resnet50",
    "mobilenet",
    "transformers",
    "deep learning",
    "cryptography",
    "web3.js",
}


class RoleRecommendationService:
    """Generates genuinely role-differentiated recommendations from real evidence."""

    def recommend(
        self,
        *,
        user_category: UserCategory,
        understanding: Dict[str, Any],
        evidence: ResearchEvidence,
        originality: Dict[str, Any],
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        feature_comparisons: List[FeatureComparison],
        decision: DecisionResult,
    ) -> Dict[str, Any]:
        """Build structured, evidence-grounded recommendations for the selected user role."""
        if user_category == "researcher":
            base = self._for_researcher(
                understanding, evidence, originality, novelty, feasibility, feature_comparisons, decision
            )
        elif user_category == "first_year_student":
            base = self._for_first_year_student(
                understanding, evidence, originality, novelty, feasibility, decision
            )
        else:
            base = self._for_final_year_student(
                understanding, evidence, originality, novelty, feasibility, feature_comparisons, decision
            )

        # Optional grounded LLM enrichment when external API key is configured
        if llm_service.is_configured():
            enriched = self._try_llm_role_enrichment(
                user_category=user_category,
                base=base,
                evidence=evidence,
                originality=originality,
                novelty=novelty,
                feasibility=feasibility,
                decision=decision,
            )
            if enriched:
                base.update(enriched)
                base["generation_mode"] = "llm"
                return base

        base["generation_mode"] = "deterministic"
        return base

    def _for_researcher(
        self,
        understanding: Dict[str, Any],
        evidence: ResearchEvidence,
        originality: Dict[str, Any],
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        feature_comparisons: List[FeatureComparison],
        decision: DecisionResult,
    ) -> Dict[str, Any]:
        domain = understanding.get("domain") or evidence.project.domain or "Applied Computing"
        orig_pct = round(float(originality.get("originality_score", 0.0)) * 100, 1)

        distinct_features = [
            fc.feature.replace("Objective: ", "").replace("Technology: ", "")
            for fc in feature_comparisons
            if fc.difference.startswith("No direct text match")
        ]
        shared_methods = evidence.common_methods or understanding.get("methodology", [])
        papers = evidence.similar_papers[:5]
        repos = evidence.similar_projects[:5]

        research_gaps: List[str] = []
        if distinct_features:
            research_gaps.append(
                f"Unexplored / less-matched proposal elements in retrieved {domain} literature: "
                + ", ".join(distinct_features[:4])
            )
        papers_without_code = max(0, len(papers) - len(repos))
        if papers_without_code > 0:
            research_gaps.append(
                f"{papers_without_code} of {len(papers)} retrieved papers lack matching open-source reference "
                "implementations in GitHub search — indicating reproducibility / benchmarking gap."
            )
        if any(c.name == "Dataset availability" and c.status == "unknown" for c in feasibility.criteria):
            research_gaps.append(
                "Cross-dataset generalization and standardized benchmark validation remain unverified in the proposal."
            )
        if not research_gaps:
            research_gaps.append(
                f"High conceptual overlap ({round(float(originality.get('overlap_score', 0)) * 100, 1)}%) "
                f"requires an ablation study or novel theoretical formulation to establish a publishable contribution."
            )

        existing_approaches = [
            f"{p.title} ({p.year or 'Recent'}, sim={p.similarity_score if p.similarity_score is not None else 'N/A'}) — "
            f"methods/tags: {', '.join(p.shared_keywords[:3]) or domain}"
            for p in papers[:4]
        ] or [f"No close academic papers retrieved in {domain}; conduct broader systematic literature search."]

        directions = [
            f"Formulate a comparative baseline & ablation study against top retrieved work ({papers[0].title[:70]})"
            if papers
            else f"Establish an empirical benchmark dataset and baseline evaluation protocol for {domain}.",
            f"Investigate under-represented combinations around {', '.join(distinct_features[:3]) or domain} "
            "to maximize publishable novelty.",
            "Publish reproducible code, dataset splits, and statistical significance metrics (p-values / confidence intervals).",
        ]

        if orig_pct >= 55 and novelty.novelty_score >= 50:
            fit_label = "Strong Research Potential"
        elif orig_pct >= 30 or novelty.novelty_score >= 35:
            fit_label = "Moderate Research Fit — Needs Sharper Gap Focus"
        else:
            fit_label = "Crowded Topic — Pivot Methodology or Target Sub-Problem"

        return {
            "user_category": "researcher",
            "role_label": "Researcher",
            "suitability_verdict": fit_label,
            "summary": (
                f"For a Researcher in {domain}: Originality screening is {orig_pct}/100 with novelty {novelty.novelty_score}/100 "
                f"across {len(papers)} retrieved papers and {len(repos)} open-source repositories. "
                f"Focus on closing the {len(research_gaps)} identified literature and reproducibility gap(s)."
            ),
            "key_insights": research_gaps,
            "existing_reference_summary": existing_approaches,
            "actionable_recommendations": directions,
            "future_scope": [
                "Extend evaluation to multi-domain or out-of-distribution datasets.",
                "Submit a comparative survey or experimental paper highlighting ablation gains.",
            ],
            "recommended_tech_adjustments": list(evidence.project.technologies),
        }

    def _for_final_year_student(
        self,
        understanding: Dict[str, Any],
        evidence: ResearchEvidence,
        originality: Dict[str, Any],
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        feature_comparisons: List[FeatureComparison],
        decision: DecisionResult,
    ) -> Dict[str, Any]:
        domain = understanding.get("domain") or evidence.project.domain or "Software Engineering"
        techs = list(evidence.project.technologies)
        feas_score = feasibility.feasibility_score if feasibility.feasibility_score is not None else 0.0
        orig_pct = round(float(originality.get("originality_score", 0.0)) * 100, 1)

        complexity_crit = next((c for c in feasibility.criteria if c.name == "Technical complexity"), None)
        comp_score = complexity_crit.score if complexity_crit and complexity_crit.score is not None else 50.0

        shared_techs = set(t.lower() for t in evidence.common_technologies)
        distinct_techs = [t for t in techs if t.lower() not in shared_techs]

        advanced_features: List[str] = []
        if orig_pct < 50:
            advanced_features.append(
                f"Add an Explainable AI / visualization module or real-time deployment pipeline so the capstone "
                f"goes beyond standard {domain} tutorials."
            )
        if len(techs) > 6:
            advanced_features.append(
                f"Streamline the {len(techs)}-component stack (complexity score {comp_score}/100) by focusing on 4-5 core "
                "technologies so integration finishes cleanly within semester deadlines."
            )
        if distinct_techs:
            advanced_features.append(
                f"Highlight your distinct stack integration ({', '.join(distinct_techs[:4])}) with automated testing and quantitative metrics."
            )
        if not advanced_features:
            advanced_features.append(
                "Include comparative benchmarking against at least 2 baseline methods and a live interactive demo interface."
            )

        existing_projects = [
            f"{r.name} ({r.stars or 0} stars, {r.language or 'N/A'}, sim={r.similarity_score if r.similarity_score is not None else 'N/A'})"
            for r in evidence.similar_projects[:4]
        ] or ["No direct GitHub clones retrieved; build clean modular architecture with unit tests."]

        if feas_score >= 60 and (orig_pct >= 35 or novelty.novelty_score >= 40):
            fit_label = "Strong Final-Year Capstone Fit"
        elif feas_score < 40:
            fit_label = "High Complexity Risk — Simplify Stack for Semester Delivery"
        else:
            fit_label = "Viable Capstone — Add Differentiating Features"

        return {
            "user_category": "final_year_student",
            "role_label": "Final-Year Engineering Student",
            "suitability_verdict": fit_label,
            "summary": (
                f"For a Final-Year Engineering Student: Feasibility is {feas_score}/100 and Originality is {orig_pct}/100 "
                f"(Decision: {decision.recommendation}). Balance capstone novelty with manageable 1-semester integration."
            ),
            "key_insights": [
                f"Technical complexity manageability: {comp_score}/100 across {len(techs)} declared technologies.",
                f"Existing similar GitHub repositories detected: {len(evidence.similar_projects)}.",
                f"Distinct proposal elements identified: {len(novelty.novel_elements)} vs {len(novelty.existing_elements)} overlaps.",
            ],
            "existing_reference_summary": existing_projects,
            "actionable_recommendations": advanced_features,
            "future_scope": [
                "Containerize with reproducible setup scripts and automated API/UI tests for final viva demo.",
                "Add quantitative evaluation benchmarks (accuracy/latency/cost) comparing against baseline repos.",
            ],
            "recommended_tech_adjustments": techs[:5] if len(techs) > 6 else techs,
        }

    def _for_first_year_student(
        self,
        understanding: Dict[str, Any],
        evidence: ResearchEvidence,
        originality: Dict[str, Any],
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        decision: DecisionResult,
    ) -> Dict[str, Any]:
        domain = understanding.get("domain") or evidence.project.domain or "Computer Science"
        techs = list(evidence.project.technologies)
        adv_found = [t for t in techs if t.strip().lower() in _ADVANCED_TECH_KEYWORDS]

        simplified_stack: List[str] = []
        beginner_swaps: List[str] = []
        for t in techs:
            alt = _BEGINNER_TECH_ALTERNATIVES.get(t.strip().lower())
            if alt:
                beginner_swaps.append(f"Instead of {t}: start with {alt}.")
            else:
                simplified_stack.append(t)

        if not simplified_stack:
            simplified_stack = ["Python", "Flask or Streamlit", "SQLite / CSV", "HTML/CSS"]

        plain_explanation = (
            f"In simple terms, this {domain} project takes user/input data, processes it with core logic, and shows "
            f"clear results on screen. For a 1st-year project, focus on understanding variables, functions, clean "
            f"data structures, and building a working prototype before adding advanced AI or distributed frameworks."
        )

        if len(adv_found) >= 2 or len(techs) >= 6:
            fit_label = "Too Complex for 1st Year — Use Simplified Starter Scope"
        elif len(adv_found) == 1:
            fit_label = "Moderate Stretch — Guided Beginner Scope Recommended"
        else:
            fit_label = "Beginner-Friendly & Achievable"

        achievable_features = [
            "Build a clean CLI or simple single-page web form to take input and show output.",
            "Start with a small sample dataset (CSV/JSON) and verify edge-case inputs with basic unit checks.",
            "Document how the algorithm works step-by-step in plain language for your mini-project viva.",
        ]
        if beginner_swaps:
            achievable_features = [*beginner_swaps[:3], *achievable_features[:2]]

        return {
            "user_category": "first_year_student",
            "role_label": "First-Year Engineering Student",
            "suitability_verdict": fit_label,
            "summary": (
                f"For a First-Year Engineering Student: Detected {len(adv_found)} advanced technology item(s) "
                f"({', '.join(adv_found) if adv_found else 'none'}) out of {len(techs)} declared tools. "
                f"Prioritize fundamentals and an achievable MVP."
            ),
            "key_insights": [
                plain_explanation,
                f"Advanced tools requiring extra prerequisites: {', '.join(adv_found) if adv_found else 'None — stack is beginner-friendly'}.",
            ],
            "existing_reference_summary": [
                f"Starter reference: {r.name} ({r.language or 'Python'})"
                for r in evidence.similar_projects[:2]
            ] or ["Start from a minimal Python / Web starter template rather than a large research codebase."],
            "actionable_recommendations": achievable_features,
            "future_scope": [
                f"In later semesters (2nd/3rd year), upgrade the prototype with {', '.join(adv_found[:3]) or 'ML models and cloud hosting'}.",
                "Add user authentication and persistent database storage once core logic works reliably.",
            ],
            "recommended_tech_adjustments": simplified_stack[:5],
        }

    def _try_llm_role_enrichment(
        self,
        *,
        user_category: UserCategory,
        base: Dict[str, Any],
        evidence: ResearchEvidence,
        originality: Dict[str, Any],
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        decision: DecisionResult,
    ) -> Optional[Dict[str, Any]]:
        import json

        prompt = (
            f"You are advising a '{base['role_label']}' on their project '{evidence.project.title}'.\n"
            "Refine ONLY the text fields `summary`, `actionable_recommendations` (3 bullets), and `future_scope` (2 bullets) "
            "using ONLY the verified facts below. Keep all numeric scores unchanged and never invent papers or URLs.\n"
            "Output raw JSON with keys: summary, actionable_recommendations, future_scope.\n\n"
            f"VERIFIED ROLE CONTEXT:\n{json.dumps({'scores': {'originality': round(originality.get('originality_score', 0)*100, 1), 'novelty': novelty.novelty_score, 'feasibility': feasibility.feasibility_score, 'decision': decision.recommendation}, 'insights': base['key_insights'], 'references': base['existing_reference_summary'], 'tech_adjustments': base['recommended_tech_adjustments']}, indent=2)}"
        )
        try:
            raw = llm_service.generate_text(
                prompt,
                temperature=0.25,
                response_mime_type="application/json" if llm_service.active_provider() == "gemini" else None,
            )
            cleaned = raw.strip().strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict) and parsed.get("summary"):
                return {
                    "summary": str(parsed["summary"]),
                    "actionable_recommendations": [
                        str(x) for x in (parsed.get("actionable_recommendations") or base["actionable_recommendations"])
                    ],
                    "future_scope": [
                        str(x) for x in (parsed.get("future_scope") or base["future_scope"])
                    ],
                }
        except Exception as exc:
            logger.debug("LLM role enrichment skipped, using deterministic role recommendations: %s", exc)
        return None


role_recommendation_service = RoleRecommendationService()

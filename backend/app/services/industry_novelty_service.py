"""Industry Project Novelty Enhancement Service.

Analyzes industry-sponsored / industry-oriented proposals using verified
Member 1 retrieval evidence and Member 2 novelty/feasibility results to:
1. Identify what already exists in industry (from retrieved papers, repos, overlaps).
2. Surface limitations in the current solution and problem context.
3. Highlight missing capabilities relative to stated industry requirements.
4. Recommend domain-specific innovative features (never claiming novelty without
   checking retrieved evidence first).
5. Map supporting technologies, impact, evidence-backed novelty justification,
   and implementation feasibility/complexity.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from app.models import (
    DecisionResult,
    FeatureComparison,
    FeasibilityResult,
    NoveltyResult,
    ResearchEvidence,
)
from app.services.llm_service import llm_service

logger = logging.getLogger(__name__)


# Domain-aware capability patterns: each entry is checked against retrieved
# evidence so already-overlapping capabilities are NOT mislabeled as new.
_DOMAIN_INNOVATION_CATALOG: Dict[str, List[Dict[str, Any]]] = {
    "healthcare": [
        {
            "keyword_hints": ["explainable", "shap", "grad-cam", "interpretability"],
            "feature": "Clinician-Facing Explainable Decision Support (XAI Overlay)",
            "impact": "Turns black-box predictions into traceable clinical indicators aligned with medical audit workflows.",
            "technologies": ["SHAP", "Grad-CAM", "HL7 FHIR"],
            "complexity": "Medium",
        },
        {
            "keyword_hints": ["fhir", "hl7", "interoperability", "ehr"],
            "feature": "HL7 FHIR-Compliant Clinical Interoperability & Consent Audit Trail",
            "impact": "Bridges isolated hospital data silos with standardized schema validation and role-scoped access logging.",
            "technologies": ["HL7 FHIR", "OAuth2 / SMART on FHIR", "PostgreSQL Audit Log"],
            "complexity": "Medium-High",
        },
        {
            "keyword_hints": ["federated", "differential privacy", "hipaa", "privacy"],
            "feature": "Privacy-Preserving Telemetry / De-Identification Pipeline",
            "impact": "Protects sensitive PHI/PII before analytics or model inference while reducing compliance risk.",
            "technologies": ["Presidio PII Redaction", "AES-256 Field Encryption", "RBAC"],
            "complexity": "Medium",
        },
        {
            "keyword_hints": ["triage", "alert", "drift", "monitoring"],
            "feature": "Automated Clinical Triage Escalation & Data Drift Monitor",
            "impact": "Flags low-confidence cases for mandatory human-in-the-loop physician review instead of silent failure.",
            "technologies": ["Confidence Calibration", "FastAPI Webhooks", "Evidently / PSI Drift Check"],
            "complexity": "Low-Medium",
        },
    ],
    "fintech": [
        {
            "keyword_hints": ["drift", "real-time", "streaming", "fraud"],
            "feature": "Real-Time Concept Drift & Adaptive Threshold Engine",
            "impact": "Reduces false positives on shifting transaction patterns without requiring full offline retraining.",
            "technologies": ["River / Online Calibration", "Redis Feature Cache", "Kafka / Async Queue"],
            "complexity": "Medium-High",
        },
        {
            "keyword_hints": ["explainable", "reason code", "compliance", "audit"],
            "feature": "Regulatory Reason-Code Generator & Immutable Decision Ledger",
            "impact": "Produces human-readable adverse-action or risk explanations required by financial compliance audits.",
            "technologies": ["SHAP Reason Codes", "Signed Audit Trail", "Rule-Engine Guardrails"],
            "complexity": "Medium",
        },
        {
            "keyword_hints": ["graph", "ring", "collusion", "network"],
            "feature": "Entity-Linkage Graph Anomaly Layer",
            "impact": "Detects coordinated multi-account fraud rings missed by isolated row-level classifiers.",
            "technologies": ["NetworkX / Graph Features", "PostgreSQL Recursive CTE", "FastAPI"],
            "complexity": "Medium",
        },
    ],
    "agriculture": [
        {
            "keyword_hints": ["edge", "offline", "tinyml", "mobile"],
            "feature": "Offline-Capable Edge Inference & Low-Bandwidth Sync",
            "impact": "Enables field operation in rural low-connectivity zones with delayed cloud synchronization.",
            "technologies": ["ONNX Runtime / TFLite", "SQLite Sync Queue", "REST Batch Sync"],
            "complexity": "Medium",
        },
        {
            "keyword_hints": ["weather", "soil", "multimodal", "sensor"],
            "feature": "Multi-Modal Sensor + Regional Weather Fusion Pipeline",
            "impact": "Combines imagery or telemetry with localized moisture/weather context to cut false crop alerts.",
            "technologies": ["Open-Meteo API", "Time-Series Feature Fusion", "FastAPI"],
            "complexity": "Low-Medium",
        },
        {
            "keyword_hints": ["advisory", "multilingual", "sms", "local"],
            "feature": "Actionable Vernacular Advisory & Dosage Calculator",
            "impact": "Translates model outputs into concrete, bounded field actions rather than raw probability scores.",
            "technologies": ["Template Localization", "Rule-Validated Advisory", "SMS / WhatsApp Webhook"],
            "complexity": "Low",
        },
    ],
    "cybersecurity": [
        {
            "keyword_hints": ["zero-day", "unsupervised", "anomaly", "mitre"],
            "feature": "MITRE ATT&CK Mapped Anomaly Triage & Playbook Trigger",
            "impact": "Maps raw alerts to standardized tactic IDs and prioritizes SOC response steps.",
            "technologies": ["STIX/TAXII Mapping", "Isolation Forest / Autoencoder", "SOC Webhook"],
            "complexity": "Medium",
        },
        {
            "keyword_hints": ["false positive", "correlation", "siem", "dedup"],
            "feature": "Alert Correlation & False-Positive Suppression Window",
            "impact": "Groups repetitive noisy events into single actionable incidents to reduce analyst fatigue.",
            "technologies": ["Sliding-Window Deduplication", "Severity Scoring", "PostgreSQL"],
            "complexity": "Low-Medium",
        },
        {
            "keyword_hints": ["sandbox", "quarantine", "explainable", "forensic"],
            "feature": "Automated Evidence Snapshot & Reversible Containment Hook",
            "impact": "Captures forensic context before optional operator-approved containment.",
            "technologies": ["JSON Forensic Bundle", "HMAC Log Signing", "Role-Gated Actions"],
            "complexity": "Medium",
        },
    ],
    "education": [
        {
            "keyword_hints": ["adaptive", "mastery", "rubric", "feedback"],
            "feature": "Rubric-Grounded Formative Feedback & Mastery Tracing",
            "impact": "Pinpoints exact concept gaps and gives step-by-step hints instead of opaque pass/fail scores.",
            "technologies": ["Knowledge Tracing / IRT", "Structured Rubric Engine", "React Analytics"],
            "complexity": "Medium",
        },
        {
            "keyword_hints": ["plagiarism", "citation", "integrity", "grounding"],
            "feature": "Citation & Evidence Verification Guardrail",
            "impact": "Checks claims against retrieved course sources to prevent ungrounded grading or hallucinated feedback.",
            "technologies": ["SBERT Semantic Retrieval", "Citation Matcher", "Audit Log"],
            "complexity": "Low-Medium",
        },
    ],
    "manufacturing": [
        {
            "keyword_hints": ["predictive maintenance", "rul", "vibration", "iot"],
            "feature": "Remaining Useful Life (RUL) Confidence Band & Maintenance Scheduler",
            "impact": "Converts sensor anomalies into scheduled maintenance windows before unplanned line stoppage.",
            "technologies": ["Time-Series Degradation Model", "MQTT / OPC-UA Adapter", "Alert SLA"],
            "complexity": "Medium-High",
        },
        {
            "keyword_hints": ["digital twin", "root cause", "bottleneck", "oee"],
            "feature": "OEE Bottleneck Attribution & Root-Cause Tagging",
            "impact": "Links defect spikes directly to shift, machine station, or batch parameters.",
            "technologies": ["PostgreSQL Time-Series", "Control-Chart SPC", "Dashboard KPIs"],
            "complexity": "Low-Medium",
        },
    ],
    "ecommerce": [
        {
            "keyword_hints": ["cold start", "hybrid", "session", "conversion"],
            "feature": "Hybrid Session-Aware Cold-Start Reranker",
            "impact": "Improves relevance for new users/SKUs using attribute semantics alongside click history.",
            "technologies": ["SBERT Item Embeddings", "pgvector Top-K", "Business-Rule Reranker"],
            "complexity": "Medium",
        },
        {
            "keyword_hints": ["explainable", "return", "demand", "inventory"],
            "feature": "Margin- & Inventory-Aware Recommendation Constraint Layer",
            "impact": "Suppresses out-of-stock or high-return recommendations before serving to shoppers.",
            "technologies": ["Inventory Filter Hook", "Margin Weights", "FastAPI Cache"],
            "complexity": "Low-Medium",
        },
    ],
}

_GENERAL_ENTERPRISE_INNOVATIONS: List[Dict[str, Any]] = [
    {
        "keyword_hints": ["observability", "drift", "sla", "telemetry"],
        "feature": "Production Telemetry, Confidence Gate & Human-in-the-Loop Escalation",
        "impact": "Routes uncertain or policy-sensitive cases to operator review with full latency/error observability.",
        "technologies": ["Confidence Thresholds", "Structured Audit Log", "Prometheus / Health Endpoint"],
        "complexity": "Low-Medium",
    },
    {
        "keyword_hints": ["rbac", "audit", "compliance", "security"],
        "feature": "Role-Based Access Control (RBAC) & Tamper-Evident Audit Trail",
        "impact": "Meets enterprise governance expectations by logging who approved or overrode each automated output.",
        "technologies": ["JWT / RBAC Middleware", "PostgreSQL Audit Table", "Exportable Compliance Report"],
        "complexity": "Low-Medium",
    },
    {
        "keyword_hints": ["benchmark", "regression", "ablation", "evaluation"],
        "feature": "Automated Regression Benchmark & Baseline Comparison Harness",
        "impact": "Proves measurable KPI gain over the incumbent industry process using repeatable evaluation metrics.",
        "technologies": ["Pytest / Benchmark Runner", "Latency & Accuracy Metrics", "CI Validation"],
        "complexity": "Low",
    },
]


def _match_domain_str(text: str) -> str:
    combined = text.lower()
    if any(k in combined for k in ("health", "medic", "clinic", "hospital", "ehr", "pharma", "bio")):
        return "healthcare"
    if any(k in combined for k in ("fin", "bank", "pay", "fraud", "credit", "insur", "trading")):
        return "fintech"
    if any(k in combined for k in ("agri", "farm", "crop", "soil", "plant", "food")):
        return "agriculture"
    if any(k in combined for k in ("cyber", "secur", "threat", "soc", "intrusion", "malware")):
        return "cybersecurity"
    if any(k in combined for k in ("edu", "learn", "student", "teach", "lms", "exam")):
        return "education"
    if any(k in combined for k in ("manufact", "factory", "industrial", "iot", "supply", "logistics")):
        return "manufacturing"
    if any(k in combined for k in ("ecom", "retail", "shop", "marketplace", "recommendation")):
        return "ecommerce"
    return "general"


def _normalize_domain_key(industry_domain: str, project_domain: str) -> str:
    explicit = _match_domain_str(industry_domain or "")
    if explicit != "general":
        return explicit
    return _match_domain_str(project_domain or "")


class IndustryNoveltyService:
    """Produces evidence-grounded industry novelty enhancement reports."""

    def analyze(
        self,
        *,
        industry_domain: str,
        current_solution: str,
        industry_requirements: str,
        current_technologies: List[str],
        understanding: Dict[str, Any],
        evidence: ResearchEvidence,
        originality: Dict[str, Any],
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        feature_comparisons: List[FeatureComparison],
        decision: DecisionResult,
    ) -> Dict[str, Any]:
        domain_key = _normalize_domain_key(industry_domain, evidence.project.domain)
        orig_pct = round(float(originality.get("originality_score", 0.0)) * 100, 1)
        feas_score = feasibility.feasibility_score if feasibility.feasibility_score is not None else 0.0

        # 1. Existing in industry — strictly from actual retrieval + stated current solution
        existing_in_industry: List[str] = []
        if current_solution.strip():
            existing_in_industry.append(f"Stated incumbent solution: {current_solution.strip()}")
        for paper in evidence.similar_papers[:4]:
            sim_txt = f"{round(paper.similarity_score * 100, 1)}%" if paper.similarity_score is not None else "N/A"
            existing_in_industry.append(
                f"Published research ({paper.year or 'N/A'}, sim {sim_txt}): {paper.title}"
            )
        for repo in evidence.similar_projects[:3]:
            existing_in_industry.append(
                f"Open-source / industry tool: {repo.name} ({repo.language or 'Multi-lang'}, {repo.stars or 0} stars)"
            )
        if evidence.common_technologies or evidence.common_methods:
            overlap_items = [*evidence.common_technologies[:5], *evidence.common_methods[:4]]
            existing_in_industry.append(
                f"Already widespread across retrieved work: {', '.join(overlap_items)}."
            )
        if not existing_in_industry:
            existing_in_industry.append(
                "No closely matching papers or repositories were retrieved from Semantic Scholar, OpenAlex, or GitHub."
            )

        existing_features = list(dict.fromkeys([
            *novelty.existing_elements[:8],
            *[f"Shared technology: {t}" for t in evidence.common_technologies[:5]],
            *[f"Shared methodology: {m}" for m in evidence.common_methods[:4]],
        ]))

        # 2. Limitations of current solutions
        current_limitations = self._extract_limitations(
            current_solution=current_solution,
            problem_statement=str(understanding.get("problem") or evidence.project.description),
            industry_domain=industry_domain or domain_key,
            orig_pct=orig_pct,
            common_techs=evidence.common_technologies,
            novelty=novelty,
        )

        # 3. Missing capabilities relative to requirements & comparison gaps
        missing_capabilities = self._extract_missing_capabilities(
            industry_requirements=industry_requirements,
            feature_comparisons=feature_comparisons,
            current_solution=current_solution,
            domain_key=domain_key,
            evidence=evidence,
        )

        # 4. Domain-specific innovative features filtered against retrieved evidence
        proposal_blob = " ".join([
            evidence.project.title,
            evidence.project.description,
            current_solution,
            industry_requirements,
            " ".join(current_technologies),
            " ".join(evidence.common_technologies),
            " ".join(evidence.common_methods),
            " ".join(p.title for p in evidence.similar_papers[:5]),
        ]).lower()

        catalog = _DOMAIN_INNOVATION_CATALOG.get(domain_key, []) + _GENERAL_ENTERPRISE_INNOVATIONS
        proposed_innovations: List[Dict[str, Any]] = []
        for item in catalog:
            hints = item["keyword_hints"]
            already_covered = any(re.search(rf"\b{re.escape(h)}\b", proposal_blob) for h in hints)
            if already_covered:
                # Explicitly surface as extension/differentiation rather than falsely calling it unaddressed
                proposed_innovations.append({
                    "feature": f"Differentiated Enhancement: {item['feature']}",
                    "improvement_impact": item["impact"],
                    "supporting_technologies": item["technologies"],
                    "novelty_justification": (
                        f"Related keywords appear in existing context/evidence ({', '.join(hints[:2])}); "
                        f"meaningful novelty requires measurable operational validation beyond standard baselines."
                    ),
                    "evidence_basis": (
                        f"Cross-checked against {len(evidence.similar_papers)} papers and "
                        f"{len(evidence.similar_projects)} repositories (Originality {orig_pct}%)."
                    ),
                    "feasibility_complexity": item["complexity"],
                })
            else:
                proposed_innovations.append({
                    "feature": item["feature"],
                    "improvement_impact": item["impact"],
                    "supporting_technologies": item["technologies"],
                    "novelty_justification": (
                        f"None of '{', '.join(hints[:3])}' appeared prominently in retrieved overlapping papers or "
                        f"incumbent solution description for {industry_domain or domain_key}, offering a concrete differentiation path."
                    ),
                    "evidence_basis": (
                        f"Verified absent from top {len(evidence.common_technologies)} overlapping technologies and "
                        f"{len(evidence.similar_papers)} retrieved research works."
                    ),
                    "feasibility_complexity": item["complexity"],
                })
            if len(proposed_innovations) >= 4:
                break

        supporting_technologies = list(dict.fromkeys([
            tech
            for item in proposed_innovations
            for tech in item["supporting_technologies"]
        ]))

        how_additions_improve = [
            f"{item['feature']}: {item['improvement_impact']}"
            for item in proposed_innovations
        ]

        novelty_justification = (
            f"Base proposal originality is {orig_pct}/100 and deterministic novelty score is {novelty.novelty_score}/100 "
            f"against {len(evidence.similar_papers)} retrieved papers and {len(evidence.similar_projects)} repositories. "
            f"Rather than repeating generic overlapping components ({', '.join(evidence.common_technologies[:4]) or 'standard stack'}), "
            f"the proposed {domain_key}-specific additions directly address verified gaps in the incumbent workflow "
            f"and stated industry requirements."
        )

        # Complexity & feasibility evaluation
        complexity_crit = next((c for c in feasibility.criteria if c.name == "Technical complexity"), None)
        comp_score = complexity_crit.score if complexity_crit and complexity_crit.score is not None else 50.0
        total_stack_size = len(set([*current_technologies, *evidence.project.technologies]))
        feasibility_summary = (
            f"Deterministic Feasibility: {feas_score}/100 (Technical complexity score: {comp_score}/100 across "
            f"{total_stack_size} declared technologies; Pipeline recommendation: {decision.recommendation}). "
            f"{'Adopt 1–2 medium/low-complexity innovations first in a phased rollout.' if feas_score < 60 or total_stack_size >= 6 else 'Stack capacity supports adding 2–3 targeted industry innovations cleanly.'}"
        )

        result: Dict[str, Any] = {
            "industry_domain": industry_domain or domain_key.title(),
            "detected_domain_category": domain_key,
            "existing_in_industry": existing_in_industry,
            "existing_features": existing_features,
            "current_limitations": current_limitations,
            "missing_capabilities": missing_capabilities,
            "proposed_innovative_features": proposed_innovations,
            "how_additions_improve_project": how_additions_improve,
            "supporting_technologies": supporting_technologies,
            "evidence_supporting_novelty": [
                novelty_justification,
                f"Computed Novelty Elements ({len(novelty.novel_elements)}): {', '.join(novelty.novel_elements[:4]) or 'None unchallenged yet'}",
                f"Verified Overlaps ({len(novelty.existing_elements)}): {', '.join(novelty.existing_elements[:4]) or 'Minimal direct overlap'}",
            ],
            "novelty_justification": novelty_justification,
            "technical_feasibility_summary": feasibility_summary,
            "feasibility_breakdown": {
                "overall_feasibility_score": feas_score,
                "originality_score": orig_pct,
                "novelty_score": novelty.novelty_score,
                "decision": decision.recommendation,
                "declared_technology_count": total_stack_size,
            },
            "generation_mode": "deterministic",
        }

        if llm_service.is_configured():
            enriched = self._try_llm_industry_enrichment(
                result=result,
                title=evidence.project.title,
                current_solution=current_solution,
                industry_requirements=industry_requirements,
                evidence=evidence,
            )
            if enriched:
                result.update(enriched)
                result["generation_mode"] = "llm"

        return result

    def _extract_limitations(
        self,
        *,
        current_solution: str,
        problem_statement: str,
        industry_domain: str,
        orig_pct: float,
        common_techs: List[str],
        novelty: NoveltyResult,
    ) -> List[str]:
        limitations: List[str] = []
        if current_solution.strip():
            limitations.append(
                f"Incumbent workflow ('{current_solution.strip()[:140]}') lacks automated differentiation beyond standard {industry_domain} tooling."
            )
        else:
            limitations.append(
                f"No detailed baseline system architecture was supplied for the current {industry_domain} process, creating integration benchmark risk."
            )
        if problem_statement.strip():
            limitations.append(f"Primary operational pain point cited: {problem_statement.strip()[:180]}")
        if common_techs:
            limitations.append(
                f"High market commoditization risk around overlapping stack ({', '.join(common_techs[:5])}); "
                f"using these alone yields low originality ({orig_pct}/100)."
            )
        if novelty.existing_elements:
            limitations.append(
                f"{len(novelty.existing_elements)} core element(s) directly overlap with published academic/open-source work."
            )
        return limitations

    def _extract_missing_capabilities(
        self,
        *,
        industry_requirements: str,
        feature_comparisons: List[FeatureComparison],
        current_solution: str,
        domain_key: str,
        evidence: ResearchEvidence,
    ) -> List[str]:
        missing: List[str] = []
        if industry_requirements.strip():
            req_parts = [p.strip() for p in re.split(r"[.;,\n]+", industry_requirements) if len(p.strip()) > 6]
            sol_lower = current_solution.lower()
            for req in req_parts[:4]:
                tokens = [t for t in req.lower().split() if len(t) > 4]
                if not sol_lower or not any(tok in sol_lower for tok in tokens):
                    missing.append(f"Requirement not visibly satisfied by current solution: {req}")
        else:
            missing.append(
                f"Explicit SLA, regulatory compliance, and deployment constraints for {domain_key} were not quantified."
            )

        unavailable_cats = [
            fc.feature for fc in feature_comparisons
            if fc.is_novel is None and "Unavailable" in (fc.difference or "")
        ]
        if unavailable_cats:
            missing.append(
                f"Verification gap in retrieved evidence for category/categories: {', '.join(dict.fromkeys(unavailable_cats))}."
            )
        if not evidence.similar_projects:
            missing.append("No reference open-source production implementation verified in GitHub retrieval.")
        return missing

    def _try_llm_industry_enrichment(
        self,
        *,
        result: Dict[str, Any],
        title: str,
        current_solution: str,
        industry_requirements: str,
        evidence: ResearchEvidence,
    ) -> Optional[Dict[str, Any]]:
        prompt = (
            f"You are an Industry R&D Reviewer advising on '{title}' in domain '{result['industry_domain']}'.\n"
            "Refine ONLY `current_limitations` (3 bullets), `missing_capabilities` (3 bullets), and "
            "`novelty_justification` (1 concise paragraph) strictly using the VERIFIED EVIDENCE below.\n"
            "RULES: Never invent papers, repos, DOIs, or change numeric scores. Keep every claim tied to retrieved papers/repos or stated industry constraints.\n"
            "Return valid JSON with keys: current_limitations, missing_capabilities, novelty_justification.\n\n"
            f"VERIFIED EVIDENCE:\n{json.dumps({'current_solution': current_solution, 'industry_requirements': industry_requirements, 'scores': result['feasibility_breakdown'], 'existing_in_industry': result['existing_in_industry'][:5], 'proposed_features': [f['feature'] for f in result['proposed_innovative_features']], 'common_technologies': evidence.common_technologies[:6]}, indent=2)}"
        )
        try:
            raw = llm_service.generate_text(
                prompt,
                temperature=0.2,
                response_mime_type="application/json" if llm_service.active_provider() == "gemini" else None,
            )
            cleaned = raw.strip().strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict) and parsed.get("novelty_justification"):
                return {
                    "current_limitations": [
                        str(x) for x in (parsed.get("current_limitations") or result["current_limitations"])
                    ],
                    "missing_capabilities": [
                        str(x) for x in (parsed.get("missing_capabilities") or result["missing_capabilities"])
                    ],
                    "novelty_justification": str(parsed["novelty_justification"]),
                }
        except Exception as exc:
            logger.debug("LLM industry enrichment skipped, using deterministic output: %s", exc)
        return None


industry_novelty_service = IndustryNoveltyService()

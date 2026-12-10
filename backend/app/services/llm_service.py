"""Configurable External LLM Service (Gemini / OpenAI) with Retries & Safe Fallback.

Strict Grounding Rule:
- The LLM is strictly limited to explaining, summarizing, and suggesting
  improvements based ONLY on deterministic system evidence and scores.
- It NEVER computes or alters SBERT similarity, originality, novelty,
  feasibility scores, or final decision thresholds.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

import httpx

from app.config import settings
from app.models import (
    DecisionResult,
    FeasibilityResult,
    NoveltyResult,
    ResearchEvidence,
    RoadmapResult,
)

logger = logging.getLogger(__name__)


class LLMService:
    """Provider-agnostic REST client for Google Gemini and OpenAI-compatible APIs."""

    def __init__(self) -> None:
        self._last_error: Optional[str] = None
        self._last_mode: str = "fallback"

    def active_provider(self) -> str:
        provider = (settings.LLM_PROVIDER or "none").strip().lower()
        if provider == "gemini" and settings.GEMINI_API_KEY:
            return "gemini"
        if provider == "openai" and settings.OPENAI_API_KEY:
            return "openai"
        if settings.GEMINI_API_KEY:
            return "gemini"
        if settings.OPENAI_API_KEY:
            return "openai"
        return "none"

    def active_model(self) -> str:
        provider = self.active_provider()
        if provider != "none" and settings.LLM_MODEL:
            return settings.LLM_MODEL
        if provider == "gemini":
            return settings.GEMINI_MODEL
        if provider == "openai":
            return settings.OPENAI_MODEL
        return "deterministic-fallback"

    def is_configured(self) -> bool:
        return self.active_provider() != "none"

    def get_status(self) -> Dict[str, Any]:
        provider = self.active_provider()
        return {
            "configured": provider != "none",
            "requested_provider": settings.LLM_PROVIDER,
            "provider": provider,
            "model": self.active_model(),
            "mode": "llm" if provider != "none" and self._last_error is None else "fallback",
            "last_error": self._last_error,
        }

    def generate_text(
        self,
        prompt: str,
        temperature: float = 0.2,
        response_mime_type: Optional[str] = None,
    ) -> str:
        """Send a prompt to the configured LLM with timeout and retries.

        Raises RuntimeError if no provider is configured or all retries fail.
        """
        provider = self.active_provider()
        if provider == "none":
            self._last_error = "No external LLM API key configured (GEMINI_API_KEY / OPENAI_API_KEY)."
            raise RuntimeError(self._last_error)

        retries = max(0, int(settings.LLM_MAX_RETRIES))
        timeout = float(
            settings.LLM_TIMEOUT if settings.LLM_TIMEOUT is not None else settings.LLM_TIMEOUT_SECONDS
        )
        last_exc: Optional[Exception] = None

        for attempt in range(retries + 1):
            try:
                if provider == "gemini":
                    text = self._call_gemini(
                        prompt,
                        temperature=temperature,
                        timeout=timeout,
                        response_mime_type=response_mime_type,
                    )
                else:
                    text = self._call_openai(prompt, temperature=temperature, timeout=timeout)
                self._last_error = None
                self._last_mode = "llm"
                return text
            except PermissionError as auth_exc:
                last_exc = auth_exc
                break
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "LLM (%s) attempt %d/%d failed: %s",
                    provider,
                    attempt + 1,
                    retries + 1,
                    exc,
                )
                if attempt < retries:
                    time.sleep(min(1.5 * (attempt + 1), 4.0))

        self._last_error = str(last_exc) if last_exc else "Unknown LLM error"
        self._last_mode = "fallback"
        raise RuntimeError(self._last_error)

    def _call_gemini(
        self,
        prompt: str,
        *,
        temperature: float,
        timeout: float,
        response_mime_type: Optional[str] = None,
    ) -> str:
        model = self.active_model()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": str(settings.GEMINI_API_KEY),
            "Content-Type": "application/json",
        }
        gen_cfg: Dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": 2048,
        }
        if response_mime_type:
            gen_cfg["responseMimeType"] = response_mime_type

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in (401, 403):
                raise PermissionError(f"Gemini authentication failed (HTTP {resp.status_code}).")
            if resp.status_code == 429:
                raise RuntimeError("Gemini API rate limit exceeded (HTTP 429).")
            if resp.status_code >= 400:
                raise RuntimeError(f"Gemini API error HTTP {resp.status_code}: {resp.text[:250]}")
            data = resp.json()

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini API returned no candidates.")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(
            p.get("text", "") for p in parts if not p.get("thought")
        ).strip()
        if not text:
            text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise RuntimeError("Gemini API returned empty text.")
        return text

    def _call_openai(self, prompt: str, *, temperature: float, timeout: float) -> str:
        base_url = (settings.OPENAI_BASE_URL or "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.active_model(),
            "temperature": temperature,
            "max_tokens": 2048,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an evidence-grounded academic project reviewer. "
                        "Use ONLY the supplied evidence and deterministic scores. "
                        "Never invent papers, repositories, DOIs, URLs, or alter numeric scores."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in (401, 403):
                raise PermissionError(f"OpenAI authentication failed (HTTP {resp.status_code}).")
            if resp.status_code == 429:
                raise RuntimeError("OpenAI API rate limit exceeded (HTTP 429).")
            if resp.status_code >= 400:
                raise RuntimeError(f"OpenAI API error HTTP {resp.status_code}: {resp.text[:250]}")
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("OpenAI API returned no choices.")
        text = ((choices[0].get("message") or {}).get("content") or "").strip()
        if not text:
            raise RuntimeError("OpenAI API returned empty text.")
        return text

    def generate_structured_explanations(
        self,
        evidence: ResearchEvidence,
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        decision: DecisionResult,
        roadmap: RoadmapResult,
    ) -> Dict[str, Any]:
        """Generate grounded, paper-distinct explanations with safe fallback."""
        facts = self._build_evidence_facts(evidence, novelty, feasibility, decision, roadmap)

        if not self.is_configured():
            return self._deterministic_explanations(
                evidence, novelty, feasibility, decision, roadmap,
                reason="No external LLM API key configured; using deterministic evidence-grounded explanations.",
            )

        prompt = (
            "Analyze the following verified academic project validation data and return a valid JSON object "
            "with EXACTLY these keys:\n"
            '- "similarity_summary": string explaining overall SBERT semantic similarity across the retrieved papers and repos (cite top matching title and score).\n'
            '- "paper_summaries": list of strings, ONE entry per paper in `similar_papers` (in the same order). For EACH paper, explicitly explain: (a) its specific contribution/findings from its abstract/title/venue, (b) its exact similarity_score and overlap_level/shared_keywords, and (c) how it differs from the student\'s proposed project. NEVER repeat the same generic wording across different papers.\n'
            '- "methodology_overlap_explanation": string explaining specific shared objectives, methods, and technologies.\n'
            '- "novelty_explanation": string explaining the deterministic novelty score without modifying it.\n'
            '- "feasibility_explanation": string explaining assessed vs unknown feasibility criteria.\n'
            '- "improvement_suggestions": list of 3 concrete, proposal-specific academic improvements grounded in the retrieved gaps.\n'
            '- "decision_explanation": string explaining the final recommendation and exact scores.\n'
            '- "roadmap_guidance": string summarizing a readable execution path across the 6 phases.\n\n'
            "STRICT RULES:\n"
            "1. Do NOT invent papers, authors, repositories, URLs, DOIs, or abstracts.\n"
            "2. Do NOT modify any numeric score or recommendation.\n"
            "3. If a paper has no abstract, clearly state its abstract is unavailable and analyze its title, venue, year, similarity score, and shared keywords/concepts instead.\n"
            "4. Output ONLY raw JSON (no markdown code fences).\n\n"
            f"VERIFIED SYSTEM DATA:\n{json.dumps(facts, indent=2)}"
        )

        try:
            raw = self.generate_text(
                prompt,
                temperature=0.3,
                response_mime_type="application/json" if self.active_provider() == "gemini" else None,
            )
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`")
                if cleaned.lower().startswith("json"):
                    cleaned = cleaned[4:].strip()
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict):
                raise ValueError("LLM response JSON is not an object")

            return {
                "mode": "llm",
                "provider": self.active_provider(),
                "model": self.active_model(),
                "error": None,
                "similarity_summary": str(parsed.get("similarity_summary", "")),
                "paper_summaries": [str(item) for item in (parsed.get("paper_summaries") or [])],
                "methodology_overlap_explanation": str(parsed.get("methodology_overlap_explanation", "")),
                "novelty_explanation": str(parsed.get("novelty_explanation", "")),
                "feasibility_explanation": str(parsed.get("feasibility_explanation", "")),
                "improvement_suggestions": [str(item) for item in (parsed.get("improvement_suggestions") or [])],
                "decision_explanation": str(parsed.get("decision_explanation", "")),
                "roadmap_guidance": str(parsed.get("roadmap_guidance", "")),
            }
        except Exception as exc:
            self._last_error = str(exc)
            return self._deterministic_explanations(
                evidence, novelty, feasibility, decision, roadmap,
                reason=f"External LLM unavailable ({exc}); deterministic evidence-grounded fallback applied.",
            )

    @staticmethod
    def _build_evidence_facts(
        evidence: ResearchEvidence,
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        decision: DecisionResult,
        roadmap: RoadmapResult,
    ) -> Dict[str, Any]:
        return {
            "project": {
                "title": evidence.project.title,
                "description": evidence.project.description[:500],
                "domain": evidence.project.domain,
                "objectives": evidence.project.objectives,
                "technologies": evidence.project.technologies,
            },
            "scores_immutable": {
                "originality_score": decision.originality_score,
                "novelty_score": novelty.novelty_score,
                "feasibility_score": feasibility.feasibility_score,
                "overall_score": decision.overall_score,
                "recommendation": decision.recommendation,
            },
            "similar_papers": [
                {
                    "title": p.title,
                    "authors": p.authors[:3],
                    "year": p.year,
                    "venue": p.venue or "Unspecified venue",
                    "doi": p.doi,
                    "similarity_score": p.similarity_score,
                    "overlap_level": p.overlap_level,
                    "overlap_score": p.overlap_score,
                    "shared_keywords": p.shared_keywords[:6],
                    "shared_concepts": p.shared_concepts[:6],
                    "shared_methodology": p.shared_methodology[:4],
                    "abstract": (p.abstract or "")[:700] or "Unavailable",
                }
                for p in evidence.similar_papers[:5]
            ],
            "similar_projects": [
                {
                    "name": r.name,
                    "stars": r.stars,
                    "language": r.language,
                    "similarity_score": r.similarity_score,
                    "description": (r.description or "")[:250] or "Unavailable",
                }
                for r in evidence.similar_projects[:5]
            ],
            "common_elements": {
                "objectives": evidence.common_objectives,
                "methods": evidence.common_methods,
                "technologies": evidence.common_technologies,
            },
            "feasibility_criteria": [
                {"name": c.name, "status": c.status, "score": c.score, "reason": c.reason}
                for c in feasibility.criteria
            ],
            "roadmap_phases": [p.phase for p in roadmap.phases],
        }

    @staticmethod
    def _deterministic_explanations(
        evidence: ResearchEvidence,
        novelty: NoveltyResult,
        feasibility: FeasibilityResult,
        decision: DecisionResult,
        roadmap: RoadmapResult,
        reason: str,
    ) -> Dict[str, Any]:
        top_papers = evidence.similar_papers[:5]
        paper_summaries: List[str] = []
        for idx, p in enumerate(top_papers, start=1):
            sim_str = f"{round(p.similarity_score * 100)}%" if p.similarity_score is not None else "N/A"
            meta_parts = [part for part in (str(p.year) if p.year else None, p.venue) if part]
            meta_label = f" ({', '.join(meta_parts)})" if meta_parts else ""
            shared_terms = list(dict.fromkeys([*(p.shared_keywords or []), *(p.shared_concepts or [])]))
            overlap_note = (
                f"Overlap: {p.overlap_level or 'Assessed'} ({', '.join(shared_terms[:4])})."
                if shared_terms
                else f"Overlap level: {p.overlap_level or 'Unmatched in keyword index'}."
            )
            if p.abstract:
                # Pick first 2 sentences / up to 220 chars so each paper shows its own focus
                abstract_excerpt = p.abstract.strip().replace("\n", " ")[:220]
                if len(p.abstract.strip()) > 220:
                    abstract_excerpt += "..."
                paper_summaries.append(
                    f"[{idx}] {p.title}{meta_label} [Similarity: {sim_str}] — {abstract_excerpt} {overlap_note}"
                )
            else:
                paper_summaries.append(
                    f"[{idx}] {p.title}{meta_label} [Similarity: {sim_str}] — Title-level match (abstract not supplied by source API). {overlap_note}"
                )

        if not paper_summaries:
            paper_summaries = ["No similar academic papers were supplied in retrieval evidence."]

        suggestions: List[str] = []
        if decision.originality_score is not None and decision.originality_score < 60:
            suggestions.append(
                "Clearly articulate a unique technical contribution or dataset/architecture improvement over top matching literature."
            )
        if novelty.novelty_score < 60:
            suggestions.append(
                "Differentiate core objectives and methodology from common methods identified in prior works."
            )
        unknown_names = [c.name for c in feasibility.criteria if c.status == "unknown"]
        if unknown_names:
            suggestions.append(
                f"Document missing feasibility prerequisites before execution: {', '.join(unknown_names[:3])}."
            )
        if not suggestions:
            suggestions.append("Proceed with empirical benchmarking and ablation testing against baseline prior work.")

        return {
            "mode": "fallback",
            "provider": "none",
            "model": "deterministic-fallback",
            "error": reason,
            "similarity_summary": (
                f"Analyzed {len(evidence.similar_papers)} retrieved paper(s) and "
                f"{len(evidence.similar_projects)} open-source repository/repositories using 384-dim SBERT cosine similarity."
            ),
            "paper_summaries": paper_summaries,
            "methodology_overlap_explanation": (
                f"Shared technologies: {', '.join(evidence.common_technologies) or 'None detected'}. "
                f"Shared methods/concepts: {', '.join(evidence.common_methods) or 'None detected'}."
            ),
            "novelty_explanation": novelty.explanation,
            "feasibility_explanation": " ".join(feasibility.explanation),
            "improvement_suggestions": suggestions,
            "decision_explanation": " ".join(decision.reasons),
            "roadmap_guidance": (
                f"Follow the {len(roadmap.phases)}-phase dependency-ordered execution plan starting with scope confirmation "
                f"and resolving unknown prerequisites before core development."
            ),
        }


llm_service = LLMService()

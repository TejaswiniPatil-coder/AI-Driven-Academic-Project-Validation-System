import React, { useState, useEffect } from "react";
import {
  checkBackendHealth,
  submitProject,
  understandProject,
  generateProjectEmbedding,
  runFullAnalysis,
  fetchEvidencePackage,
  fetchAnalysisHistory,
  fetchSavedAnalysis,
  fetchSystemStatus,
  getPdfReportUrl,
  getHtmlDashboardUrl,
} from "./api";
import { DEMO_PRESETS } from "./presets";

export default function App() {
  const [isBackendOnline, setIsBackendOnline] = useState(false);
  const [systemStatus, setSystemStatus] = useState(null);
  const [activePreset, setActivePreset] = useState("crop_disease");
  const [historyItems, setHistoryItems] = useState([]);

  // Form State
  const [formData, setFormData] = useState({
    title: DEMO_PRESETS[0].title,
    application_area: DEMO_PRESETS[0].application_area,
    problem_statement: DEMO_PRESETS[0].problem_statement,
    objectives: DEMO_PRESETS[0].objectives,
    methodology: DEMO_PRESETS[0].methodology,
    technologies: DEMO_PRESETS[0].technologies,
    dataset: DEMO_PRESETS[0].dataset || "",
    expected_outcome: DEMO_PRESETS[0].expected_outcome || "",
    keywords: DEMO_PRESETS[0].keywords,
  });

  // Pipeline execution state
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [currentStep, setCurrentStep] = useState(0);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [errorMsg, setErrorMsg] = useState("");
  const [analysisResult, setAnalysisResult] = useState(null);
  const [evidencePackage, setEvidencePackage] = useState(null);
  const [showRawEvidence, setShowRawEvidence] = useState(false);

  const pipelineSteps = [
    "Submitting & Validating Proposal",
    "NLP Project Understanding & Concept Extraction",
    "Generating 384-dim SBERT Embeddings",
    "Academic Literature & GitHub Retrieval",
    "Measuring Semantic Similarity & Relevance Ranking",
    "Originality Screening & Evidence Synthesis",
    "Feature-Level Comparison & Novelty Scoring",
    "Technical Feasibility & Risk Assessment",
    "Multi-Agent Reasoning & Final Academic Decision",
  ];

  // Check backend health & load history on mount, poll health every 8s
  useEffect(() => {
    let mounted = true;

    async function poll() {
      const online = await checkBackendHealth();
      if (!mounted) return;
      setIsBackendOnline(online);
      if (online) {
        try {
          const [hist, sys] = await Promise.all([
            fetchAnalysisHistory().catch(() => null),
            fetchSystemStatus().catch(() => null),
          ]);
          if (mounted && Array.isArray(hist?.analyses)) {
            setHistoryItems(hist.analyses.slice(0, 6));
          }
          if (mounted && sys) {
            setSystemStatus(sys);
          }
        } catch {
          // Non-fatal if status/history endpoint is empty
        }
      }
    }

    const initialTimer = setTimeout(poll, 0);
    const interval = setInterval(poll, 8000);
    return () => {
      mounted = false;
      clearTimeout(initialTimer);
      clearInterval(interval);
    };
  }, []);

  // Elapsed timer while analyzing
  useEffect(() => {
    if (!isAnalyzing) return undefined;
    const timer = setInterval(() => {
      setElapsedSeconds((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [isAnalyzing]);

  function handleSelectPreset(preset) {
    setActivePreset(preset.id);
    setFormData({
      title: preset.title,
      application_area: preset.application_area,
      problem_statement: preset.problem_statement,
      objectives: preset.objectives,
      methodology: preset.methodology,
      technologies: preset.technologies,
      dataset: preset.dataset || "",
      expected_outcome: preset.expected_outcome || "",
      keywords: preset.keywords,
    });
    setAnalysisResult(null);
    setEvidencePackage(null);
    setErrorMsg("");
  }

  function handleClearForm() {
    setActivePreset(null);
    setFormData({
      title: "",
      application_area: "",
      problem_statement: "",
      objectives: "",
      methodology: "",
      technologies: "",
      dataset: "",
      expected_outcome: "",
      keywords: "",
    });
    setAnalysisResult(null);
    setEvidencePackage(null);
    setErrorMsg("");
  }

  async function handleLoadSavedAnalysis(projectId) {
    setErrorMsg("");
    try {
      const [saved, ev] = await Promise.all([
        fetchSavedAnalysis(projectId),
        fetchEvidencePackage(projectId).catch(() => null),
      ]);
      setAnalysisResult(saved);
      setEvidencePackage(ev);
    } catch (err) {
      setErrorMsg(err.message || "Could not load saved analysis.");
    }
  }

  async function handleRunValidation(e) {
    e.preventDefault();
    if (!formData.title || !formData.problem_statement) {
      setErrorMsg("Please provide at least a project title and problem statement.");
      return;
    }

    setIsAnalyzing(true);
    setErrorMsg("");
    setAnalysisResult(null);
    setEvidencePackage(null);
    setCurrentStep(0);
    setElapsedSeconds(0);

    let stepTimer = null;

    try {
      // Step 1: Submit project
      setCurrentStep(0);
      const project = await submitProject({
        title: formData.title,
        description: `${formData.problem_statement} ${formData.objectives}`.trim(),
        problem_statement: formData.problem_statement,
        objectives: formData.objectives,
        methodology: formData.methodology,
        technologies: formData.technologies,
        dataset: formData.dataset || undefined,
        expected_outcome: formData.expected_outcome || undefined,
        keywords: formData.keywords,
        application_area: formData.application_area,
      });
      const projectId = project.id;

      // Step 2: Understand project
      setCurrentStep(1);
      await understandProject(projectId);

      // Step 3: Embeddings
      setCurrentStep(2);
      await generateProjectEmbedding(projectId);

      // Steps 4-8: Full unified backend analysis
      setCurrentStep(3);
      stepTimer = setInterval(() => {
        setCurrentStep((prev) => (prev < 8 ? prev + 1 : prev));
      }, 1400);

      const result = await runFullAnalysis(projectId, {
        max_academic_results: 8,
        max_github_results: 8,
        top_k: 8,
      });

      clearInterval(stepTimer);
      stepTimer = null;
      setCurrentStep(8);

      const evidence = await fetchEvidencePackage(projectId).catch(() => null);

      setAnalysisResult(result);
      setEvidencePackage(evidence);

      // Refresh history list and live system status (DB / SBERT / LLM)
      Promise.all([
        fetchAnalysisHistory().catch(() => null),
        fetchSystemStatus().catch(() => null),
      ]).then(([hist, sys]) => {
        if (Array.isArray(hist?.analyses)) {
          setHistoryItems(hist.analyses.slice(0, 6));
        }
        if (sys) {
          setSystemStatus(sys);
        }
      });
    } catch (err) {
      console.error(err);
      setErrorMsg(err.message || "An unexpected error occurred during validation.");
    } finally {
      if (stepTimer) clearInterval(stepTimer);
      setIsAnalyzing(false);
    }
  }

  // Score formatting helpers
  const originalityScore = analysisResult ? Math.round(analysisResult.originality_score * 100) : 0;
  const overlapScore = analysisResult ? Math.round(analysisResult.overlap_score * 100) : 0;
  const noveltyScore =
    analysisResult?.novelty_score !== null && analysisResult?.novelty_score !== undefined
      ? Math.round(analysisResult.novelty_score)
      : null;
  const feasibilityScore =
    analysisResult?.feasibility_score !== null && analysisResult?.feasibility_score !== undefined
      ? Math.round(analysisResult.feasibility_score)
      : null;
  const overallScore =
    analysisResult?.overall_score !== null && analysisResult?.overall_score !== undefined
      ? Math.round(analysisResult.overall_score)
      : null;

  function getScoreTheme(score) {
    if (score >= 60) return { class: "score-high", badgeClass: "badge-high", label: "High Originality" };
    if (score >= 35) return { class: "score-moderate", badgeClass: "badge-moderate", label: "Moderate Overlap" };
    return { class: "score-low", badgeClass: "badge-low", label: "High Overlap" };
  }

  const theme = getScoreTheme(originalityScore);

  function getDecisionClass(rec) {
    if (rec === "PROCEED") return "decision-proceed";
    if (rec === "PROCEED WITH MODIFICATIONS") return "decision-modifications";
    return "decision-reconsider";
  }

  function getDecisionIcon(rec) {
    if (rec === "PROCEED") return "✅";
    if (rec === "PROCEED WITH MODIFICATIONS") return "⚠️";
    return "🛑";
  }

  return (
    <div className="app-container">
      {/* Top Navbar */}
      <header className="navbar">
        <div className="brand-section">
          <div className="brand-icon">🔬</div>
          <div>
            <h1 className="brand-title">AI-Driven Academic Project Validation Framework</h1>
            <p className="brand-subtitle">Semantic Research, Originality, Novelty & Feasibility Analysis</p>
          </div>
        </div>
        <div className="nav-badges">
          <span
            className={`badge-tag ${systemStatus?.database?.postgres_connected ? "badge-high" : "badge-moderate"
              }`}
            title={
              systemStatus?.database?.error ||
              "Active database and vector storage backend"
            }
          >
            {systemStatus?.database?.postgres_connected
              ? systemStatus?.database?.pgvector_enabled
                ? "PostgreSQL + pgvector (384-D)"
                : "PostgreSQL"
              : "JSON Fallback (DB Offline)"}
          </span>
          <span
            className={`badge-tag ${systemStatus?.llm?.configured && !systemStatus?.llm?.last_error
                ? "badge-high"
                : "badge-moderate"
              }`}
            title={
              systemStatus?.llm?.last_error ||
              "External LLM explanation provider status"
            }
          >
            {systemStatus?.llm?.configured && !systemStatus?.llm?.last_error
              ? `LLM: ${systemStatus.llm.provider.toUpperCase()} (${systemStatus.llm.model})`
              : "LLM: Deterministic Fallback"}
          </span>
          <span
            className={`badge-tag ${
              systemStatus?.embeddings?.model_loaded
                ? "badge-high"
                : systemStatus?.embeddings?.loading_status === "error"
                ? "badge-low"
                : "badge-moderate"
            }`}
            title={
              systemStatus?.embeddings?.last_error ||
              `SBERT (${systemStatus?.embeddings?.model_name || "all-MiniLM-L6-v2"}) status`
            }
          >
            {systemStatus?.embeddings?.model_loaded
              ? `SBERT Ready (${systemStatus?.embeddings?.vector_dimension || 384}-D)`
              : systemStatus?.embeddings?.loading_status === "loading"
              ? "SBERT Loading..."
              : systemStatus?.embeddings?.loading_status === "error"
              ? "SBERT Error"
              : "SBERT Idle"}
          </span>
          <div className="status-pill">
            <span className={`status-dot ${isBackendOnline ? "" : "offline"}`} />
            {isBackendOnline ? "API Online (8000)" : "Connecting API..."}
          </div>
        </div>
      </header>

      {/* Preset Selector Card */}
      <div className="presets-card">
        <div className="presets-header">
          <span className="presets-title">⚡ 1-Click Evaluation Presets</span>
          <button type="button" onClick={handleClearForm} className="btn-print" style={{ padding: "4px 10px", fontSize: "0.75rem" }}>
            Clear Form
          </button>
        </div>
        <div className="preset-buttons">
          {DEMO_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className={`preset-btn ${activePreset === preset.id ? "active" : ""}`}
              onClick={() => handleSelectPreset(preset)}
            >
              {preset.label}
            </button>
          ))}
        </div>

        {historyItems.length > 0 && (
          <div className="history-row">
            <span style={{ fontSize: "0.74rem", color: "var(--text-dim)", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.04em" }}>
              Recent Validations:
            </span>
            {historyItems.map((item) => (
              <button
                key={item.project_id}
                type="button"
                className="history-chip"
                onClick={() => handleLoadSavedAnalysis(item.project_id)}
                title={`Load saved validation for ${item.project_title}`}
              >
                <span>{item.project_title.length > 36 ? `${item.project_title.slice(0, 36)}…` : item.project_title}</span>
                {item.overall_score != null && (
                  <span style={{ color: "#a5b4fc", fontFamily: "var(--font-mono)" }}>
                    {Math.round(item.overall_score)}
                  </span>
                )}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Proposal Submission Form */}
      <form className="form-card" onSubmit={handleRunValidation}>
        <div className="form-grid">
          <div className="form-group col-span-2">
            <label className="form-label">
              Project Title
              <span className="label-hint">Precise proposed academic project title</span>
            </label>
            <input
              type="text"
              className="form-input"
              value={formData.title}
              onChange={(e) => setFormData({ ...formData, title: e.target.value })}
              placeholder="e.g. AI-Based Crop Disease Detection Using Deep Learning"
              required
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              Application Area / Domain
              <span className="label-hint">Primary domain context</span>
            </label>
            <input
              type="text"
              className="form-input"
              value={formData.application_area}
              onChange={(e) => setFormData({ ...formData, application_area: e.target.value })}
              placeholder="e.g. Agriculture, Smart Farming"
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              Technologies & Frameworks
              <span className="label-hint">Comma separated</span>
            </label>
            <input
              type="text"
              className="form-input"
              value={formData.technologies}
              onChange={(e) => setFormData({ ...formData, technologies: e.target.value })}
              placeholder="e.g. Python, TensorFlow, Keras, OpenCV, Flask"
            />
          </div>

          <div className="form-group col-span-2">
            <label className="form-label">
              Problem Statement
              <span className="label-hint">Core technical challenge and motivation</span>
            </label>
            <textarea
              className="form-textarea"
              value={formData.problem_statement}
              onChange={(e) => setFormData({ ...formData, problem_statement: e.target.value })}
              placeholder="Describe the research problem and justification..."
              required
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              Objectives
              <span className="label-hint">Measurable project milestones</span>
            </label>
            <textarea
              className="form-textarea"
              value={formData.objectives}
              onChange={(e) => setFormData({ ...formData, objectives: e.target.value })}
              placeholder="1. Build classifier... 2. Optimize accuracy..."
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              Methodology & Approach
              <span className="label-hint">Algorithms, models, datasets</span>
            </label>
            <textarea
              className="form-textarea"
              value={formData.methodology}
              onChange={(e) => setFormData({ ...formData, methodology: e.target.value })}
              placeholder="Transfer learning with ResNet50 on PlantVillage dataset..."
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              Dataset (Optional)
              <span className="label-hint">Source or benchmark</span>
            </label>
            <input
              type="text"
              className="form-input"
              value={formData.dataset}
              onChange={(e) => setFormData({ ...formData, dataset: e.target.value })}
              placeholder="e.g. PlantVillage Dataset (54k leaf images)"
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              Expected Outcome (Optional)
              <span className="label-hint">Target deliverable</span>
            </label>
            <input
              type="text"
              className="form-input"
              value={formData.expected_outcome}
              onChange={(e) => setFormData({ ...formData, expected_outcome: e.target.value })}
              placeholder="e.g. Deployed web/mobile prototype with evaluation metrics"
            />
          </div>

          <div className="form-group col-span-2">
            <label className="form-label">
              Keywords & Subject Tags
              <span className="label-hint">Comma-separated semantic tags</span>
            </label>
            <input
              type="text"
              className="form-input"
              value={formData.keywords}
              onChange={(e) => setFormData({ ...formData, keywords: e.target.value })}
              placeholder="crop disease, deep learning, transfer learning, CNN"
            />
          </div>
        </div>

        {errorMsg && (
          <div style={{ marginTop: "16px", padding: "12px", background: "rgba(244, 63, 94, 0.15)", border: "1px solid rgba(244, 63, 94, 0.3)", borderRadius: "8px", color: "#fb7185", fontSize: "0.85rem" }}>
            ⚠️ {errorMsg}
          </div>
        )}

        <button type="submit" className="btn-submit" disabled={isAnalyzing}>
          {isAnalyzing ? (
            <>
              <span style={{ display: "inline-block" }}>⚙️</span>
              Executing Academic Validation Pipeline... ({elapsedSeconds}s)
            </>
          ) : (
            <>
              <span>🚀</span>
              Run Complete Academic Project Validation
            </>
          )}
        </button>
      </form>

      {/* Stepper Progress Bar */}
      {isAnalyzing && (
        <div className="stepper-card">
          <div className="stepper-title">
            <span>🔄</span>
            Validating Academic Project Proposal... ({elapsedSeconds}s elapsed)
          </div>
          <div className="stepper-grid">
            {pipelineSteps.map((step, idx) => {
              const isCompleted = currentStep > idx;
              const isActive = currentStep === idx;
              return (
                <div
                  key={step}
                  className={`step-item ${isCompleted ? "completed" : ""} ${isActive ? "active" : ""}`}
                >
                  <span>{isCompleted ? "✓" : isActive ? "▶" : "○"}</span>
                  <span>{step}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Analysis Results Dashboard */}
      {analysisResult && (
        <div className="results-section">
          {/* Results Header Bar */}
          <div className="results-header-bar">
            <div>
              <h2 className="results-title">Project Validation & Research Intelligence Report</h2>
              <p style={{ fontSize: "0.85rem", color: "var(--text-muted)" }}>
                <strong>{analysisResult.project_title}</strong> — evaluated in{" "}
                <strong>{analysisResult.pipeline_duration_seconds}s</strong> · Store:{" "}
                <strong>{analysisResult.storage_backend === "postgresql" ? "PostgreSQL" : "JSON Fallback"}</strong> · Vector Search:{" "}
                <strong>{analysisResult.vector_retrieval_backend === "pgvector_cosine" ? "pgvector (384-D)" : "SBERT Cosine"}</strong>
              </p>
            </div>
            <div style={{ display: "flex", gap: "10px", alignItems: "center", flexWrap: "wrap" }}>
              {analysisResult.has_pdf_report && (
                <a
                  href={getPdfReportUrl(analysisResult.project_id)}
                  target="_blank"
                  rel="noreferrer"
                  className="btn-pdf-download"
                >
                  <span>📄</span> Download PDF Report
                </a>
              )}
              {analysisResult.has_html_dashboard && (
                <a
                  href={getHtmlDashboardUrl(analysisResult.project_id)}
                  target="_blank"
                  rel="noreferrer"
                  className="btn-print"
                  style={{ textDecoration: "none" }}
                >
                  <span>🌐</span> HTML Summary
                </a>
              )}
              <button type="button" onClick={() => window.print()} className="btn-print">
                <span>🖨️</span> Print View
              </button>
            </div>
          </div>

          {/* Final Decision Recommendation Banner */}
          {analysisResult.recommendation && (
            <div className={`decision-banner ${getDecisionClass(analysisResult.recommendation)}`}>
              <div className="decision-left">
                <div className="decision-icon">
                  {getDecisionIcon(analysisResult.recommendation)}
                </div>
                <div className="decision-title-group">
                  <span className="decision-badge">Final Academic Recommendation</span>
                  <h2>{analysisResult.recommendation}</h2>
                  {(analysisResult.decision_reasons || []).map((reason, idx) => (
                    <p key={idx} style={{ fontSize: "0.85rem", color: "var(--text-muted)", marginTop: "4px" }}>
                      {reason}
                    </p>
                  ))}
                </div>
              </div>
              {overallScore !== null && (
                <div style={{ textAlign: "right" }}>
                  <div style={{ fontSize: "0.75rem", textTransform: "uppercase", color: "var(--text-muted)", letterSpacing: "0.05em" }}>
                    Composite Score
                  </div>
                  <div style={{ fontSize: "1.8rem", fontWeight: "800", color: "#ffffff" }}>
                    {overallScore}<span style={{ fontSize: "1rem", color: "var(--text-dim)" }}>/100</span>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Primary Score Indicators (Originality, Novelty, Feasibility, Overlap) */}
          <div className="metrics-grid">
            {/* Originality Screening Indicator Card */}
            <div className="metric-card gauge-card">
              <div className="gauge-header">Originality Screening</div>
              <div className="score-display">
                <div className={`score-circle ${theme.class}`}>
                  {originalityScore}/100
                </div>
                <div className="score-info">
                  <span className={`indicator-badge ${theme.badgeClass}`}>
                    {analysisResult.indicator || theme.label} ({originalityScore}/100)
                  </span>
                  <p className="interpretation-text" style={{ marginTop: "6px" }}>
                    {analysisResult.interpretation}
                  </p>
                  <p style={{ fontSize: "0.72rem", color: "var(--text-dim)", marginTop: "4px", lineHeight: "1.4" }}>
                    Similarity-based screening indicator, not a plagiarism detector.
                  </p>
                </div>
              </div>
            </div>

            {/* Novelty Indicator Card */}
            <div className="metric-card gauge-card">
              <div className="gauge-header">Novelty Indicator</div>
              <div className="score-display">
                <div className={`score-circle ${noveltyScore !== null && noveltyScore >= 60 ? "score-high" : noveltyScore !== null && noveltyScore >= 35 ? "score-moderate" : "score-low"}`}>
                  {noveltyScore !== null ? `${noveltyScore}/100` : "N/A"}
                </div>
                <div className="score-info">
                  <span className={`indicator-badge ${noveltyScore !== null && noveltyScore >= 60 ? "badge-high" : noveltyScore !== null && noveltyScore >= 35 ? "badge-moderate" : "badge-low"}`}>
                    Novelty Assessment: {noveltyScore !== null ? `${noveltyScore}/100` : "Unavailable"}
                  </span>
                  <p className="interpretation-text" style={{ marginTop: "6px" }}>
                    Weighted feature-level comparison across objectives, methodology, and technology stack against retrieved peer literature.
                  </p>
                </div>
              </div>
            </div>

            {/* Feasibility Score Card */}
            <div className="metric-card gauge-card">
              <div className="gauge-header">Feasibility Evaluation</div>
              <div className="score-display">
                <div className={`score-circle ${feasibilityScore !== null && feasibilityScore >= 65 ? "score-high" : "score-moderate"}`}>
                  {feasibilityScore !== null ? `${feasibilityScore}/100` : "N/A"}
                </div>
                <div className="score-info">
                  <span className={`indicator-badge ${feasibilityScore !== null && feasibilityScore >= 65 ? "badge-high" : "badge-moderate"}`}>
                    Feasibility Score: {feasibilityScore !== null ? `${feasibilityScore}/100` : "Assessed on Stack"}
                  </span>
                  <p className="interpretation-text" style={{ marginTop: "6px" }}>
                    Technical complexity and risk manageability derived from declared frameworks and components.
                  </p>
                </div>
              </div>
            </div>

            {/* Overlap & Similarity Stats Card */}
            <div className="metric-card">
              <div className="gauge-header">Semantic Similarity & Overlap</div>
              <div className="stat-row">
                <span className="stat-label">Estimated Concept Overlap</span>
                <span className="stat-val" style={{ color: "#fbbf24" }}>{overlapScore}%</span>
              </div>
              <div className="stat-row">
                <span className="stat-label">Peak Semantic Similarity</span>
                <span className="stat-val">
                  {(analysisResult.similarity_stats?.highest * 100 || 0).toFixed(1)}%
                </span>
              </div>
              <div className="stat-row">
                <span className="stat-label">Average Similarity (Top 5)</span>
                <span className="stat-val">
                  {(analysisResult.similarity_stats?.top_5_avg * 100 || 0).toFixed(1)}%
                </span>
              </div>
              <div className="stat-row">
                <span className="stat-label">Retrieved Works Analyzed</span>
                <span className="stat-val">
                  {analysisResult.similarity_stats?.count || 0} works
                </span>
              </div>
            </div>
          </div>

          {/* Key Analytical Findings (Originality Reasons + Component Weights) */}
          {((analysisResult.reasons && analysisResult.reasons.length > 0) || analysisResult.originality_components) && (
            <div className="section-card" style={{ marginBottom: "24px" }}>
              <div className="section-header">
                <h3 className="section-title">
                  <span>🔍</span> Key Analytical Findings
                </h3>
                <span className="badge-tag">Evidence Signals</span>
              </div>
              {analysisResult.reasons && analysisResult.reasons.length > 0 && (
                <ul className="reasons-list">
                  {analysisResult.reasons.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              )}
              {analysisResult.originality_components && (
                <div className="pill-group" style={{ marginTop: "14px" }}>
                  {Object.entries(analysisResult.originality_components).map(([key, val]) => (
                    <span key={key} className="pill">
                      {key.replace(/_/g, " ")}: <strong>{Math.round(val * 100)}%</strong>
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Explainable AI (XAI) Score Cards */}
          {analysisResult.explainability && (
            <div className="section-card" style={{ marginBottom: "24px" }}>
              <div className="section-header">
                <h3 className="section-title">
                  <span>🧠</span> Explainable AI (XAI) Score Rationale
                </h3>
                <span className="badge-tag">Transparent Scoring</span>
              </div>
              <div className="xai-grid">
                {[analysisResult.explainability.novelty, analysisResult.explainability.feasibility]
                  .filter(Boolean)
                  .map((card) => (
                    <div key={card.score_name} className="xai-card">
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <strong style={{ fontSize: "0.95rem", color: "#fff" }}>{card.score_name} Explanation</strong>
                        <span className="badge-tag">
                          {card.score !== null && card.score !== undefined ? `${Math.round(card.score)}/100` : "Unavailable"}
                        </span>
                      </div>
                      <p style={{ fontSize: "0.82rem", color: "#cbd5e1", lineHeight: 1.5 }}>{card.why}</p>
                      {card.positive_factors?.length > 0 && (
                        <>
                          <div className="xai-subhead">Positive Factors</div>
                          <ul className="reasons-list">
                            {card.positive_factors.slice(0, 4).map((f, idx) => (
                              <li key={idx}>{f}</li>
                            ))}
                          </ul>
                        </>
                      )}
                      {card.negative_factors?.length > 0 && (
                        <>
                          <div className="xai-subhead">Negative / Overlap Factors</div>
                          <ul className="reasons-list">
                            {card.negative_factors.slice(0, 4).map((f, idx) => (
                              <li key={idx}>{f}</li>
                            ))}
                          </ul>
                        </>
                      )}
                      {card.unknown_factors?.length > 0 && (
                        <>
                          <div className="xai-subhead">Limitations / Unverified Prerequisites</div>
                          <ul className="reasons-list">
                            {card.unknown_factors.slice(0, 3).map((f, idx) => (
                              <li key={idx}>{f}</li>
                            ))}
                          </ul>
                        </>
                      )}
                    </div>
                  ))}
              </div>
            </div>
          )}

          {/* Evidence-Grounded RAG Reasoning */}
          {analysisResult.rag_summary && (
            <div className="section-card" style={{ marginBottom: "24px" }}>
              <div className="section-header">
                <h3 className="section-title">
                  <span>📑</span> Evidence-Grounded RAG Reasoning
                </h3>
                <span className="badge-tag">
                  Mode: {analysisResult.rag_summary.mode === "llm" ? "LLM Grounded" : "Deterministic Grounded"}
                </span>
              </div>
              <div className="rag-box">{analysisResult.rag_summary.reasoning}</div>
              {analysisResult.rag_summary.evidence_used?.length > 0 && (
                <div className="pill-group" style={{ marginTop: "12px" }}>
                  {analysisResult.rag_summary.evidence_used.map((ev, idx) => (
                    <span key={idx} className="pill">{ev}</span>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* External LLM Evidence-Grounded Explanations & Suggestions */}
          {analysisResult.llm_explanation && (
            <div className="section-card" style={{ marginBottom: "24px" }}>
              <div className="section-header">
                <h3 className="section-title">
                  <span>✨</span> AI Synthesis & Improvement Guidance
                </h3>
                <span
                  className={`badge-tag ${
                    analysisResult.llm_explanation.mode === "llm" ? "badge-high" : "badge-moderate"
                  }`}
                >
                  {analysisResult.llm_explanation.mode === "llm"
                    ? `${String(analysisResult.llm_explanation.provider || "LLM").toUpperCase()} (${analysisResult.llm_explanation.model})`
                    : "Deterministic Fallback"}
                </span>
              </div>
              {analysisResult.llm_explanation.error && (
                <p style={{ fontSize: "0.78rem", color: "#fbbf24", marginBottom: "12px" }}>
                  ℹ️ {analysisResult.llm_explanation.error}
                </p>
              )}
              <div className="xai-grid">
                <div className="xai-card">
                  <div className="xai-subhead">Similarity & Literature Summary</div>
                  <p style={{ fontSize: "0.82rem", color: "#cbd5e1" }}>
                    {analysisResult.llm_explanation.similarity_summary}
                  </p>
                  {analysisResult.llm_explanation.paper_summaries?.length > 0 && (
                    <ul className="reasons-list">
                      {analysisResult.llm_explanation.paper_summaries.map((s, idx) => (
                        <li key={idx}>{s}</li>
                      ))}
                    </ul>
                  )}
                  <div className="xai-subhead">Methodology & Overlap Synthesis</div>
                  <p style={{ fontSize: "0.82rem", color: "#cbd5e1" }}>
                    {analysisResult.llm_explanation.methodology_overlap_explanation}
                  </p>
                </div>
                <div className="xai-card">
                  <div className="xai-subhead">Project Improvement Suggestions</div>
                  {analysisResult.llm_explanation.improvement_suggestions?.length > 0 && (
                    <ul className="reasons-list">
                      {analysisResult.llm_explanation.improvement_suggestions.map((sug, idx) => (
                        <li key={idx}>{sug}</li>
                      ))}
                    </ul>
                  )}
                  <div className="xai-subhead">Decision & Roadmap Guidance</div>
                  <p style={{ fontSize: "0.82rem", color: "#cbd5e1" }}>
                    {analysisResult.llm_explanation.decision_explanation}
                  </p>
                  <p style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                    {analysisResult.llm_explanation.roadmap_guidance}
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* Feature-Level Novelty Comparison Table */}
          {analysisResult.feature_comparisons && analysisResult.feature_comparisons.length > 0 && (
            <div className="section-card" style={{ marginBottom: "24px" }}>
              <div className="section-header">
                <h3 className="section-title">
                  <span>🔬</span> Feature-Level Novelty Comparison
                </h3>
                <span className="badge-tag">
                  {analysisResult.feature_comparisons.length} Features Evaluated
                </span>
              </div>
              <div className="feature-table-wrap">
                <table className="feature-table">
                  <thead>
                    <tr>
                      <th>Project Feature</th>
                      <th>Proposed in Proposal</th>
                      <th>Prior Academic / OS Work</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {analysisResult.feature_comparisons.map((fc, i) => (
                      <tr key={i}>
                        <td style={{ fontWeight: "600", color: "#ffffff" }}>{fc.feature}</td>
                        <td style={{ color: "#cbd5e1" }}>{fc.proposed || "—"}</td>
                        <td style={{ color: "var(--text-muted)" }}>{fc.existing || "—"}</td>
                        <td>
                          {fc.is_novel === false ? (
                            <span className="badge-shared">Direct Match</span>
                          ) : fc.is_novel === null ? (
                            <span className="badge-distinct">Potentially Distinct</span>
                          ) : (
                            <span className="badge-distinct">Novel</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Feasibility Breakdown & Criteria */}
          {analysisResult.feasibility_criteria && (
            <div className="section-card" style={{ marginBottom: "24px" }}>
              <div className="section-header">
                <h3 className="section-title">
                  <span>⚙️</span> Feasibility Criteria & Technical Risk Assessment
                </h3>
              </div>
              <div className="agents-grid">
                {analysisResult.feasibility_criteria.map((crit, idx) => (
                  <div key={idx} className="agent-card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span className="agent-name">{crit.name}</span>
                      <span className={crit.status === "assessed" ? "badge-distinct" : "badge-unknown"}>
                        {crit.status === "assessed" ? `${crit.score}/100` : "Prerequisite"}
                      </span>
                    </div>
                    <p className="agent-summary">{crit.reason}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Multi-Agent Reasoning Panel */}
          {analysisResult.agents && analysisResult.agents.length > 0 && (
            <div className="section-card" style={{ marginBottom: "24px" }}>
              <div className="section-header">
                <h3 className="section-title">
                  <span>🤖</span> Multi-Agent Validation Reasoning
                </h3>
                <span className="badge-tag">{analysisResult.agents.length} Role Agents</span>
              </div>
              <div className="agents-grid">
                {analysisResult.agents.map((agent, i) => (
                  <div key={i} className="agent-card">
                    <span className="agent-name">
                      <span>
                        {agent.agent_name.includes("Novelty")
                          ? "🔍"
                          : agent.agent_name.includes("Feasibility")
                            ? "📊"
                            : agent.agent_name.includes("Planning")
                              ? "📋"
                              : "👑"}
                      </span>
                      {agent.agent_name}
                    </span>
                    <p className="agent-summary">{agent.summary}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Implementation Roadmap */}
          {analysisResult.roadmap_phases && analysisResult.roadmap_phases.length > 0 && (
            <div className="section-card" style={{ marginBottom: "24px" }}>
              <div className="section-header">
                <h3 className="section-title">
                  <span>🗺️</span> Implementation Roadmap & Milestone Deliverables
                </h3>
                <span className="badge-tag">{analysisResult.roadmap_phases.length} Phases</span>
              </div>
              {analysisResult.roadmap_considerations?.length > 0 && (
                <div className="pill-group" style={{ marginBottom: "14px" }}>
                  {analysisResult.roadmap_considerations.map((c, idx) => (
                    <span key={idx} className="pill">{c}</span>
                  ))}
                </div>
              )}
              <div className="roadmap-timeline">
                {analysisResult.roadmap_phases.map((phase, idx) => (
                  <div key={idx} className="roadmap-phase-card">
                    <div className="phase-header">
                      <span>{phase.phase}</span>
                    </div>
                    <p className="phase-objective"><strong>Objective:</strong> {phase.objective}</p>
                    <ul className="phase-tasks">
                      {phase.tasks?.map((t, ti) => (
                        <li key={ti}>{t}</li>
                      ))}
                    </ul>
                    {phase.deliverables && phase.deliverables.length > 0 && (
                      <div className="phase-deliverables">
                        {phase.deliverables.map((d, di) => (
                          <span key={di} className="deliverable-badge">📦 {d}</span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Details Section: Papers & GitHub Repositories (Member 1 Retrieval Evidence) */}
          <div className="details-grid">
            {/* Academic Papers */}
            <div className="section-card">
              <div className="section-header">
                <h3 className="section-title">
                  <span>📚</span> Most Semantically Similar Papers
                </h3>
                <span className="badge-tag">
                  {analysisResult.top_similar_papers?.length || 0} Papers
                </span>
              </div>
              <div className="item-list">
                {analysisResult.top_similar_papers && analysisResult.top_similar_papers.length > 0 ? (
                  analysisResult.top_similar_papers.map((paper, i) => {
                    const simPct = Math.round((paper.similarity_score || 0) * 100);
                    return (
                      <div key={i} className="item-card">
                        <div className="item-top">
                          <div className="item-title">{paper.title}</div>
                          <span className="badge-tag" style={{ fontSize: "0.7rem" }}>
                            {paper.source || "Academic"}
                          </span>
                        </div>
                        <div className="item-meta">
                          <span>📅 {paper.year || "Recent"}</span>
                          {paper.authors?.length > 0 && (
                            <span>✍️ {paper.authors.slice(0, 2).join(", ")}</span>
                          )}
                          {paper.url && (
                            <a
                              href={paper.url}
                              target="_blank"
                              rel="noreferrer"
                              className="external-link"
                            >
                              View Paper ↗
                            </a>
                          )}
                        </div>
                        <div className="item-bar-wrap">
                          <div className="sim-bar-bg">
                            <div className="sim-bar-fill" style={{ width: `${simPct}%` }} />
                          </div>
                          <span className="sim-pct">{simPct}% match</span>
                        </div>
                      </div>
                    );
                  })
                ) : (
                  <p style={{ color: "var(--text-muted)", fontSize: "0.85rem" }}>
                    No matching peer literature found.
                  </p>
                )}
              </div>
            </div>

            {/* GitHub Repositories */}
            <div className="section-card">
              <div className="section-header">
                <h3 className="section-title">
                  <span>💻</span> Related Open-Source Repositories
                </h3>
                <span className="badge-tag">
                  {analysisResult.top_similar_repos?.length || 0} Repos
                </span>
              </div>
              <div className="item-list">
                {analysisResult.top_similar_repos && analysisResult.top_similar_repos.length > 0 ? (
                  analysisResult.top_similar_repos.map((repo, i) => {
                    const simPct = Math.round((repo.similarity_score || 0) * 100);
                    return (
                      <div key={i} className="item-card">
                        <div className="item-top">
                          <div className="item-title">{repo.full_name || repo.name}</div>
                          <span style={{ fontSize: "0.75rem", color: "#fbbf24", fontWeight: "600" }}>
                            ⭐ {(repo.stars || 0).toLocaleString()}
                          </span>
                        </div>
                        {repo.description && (
                          <p style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginBottom: "8px" }}>
                            {repo.description}
                          </p>
                        )}
                        <div className="item-meta">
                          {repo.language && <span>🛠️ {repo.language}</span>}
                          {repo.url && (
                            <a
                              href={repo.url}
                              target="_blank"
                              rel="noreferrer"
                              className="external-link"
                            >
                              GitHub Repository ↗
                            </a>
                          )}
                        </div>
                        <div className="item-bar-wrap">
                          <div className="sim-bar-bg">
                            <div
                              className="sim-bar-fill"
                              style={{ width: `${simPct}%`, background: "linear-gradient(90deg, #10b981, #06b6d4)" }}
                            />
                          </div>
                          <span className="sim-pct">{simPct}% match</span>
                        </div>
                      </div>
                    );
                  })
                ) : (
                  <p style={{ color: "var(--text-muted)", fontSize: "0.85rem" }}>
                    No matching open-source repositories found.
                  </p>
                )}
              </div>
            </div>
          </div>

          {/* Overlap Breakdown Pills */}
          {analysisResult.overlap_aggregate && (
            <div className="section-card" style={{ marginBottom: "24px" }}>
              <div className="section-header">
                <h3 className="section-title">
                  <span>🧩</span> Common Semantic, Methodology & Technological Concepts Overlapping
                </h3>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "20px" }}>
                <div>
                  <span style={{ fontSize: "0.8rem", color: "var(--text-muted)", fontWeight: "600" }}>
                    Shared Semantic Keywords:
                  </span>
                  <div className="pill-group">
                    {analysisResult.overlap_aggregate.most_common_shared_keywords?.length ? (
                      analysisResult.overlap_aggregate.most_common_shared_keywords.map((kw, i) => (
                        <span key={i} className="pill">{kw}</span>
                      ))
                    ) : (
                      <span style={{ fontSize: "0.78rem", color: "var(--text-dim)" }}>None detected</span>
                    )}
                  </div>
                </div>
                <div>
                  <span style={{ fontSize: "0.8rem", color: "var(--text-muted)", fontWeight: "600" }}>
                    Shared Technologies:
                  </span>
                  <div className="pill-group">
                    {analysisResult.overlap_aggregate.most_common_shared_technologies?.length ? (
                      analysisResult.overlap_aggregate.most_common_shared_technologies.map((tech, i) => (
                        <span key={i} className="pill" style={{ borderColor: "rgba(99, 102, 241, 0.4)", color: "#a5b4fc" }}>
                          {tech}
                        </span>
                      ))
                    ) : (
                      <span style={{ fontSize: "0.78rem", color: "var(--text-dim)" }}>None detected</span>
                    )}
                  </div>
                </div>
                <div>
                  <span style={{ fontSize: "0.8rem", color: "var(--text-muted)", fontWeight: "600" }}>
                    Shared Methodology Elements:
                  </span>
                  <div className="pill-group">
                    {analysisResult.overlap_aggregate.most_common_shared_methodology?.length ? (
                      analysisResult.overlap_aggregate.most_common_shared_methodology.map((m, i) => (
                        <span key={i} className="pill" style={{ borderColor: "rgba(6, 182, 212, 0.4)", color: "#67e8f9" }}>
                          {m}
                        </span>
                      ))
                    ) : (
                      <span style={{ fontSize: "0.78rem", color: "var(--text-dim)" }}>None detected</span>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Similar Past Proposals (pgvector) */}
          {analysisResult.similar_past_projects && analysisResult.similar_past_projects.length > 0 && (
            <div className="section-card" style={{ marginBottom: "24px" }}>
              <div className="section-header">
                <h3 className="section-title">
                  <span>🗄️</span> Similar Stored Project Proposals (pgvector)
                </h3>
                <span className="badge-tag">{analysisResult.similar_past_projects.length} Matches</span>
              </div>
              <div className="pill-group">
                {analysisResult.similar_past_projects.map((proj) => (
                  <button
                    key={proj.project_id}
                    type="button"
                    className="history-chip"
                    onClick={() => handleLoadSavedAnalysis(proj.project_id)}
                  >
                    <span>{proj.title}</span>
                    <span style={{ color: "#34d399", fontFamily: "var(--font-mono)" }}>
                      {Math.round((proj.similarity_score || 0) * 100)}%
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Academic Evaluation Disclaimer */}
          <div className="disclaimer-card">
            <strong>📋 Academic Evaluation Note:</strong> {analysisResult.disclaimer}
          </div>

          {/* Technical Evidence Inspection */}
          <div style={{ marginTop: "24px", textAlign: "center" }}>
            <button
              type="button"
              onClick={() => setShowRawEvidence(!showRawEvidence)}
              style={{
                background: "transparent",
                border: "none",
                color: "var(--text-dim)",
                fontSize: "0.8rem",
                cursor: "pointer",
                textDecoration: "underline",
              }}
            >
              {showRawEvidence ? "Hide Raw Audit Package (JSON)" : "Inspect Full Audit Trail Package (JSON)"}
            </button>
          </div>

          {showRawEvidence && evidencePackage && (
            <div style={{ marginTop: "16px", background: "rgba(0,0,0,0.5)", padding: "16px", borderRadius: "10px", border: "1px solid var(--border-subtle)", overflowX: "auto" }}>
              <pre style={{ fontSize: "0.75rem", fontFamily: "var(--font-mono)", color: "#94a3b8" }}>
                {JSON.stringify(evidencePackage, null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

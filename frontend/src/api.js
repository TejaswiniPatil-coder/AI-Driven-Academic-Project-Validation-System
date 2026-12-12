/**
 * Unified API Client for AI-Driven Academic Project Validation Framework
 */

// Prefer relative paths (routed through Vite dev server proxy) with fallbacks to direct ports
let activeBaseUrl = "";

export async function checkBackendHealth() {
  const candidateUrls = [
    "/health",
    "http://127.0.0.1:8000/health",
    "http://localhost:8000/health",
  ];

  for (const url of candidateUrls) {
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 2500);

      const res = await fetch(url, {
        method: "GET",
        signal: controller.signal,
      });
      clearTimeout(timeoutId);

      if (res.ok) {
        const data = await res.json();
        if (data.status === "healthy" || data.status === "running") {
          // Set base URL matching the healthy candidate
          if (url.startsWith("http://127.0.0.1")) {
            activeBaseUrl = "http://127.0.0.1:8000/api";
          } else if (url.startsWith("http://localhost")) {
            activeBaseUrl = "http://localhost:8000/api";
          } else {
            activeBaseUrl = "/api";
          }
          return true;
        }
      }
    } catch {
      // Continue to next candidate
    }
  }

  return false;
}

function getApiUrl(endpoint) {
  const base = activeBaseUrl || "/api";
  const cleanEndpoint = endpoint.startsWith("/") ? endpoint : `/${endpoint}`;
  return `${base}${cleanEndpoint}`;
}

async function safeFetch(endpoint, options = {}) {
  const url = getApiUrl(endpoint);
  try {
    const res = await fetch(url, options);
    if (!res.ok) {
      let detail = `Request failed with status ${res.status}`;
      try {
        const errJson = await res.json();
        detail = errJson.detail || detail;
      } catch {
        // Fall back to status text
      }
      throw new Error(detail);
    }
    return await res.json();
  } catch (err) {
    if (err.name === "TypeError" && err.message.includes("fetch")) {
      throw new Error(
        "Cannot connect to FastAPI backend server (Port 8000). Please ensure the backend is running."
      );
    }
    throw err;
  }
}

export async function submitProject(projectData) {
  return safeFetch("/projects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(projectData),
  });
}

export async function understandProject(projectId) {
  return safeFetch(`/projects/${projectId}/understand`, {
    method: "POST",
  });
}

export async function generateProjectEmbedding(projectId) {
  return safeFetch(`/embeddings/project/${projectId}`, {
    method: "POST",
  });
}

export async function runFullAnalysis(projectId, options = {}) {
  const payload = {
    max_academic_results: options.max_academic_results || 8,
    max_github_results: options.max_github_results || 8,
    top_k: options.top_k || 10,
    ...(options.user_category ? { user_category: options.user_category } : {}),
  };
  return safeFetch(`/analysis/full/${projectId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function runRoleRecommendation(payload) {
  return safeFetch("/analysis/role-recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function runIndustryAnalysis(payload) {
  return safeFetch("/analysis/industry", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function runThreeProjectComparison(payload) {
  return safeFetch("/analysis/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function fetchEvidencePackage(projectId) {
  return safeFetch(`/analysis/evidence/${projectId}`);
}

export async function fetchSystemStatus() {
  const base = activeBaseUrl ? activeBaseUrl.replace(/\/api$/, "") : "";
  const url = `${base}/api/system/status`;
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function fetchValidationResult(projectId) {
  return safeFetch(`/analysis/validation/${projectId}`);
}

export async function fetchAnalysisHistory() {
  return safeFetch("/analysis/history");
}

export async function fetchSavedAnalysis(projectId) {
  return safeFetch(`/analysis/result/${projectId}`);
}

export function getPdfReportUrl(projectId) {
  return getApiUrl(`/analysis/report/${projectId}/pdf`);
}

export function getHtmlDashboardUrl(projectId) {
  return getApiUrl(`/analysis/report/${projectId}/html`);
}

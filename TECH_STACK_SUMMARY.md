 # AI-Driven Academic Project Validation Framework
## Technology Stack, Data Storage & Architecture Summary

### 1. Project Overview
An end-to-end academic project validation platform that analyzes student project proposals for **semantic similarity**, **conceptual overlap**, **originality**, **novelty**, and **technical feasibility**, producing explainable AI (XAI) score cards, multi-agent reasoning, an actionable academic decision, a 6-phase implementation roadmap, and downloadable **PDF / HTML** evaluation reports.

---

### 2. Complete Tech Stack

| Layer | Technologies Used | Purpose in Project |
| :--- | :--- | :--- |
| **Frontend** | React 19, Vite 8, CSS3 (`Plus Jakarta Sans`, `JetBrains Mono`) | Interactive dashboard: 1-click presets, custom proposal form, live DB/SBERT/LLM status badges, score gauges, XAI/RAG/Agent/Roadmap panels, PDF/HTML export, and evaluation history. |
| **Backend API** | Python 3.11.5, FastAPI `0.115.0`, Uvicorn, Pydantic v2 (`2.9+`), `httpx` | High-performance REST API (`/api/projects`, `/api/embeddings`, `/api/research`, `/api/github`, `/api/analysis/full/{id}`, `/api/system/status`), schema validation, and async external API calls. |
| **NLP & Structuring** | NLTK, RAKE-NLTK (`rake-nltk`), Regex | Text cleaning, stopword removal (preserving technical terms), lemmatization, RAKE keyword extraction, domain classification, and canonical text generation. |
| **Semantic Embeddings (SBERT)** | `sentence-transformers` (`6.1.0`), `transformers` (`5.17.0`), `torch` (`2.14.0+cpu`), NumPy | Converts project proposals, paper abstracts, and GitHub descriptions into **384-dimensional** unit vectors using `all-MiniLM-L6-v2` (thread-safe singleton, cached locally, with `Transformers` `AutoModel` fallback). |
| **External Retrieval APIs** | Semantic Scholar Graph API v1, OpenAlex Works API, GitHub REST API v3 | Multi-query academic paper and open-source repository discovery, deduplicated by DOI, normalized title, and repo `full_name` (with curated domain-corpus fallback if rate-limited/offline). |
| **Primary Database (Configured)** | PostgreSQL 16+, SQLAlchemy (`2.0.35`), `psycopg2-binary`, `asyncpg` | Structured relational storage for projects, understandings, papers, repos, similarity scores, originality/novelty/feasibility results, validation decisions, and analysis history. |
| **Vector Database Extension** | `pgvector` (`Vector(384)`, HNSW `vector_cosine_ops`) | Stores 384-dim embeddings in PostgreSQL and runs Top-K cosine-distance (`<=>`) vector search across papers, repositories, and past proposals (with automatic in-memory cosine fallback). |
| **Local Persistence (Active Fallback)** | JSON file store & filesystem artifacts | Zero-config fallback persistence when PostgreSQL is offline (`backend/data/projects_store.json` and `backend/output/{project_id}/`). |
| **Validation & Multi-Agent Engine** | Deterministic Python services (`EvidenceAdapter`, `FeatureComparator`, `NoveltyScorer`, `WeightedFeasibilityScorer`, `ExplainabilityService`, `DecisionService`, `RoadmapService`, `Supervisor`) | Evaluates feature novelty, weighted feasibility (excluding unknown criteria), 4-agent role orchestration (Novelty, Feasibility, Planning, Supervisor), XAI score cards, final recommendation, and 6-phase roadmap. |
| **RAG & External LLM (Optional)** | `RagService` + `LLMService` (Google Gemini / OpenAI REST via `httpx`) | Grounded narrative summaries, paper synthesis, and improvement suggestions using **only** verified evidence. Deterministic scores and thresholds are never altered by the LLM; automatically uses deterministic fallback if no API key is set. |
| **Report Generation** | ReportLab (`reportlab`), `pypdf`, standalone HTML5/CSS | Generates multi-page academic PDF reports (`report.pdf`) and self-contained HTML dashboards (`dashboard.html`). |

---

### 3. Where & How Data Is Stored

1. **PostgreSQL + `pgvector` (Primary Relational & Vector Store — when enabled/connected):**
   - **Structured Tables (11 ORM tables in `backend/app/db/models.py`):**
     - `projects`, `project_descriptions`, `project_understandings`
     - `project_embeddings`, `research_papers`, `github_repositories` (each includes a `Vector(384)` column with HNSW cosine index)
     - `similarity_results`, `originality_novelty_results`, `feasibility_results`, `validation_decisions`, `analysis_history`
   - **Migration:** `backend/migrate_json_to_postgres.py` backs up existing JSON data to `backend/data/backups/<timestamp>/` and migrates records into PostgreSQL.
2. **JSON & Local Artifacts (Active Fallback & File Store):**
   - **Submitted Projects:** `backend/data/projects_store.json`
   - **Per-Project Evaluation Outputs:** `backend/output/{project_id}/` containing:
     - `evidence.json` (Member 1 retrieved papers, repos, overlap & originality audit trail)
     - `analysis_response.json` (API dashboard payload & history entry)
     - `validation.json` (Member 2 `FinalValidationResult` contract)
     - `report.pdf` (ReportLab academic PDF report)
     - `dashboard.html` (standalone HTML summary)
3. **Model Cache (Local Disk):**
   - HuggingFace / Sentence-BERT `all-MiniLM-L6-v2` weights are downloaded once and cached in the local HuggingFace cache (`~/.cache/huggingface/hub`), loaded via `local_files_only=True` first to avoid network stalls.

---

### 4. End-to-End Execution Flow (In Short)

1. **Input & NLP:** Student submits proposal → NLTK + RAKE extract domain, task, objectives, methodology, technologies, keywords, and canonical text.
2. **Embedding & Storage:** `all-MiniLM-L6-v2` encodes canonical text into a 384-D vector → saved to PostgreSQL/`pgvector` (or JSON fallback).
3. **Retrieval & Vector Search:** Queries Semantic Scholar, OpenAlex, and GitHub → embeds abstracts/descriptions (reusing cached vectors) → computes Top-K cosine similarity (`pgvector <=> ` or in-memory NumPy cosine) → computes concept/methodology/objective overlap & originality score.
4. **Validation & Reasoning:** `EvidenceAdapter` feeds Member 2 deterministic modules (Novelty, Weighted Feasibility, 4-Agent Supervisor, XAI Cards, Decision Engine, 6-Phase Roadmap) + grounded RAG / optional Gemini or OpenAI explanation.
5. **Output & Export:** React dashboard displays all scores, evidence, and history, with 1-click **PDF** and **HTML** report downloads.

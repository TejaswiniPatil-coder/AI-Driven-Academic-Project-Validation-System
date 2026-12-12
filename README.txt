AI-DRIVEN ACADEMIC PROJECT VALIDATION FRAMEWORK (SEM 5 EDI)
=============================================================

Overview
--------
An end-to-end academic project validation platform integrating:
- Member 1 (Research Intelligence & Semantic Analysis):
  * NLP proposal structuring & RAKE keyword extraction
  * 384-dimensional Sentence-BERT embeddings (all-MiniLM-L6-v2)
  * Multi-source retrieval (Semantic Scholar, OpenAlex, GitHub REST API + domain fallback)
  * Cosine similarity ranking (pgvector 384-D when enabled, in-memory fallback), overlap, & originality indicator
- Member 2 (Validation, Reasoning, Decision & Reporting Engine):
  * Evidence normalization (EvidenceAdapter) & feature-level novelty comparison
  * Weighted novelty & evidence-limited feasibility scoring
  * Evidence-grounded RAG reasoning & configurable external LLM explanations (Gemini / OpenAI) with strict deterministic score preservation
  * 4-agent orchestration (Novelty, Feasibility, Planning, Supervisor), XAI score cards, final decision, 6-phase roadmap
  * Automated ReportLab PDF report & standalone HTML summary dashboard

Project Structure
-----------------
- backend/                      FastAPI backend, AI/NLP services, DB models, PDF generator
  - app/db/                     SQLAlchemy + pgvector database manager, ORM models, & repository
  - app/services/llm_service.py Configurable Gemini / OpenAI REST client with safe fallback
  - app/services/vector_search_service.py pgvector 384-D cosine similarity search
  - migrate_json_to_postgres.py JSON-to-PostgreSQL migration tool with timestamped backup
  - test_unified_pipeline.py    Core pipeline + FastAPI endpoint tests
  - test_db_pgvector_llm.py     Database status + LLM service unit tests
  - test_live_apis.py           Live external integration verification (no mocks)
- frontend/                     React 19 + Vite interactive evaluation dashboard
- start_demo.bat                One-click Windows launcher (Backend :8000, Frontend :5173)
- VIVA_PREPARATION.md           Review & defense guide with formulas, Q&A, and live demo script

Database Setup (PostgreSQL + pgvector)
--------------------------------------
The application works out-of-the-box with JSON fallback persistence if PostgreSQL is
not yet installed/running. To enable PostgreSQL + pgvector as the primary database:

1. Install Python DB packages inside backend\venv:
   cd backend
   .\venv\Scripts\python.exe -m pip install -r requirements.txt

2. Install PostgreSQL 16+ (Windows installer) and the pgvector extension:
   - Install PostgreSQL from https://www.postgresql.org/download/windows/
   - Install pgvector for your PostgreSQL version (or via StackBuilder / pgvector Windows release)
   - Open psql / pgAdmin and run:
       CREATE DATABASE edi_project;
       \c edi_project
       CREATE EXTENSION IF NOT EXISTS vector;

3. Configure backend\.env (copy from backend\.env.example):
   DATABASE_URL=postgresql+asyncpg://postgres:<your_password>@localhost:5432/edi_project
   DATABASE_URL_SYNC=postgresql://postgres:<your_password>@localhost:5432/edi_project
   USE_POSTGRES=true

4. Migrate existing JSON records to PostgreSQL (creates timestamped backup first):
   cd backend
   .\venv\Scripts\python.exe migrate_json_to_postgres.py

External LLM Configuration (Optional)
-------------------------------------
To enable live Gemini or OpenAI evidence-grounded explanations (scores remain 100% deterministic):
Set in backend\.env (never commit real keys):
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=<your_gemini_api_key>
   GEMINI_MODEL=gemini-3.5-flash-lite
(Or set LLM_PROVIDER=openai and OPENAI_API_KEY=<your_openai_api_key>.)
If no key is set or the API is unreachable, the system automatically uses deterministic fallback mode.

Quick Start (Windows)
---------------------
Option 1: Double-click `start_demo.bat`

Option 2: Manual launch
1. Backend:
   cd backend
   .\venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
2. Frontend:
   cd frontend
   npm run dev
3. Open http://localhost:5173
   - Swagger API Docs: http://127.0.0.1:8000/docs
   - System Status (DB / pgvector / LLM): http://127.0.0.1:8000/api/system/status

Running All Tests
-----------------
1. Core Backend + API Tests:
   cd backend
   .\venv\Scripts\python.exe -m unittest test_unified_pipeline.py -v

2. DB & LLM Unit Tests:
   cd backend
   .\venv\Scripts\python.exe -m unittest test_db_pgvector_llm.py -v

3. Live External API & PostgreSQL/pgvector Verification (no mocks):
   cd backend
   .\venv\Scripts\python.exe test_live_apis.py

4. Frontend Lint & Production Build:
   cd frontend
   npm run lint
   npm run build


Enhancements (Supervisor Additions)
----------------------------------
5. Enhancement Unit & API Tests:
   cd backend
   .\venv\Scripts\python.exe -m unittest test_enhancements.py -v

New Capabilities & API Endpoints:
1. Role-Based Project Recommendations (`user_category`: `researcher`, `final_year_student`, `first_year_student`):
   - Integrated into `POST /api/projects`, `POST /api/analysis/full/{project_id}`, and standalone `POST /api/analysis/role-recommend`.
   - Produces role-specific literature gap analysis (Researcher), capstone complexity/novelty balance (Final-Year Student), and beginner-friendly tech simplifications/MVP scope (First-Year Student).
2. Industry Project Novelty Enhancement (`POST /api/analysis/industry`):
   - Evaluates industry domain, incumbent solution, constraints, and stack through real Member 1 retrieval + Member 2 scoring + domain-specific innovation catalog (Healthcare, FinTech, Agriculture, Cybersecurity, EdTech, Manufacturing, E-Commerce).
   - Separates what already exists in industry, current limitations, missing capabilities, proposed evidence-checked innovations, and technical feasibility.
3. Three-Project Comparison & Best Project Recommendation (`POST /api/analysis/compare`):
   - Independently runs Member 1 + Member 2 pipelines on 3 submitted project ideas and ranks them 1st/2nd/3rd using configurable, role-aware weights across Originality, Novelty, Research Gap, Feasibility, Complexity Manageability, Impact, and Role Suitability (never selecting by originality alone).

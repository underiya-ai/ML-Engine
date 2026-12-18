# Autonomous ML Platform

Upload a CSV, explore it with automatic EDA, get AI insights, and let LangGraph agents clean, encode and scale it, with your approval before any column is removed. Multi-user: every account has its own organization, workspaces and roles, and no organization can see another's data.

```
backend/    FastAPI + SQLAlchemy + LangGraph (Python 3.12)
  app/        api/v1, core, db, models, repositories, services, agents, workflows
  alembic/    database migrations
  scripts/    create_db.ps1, import_legacy_uploads.py
  tests/      pytest suite (needs a PostgreSQL test database)
frontend/   React + Vite + Tailwind + TanStack Query + Zustand + Recharts
docs/       PROJECT_JOURNEY.md, phases/PHASE_1_DESIGN.md
```

Runs on Windows with no Docker or WSL.

## First-time setup (PowerShell)

### 1. Python environment

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

(The old `env\` folder in the project root points to a Python 3.11 install that no longer exists. You can delete it.)

### 2. Database

PostgreSQL 18 is already installed as the `postgresql-x64-18` service. Create the app's database and role:

```powershell
cd backend
.\scripts\create_db.ps1
```

The script asks for the `postgres` superuser password, which never leaves your machine. It then:

- creates the `aml_platform` role with a random password and the `aml_platform` database
- writes `DATABASE_URL` and a random `SECRET_KEY` into `backend\.env`, saved as UTF-8 without a BOM
- runs `alembic upgrade head`

LLM keys (`GROQ_API_KEY`, `GOOGLE_API_KEY`) are read from the project-root `.env` or `backend\.env`. See `backend\.env.example` for every setting.

### 3. Lock PostgreSQL to this machine (recommended)

PostgreSQL on this machine currently listens on `0.0.0.0:5432`, which means every network interface. Limit it to localhost from an **Administrator** PowerShell:

1. Open `C:\Program Files\PostgreSQL\18\data\postgresql.conf` and set:
   ```
   listen_addresses = 'localhost'
   ```
2. In `C:\Program Files\PostgreSQL\18\data\pg_hba.conf`, keep only local `host` lines that use `scram-sha-256`:
   ```
   host    all    all    127.0.0.1/32    scram-sha-256
   host    all    all    ::1/128         scram-sha-256
   ```
3. Restart the service and check that it now listens only on 127.0.0.1 and ::1:
   ```powershell
   Restart-Service postgresql-x64-18
   Get-NetTCPConnection -LocalPort 5432 -State Listen | Select LocalAddress
   ```
4. Make sure no Windows Firewall rule allows inbound 5432:
   ```powershell
   Get-NetFirewallPortFilter | Where-Object LocalPort -eq 5432 | Get-NetFirewallRule | Select DisplayName, Enabled, Direction, Action
   ```

### 4. Run

```powershell
# terminal 1
cd backend; .\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000

# terminal 2
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and register. Vite forwards `/api` to the backend, so the browser sees a single origin (IIS will do the same in production). API docs: http://localhost:8000/docs

### 5. Import the old `backend/uploads/*.csv` files (optional)

Register in the app first, then:

```powershell
cd backend
python -m scripts.import_legacy_uploads --email you@example.com
```

Files are copied into your Default workspace. The originals stay where they are, and running the script again skips files it already imported.

## Tests

The tests need an empty PostgreSQL database. They reset its schema on every run, so never point them at real data.

```powershell
# one time, as postgres:  CREATE DATABASE aml_test OWNER aml_platform;
$env:TEST_DATABASE_URL = "postgresql+psycopg://aml_platform:<password>@localhost:5432/aml_test"
cd backend
python -m pytest
```

LLM agents are replaced by deterministic fakes, so the tests cost nothing and run offline. They cover authentication, refresh-token rotation and reuse detection, tenant isolation, roles, uploads, EDA, and a workflow that pauses for approval, survives a restart, and then completes.

## Sections

| Section | What it does | Uses LLM |
|---|---|---|
| Datasets | Upload, list, preview, download, delete | No |
| Automatic EDA | Overview, rule-based insights, per-column distributions, missing values, correlation heatmap, target analysis | No |
| AI Insights | Profile Extractor + Summary Agent explanation | Gemini |
| Profile Report | Full YData profiling HTML report | No |
| ML Pipeline | Profile → column roles → **your approval** → Cleaning → Encoding → Scaling → downloads | Groq + Gemini |

## API (`/api/v1`)

Every route except `/auth/*` and `/health` needs `Authorization: Bearer <token>`. Optional `X-Organization-ID` and `X-Workspace-ID` headers choose the active organization and workspace; without them the defaults are used.

| Group | Endpoints |
|---|---|
| Auth | `POST /auth/register`, `/auth/login`, `/auth/refresh`, `/auth/logout`, `GET /auth/me` |
| Organizations | `GET /organizations`, `GET/POST /organizations/{id}/members`, `PATCH/DELETE /organizations/{id}/members/{user_id}` |
| Workspaces | `GET/POST /workspaces`, `PATCH/DELETE /workspaces/{id}`, `GET/POST /workspaces/{id}/projects`, `PATCH/DELETE /projects/{id}` |
| Datasets | `POST /datasets/upload`, `GET /datasets`, `GET/DELETE /datasets/{id}`, `GET /datasets/{id}/preview`, `/download`, `/eda?target=`, `/report`, `POST /datasets/{id}/insights` |
| Workflows | `POST /workflows`, `GET /workflows`, `GET /workflows/{id}`, `POST /workflows/{id}/resume`, `GET /workflows/{id}/artifacts/{cleaned\|encoded\|scaled}` |

Errors always have the same shape: `{"error": {"code", "message", "request_id"}}`.

## Roles

| | owner | admin | member | viewer |
|---|---|---|---|---|
| View datasets, EDA, workflows | ✔ | ✔ | ✔ | ✔ |
| Upload, run and approve pipelines | ✔ | ✔ | ✔ | |
| Manage workspaces, projects, members | ✔ | ✔ | | |
| Change owners | ✔ | | | |

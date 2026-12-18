# Phase 1 Design: Product Foundation

**Status:** ✅ Implemented (17 Dec 2026) · Design approved 17 Dec 2026
**Goal:** Platform ki neev: PostgreSQL, login, organizations/workspaces, tenant isolation, aur aisa LangGraph checkpointing jo server restart ke baad bhi bacha rahe.

---

## 1. Scope

**Phase 1 mein hoga**
- Backend ko `backend/app/` package mein restructure (routes, business logic, agents, DB alag-alag).
- PostgreSQL + SQLAlchemy 2.x + Alembic migrations.
- Register / login / refresh / logout (JWT + Argon2 password hashing).
- Organizations, members (roles), workspaces, projects.
- **Tenant isolation**: har dataset, workflow aur file kisi organization ki hogi; doosri org use kabhi nahi dekh paayegi.
- Ek chhota `datasets` table aur `workflows` table, taaki *aaj ke features* (EDA, insights, pipeline) tenant-safe ho jayein.
- LangGraph `MemorySaver` → **`PostgresSaver`**: approval wala pause restart ke baad bhi resume ho sake.
- Audit log (login, upload, approval jaise events).
- Structured logging + har request ka `X-Request-ID` (correlation ID).
- Frontend: Tailwind CSS, Login/Register pages, protected routes, workspace switcher.
- Tests: auth, tenant isolation, restart ke baad pipeline resume.

**Phase 1 mein nahi hoga** (baad ke phases)
- Dataset versioning, dataset profiles table → Phase 2
- Approval Center (approve/reject/modify per operation) → Phase 4
- Model training, MLflow → Phase 5–6
- S3/Azure storage, background workers, IIS deployment → Phase 8
- Billing, Postgres Row-Level Security → Phase 9

---

## 2. Main design decisions

### 2.1 Database access: **sync** SQLAlchemy + psycopg 3 (async nahi)
- **Kyun:** psycopg ka async mode Windows ke default `ProactorEventLoop` pe **nahi chalta** (error: *"Psycopg cannot use the 'ProactorEventLoop'"*). Workarounds (event loop policy badalna) uvicorn ke reload/workers ke saath fragile hain.
- FastAPI sync (`def`) routes ko apne threadpool mein chalata hai, isliye blocking DB calls se server nahi rukta.
- Hamara kaam zyada tar CPU-bound (pandas, sklearn) aur LLM calls hain; async DB se koi khaas fayda nahi.
- Connection pool: SQLAlchemy `QueuePool` (`pool_size=10`, `pool_pre_ping=True`).

### 2.2 LangGraph checkpointing: **`PostgresSaver` (sync)**
- `MemorySaver` restart pe sab bhool jata hai. Spec kehta hai ki approval state restart ke baad bhi bachni chahiye.
- Graph ko `graph.invoke()` se threadpool mein chalayenge (`run_in_threadpool`), aur `ainvoke` nahi use karenge, upar wali Windows event-loop wajah se.
- Checkpointer ka apna `psycopg_pool.ConnectionPool` hoga, aur uski tables (`checkpoints`, `checkpoint_writes`…) `PostgresSaver.setup()` banata hai. Ye tables Alembic ke bahar rahengi.
- `workflows` table mein `thread_id = workflow.id` rakhenge, isliye har run ka owner (organization) DB mein rahega.

### 2.3 Authentication
| Cheez | Choice | Kyun |
|---|---|---|
| Password hash | **Argon2id** (`argon2-cffi`) | Aaj ka recommended algorithm; Windows wheel available |
| Access token | JWT (`PyJWT`), 15 min, `Authorization: Bearer` header | Chhoti life, stateless |
| Refresh token | Random 256-bit token, 30 din, **httpOnly + Secure + SameSite=Strict cookie** | JavaScript (XSS) use padh nahi sakti |
| Refresh storage | DB mein sirf **SHA-256 hash**; har refresh pe naya token (rotation); purana dobara use ho to poori family revoke | Chori hue token ka pata chal jata hai |
| Logout | Refresh token revoke + cookie clear | |
| Rate limit | `/auth/login`, `/auth/register` pe IP-based limit (`slowapi`, in-memory abhi) | Brute force rokna |

Access token frontend mein **memory** (Zustand) mein rahega, localStorage mein nahi.

### 2.4 Multi-tenancy model
- **Shared database, shared schema**, aur har tenant-owned table mein `organization_id` column (indexed, FK).
- Hierarchy: `Organization → Workspace → Project`; datasets/workflows ek workspace ke andar.
- **Enforcement ek hi jagah:** `get_tenant_context()` FastAPI dependency user ki membership check karti hai, aur saari queries repository layer se jaati hain jo **hamesha** `organization_id` se filter karti hai. Routes mein seedhi `session.query(...)` nahi hogi.
- Doosri org ka resource maango to **404** milega, 403 nahi, taaki uske hone ka pata bhi na chale.
- Register karte hi user ki ek personal organization + "Default" workspace ban jaati hai (SaaS-style open signup).
- Phase 9 mein Postgres **Row-Level Security** doosri suraksha layer ki tarah add hogi.

### 2.5 Roles (RBAC)
Organization level pe: `owner`, `admin`, `member`, `viewer`.

| Action | owner | admin | member | viewer |
|---|---|---|---|---|
| Datasets/EDA dekhna | ✔ | ✔ | ✔ | ✔ |
| Upload, pipeline chalana, approve | ✔ | ✔ | ✔ | ✖ |
| Workspace/project banana | ✔ | ✔ | ✖ | ✖ |
| Members invite/remove | ✔ | ✔ | ✖ | ✖ |
| Organization delete | ✔ | ✖ | ✖ | ✖ |

Permissions code mein ek map hongi (`require_permission("dataset:write")`), taaki baad mein badalna aasaan ho.

### 2.6 File storage
- `StorageBackend` interface (`save`, `open`, `delete`, `path_for`) → abhi `LocalStorage`, Phase 8 mein S3/Azure.
- Path: `storage/{org_id}/{workspace_id}/datasets/{dataset_id}/original.csv`.
- Disk pe **UUID naam** rahega; user ka file name sirf DB metadata mein. Isse Windows ke reserved names (`CON`, `NUL`, `AUX`), lambe paths aur same naam ki do files wali dikkat khatam.
- Cleaned/encoded/scaled files: `.../workflows/{workflow_id}/cleaned.csv` etc.
- **Original dataset kabhi overwrite nahi hoga.**

### 2.7 Config & secrets
- `pydantic-settings` se `Settings` class; app start pe validation (`SECRET_KEY` missing ho to app start hi nahi hoga).
- `.env` git se bahar. `.env.example` mein sirf naam.
- Settings: `DATABASE_URL`, `SECRET_KEY`, `GROQ_API_KEY`, `GOOGLE_API_KEY`, `STORAGE_ROOT`, `FRONTEND_ORIGINS`, `ACCESS_TOKEN_MINUTES`, `REFRESH_TOKEN_DAYS`.

### 2.8 Logging
- JSON logs (`logging` + custom formatter), file `logs/app.log` (rotating), console pe readable.
- Middleware har request ko `X-Request-ID` deta hai; log lines mein `request_id`, `user_id`, `org_id`.

---

## 3. Naya backend structure

```
backend/
  app/
    main.py                 # FastAPI app, middleware, routers
    core/                   # config.py, security.py, logging.py, errors.py
    db/                     # session.py, base.py
    models/                 # SQLAlchemy models (user, organization, workspace, dataset, workflow, audit)
    schemas/                # Pydantic request/response models
    repositories/           # tenant-scoped DB queries
    services/               # auth, dataset, eda, profiling, cleaning, encoding, scaling, storage
    api/v1/                 # auth, organizations, workspaces, projects, datasets, eda, insights, reports, workflows
    agents/                 # aapke maujooda agents + prompts (logic same)
    workflows/              # LangGraph graph + checkpointer
  alembic/                  # migrations
  tests/
  scripts/                  # create_db.ps1, import_legacy_uploads.py
```
Agents/prompts ka **logic nahi badlega**, sirf jagah badlegi.

---

## 4. Database tables (Phase 1)

Sab tables: `id UUID PK`, `created_at`/`updated_at` (`timestamptz`, UTC).

| Table | Main columns | Notes |
|---|---|---|
| `users` | email (unique, lowercase), password_hash, full_name, is_active, last_login_at | |
| `organizations` | name, slug (unique), plan (`free`) | plan column billing ke liye ready |
| `organization_members` | organization_id, user_id, role | unique(org, user) |
| `workspaces` | organization_id, name | unique(org, name) |
| `projects` | organization_id, workspace_id, name, description | |
| `refresh_tokens` | user_id, token_hash, family_id, expires_at, revoked_at, user_agent, ip | |
| `datasets` | organization_id, workspace_id, project_id?, name, original_filename, storage_key, size_bytes, rows?, columns?, created_by | Phase 2 mein versions judenge |
| `workflows` | organization_id, workspace_id, dataset_id, type (`tabular_prep`), status, current_step, error, created_by, started_at, completed_at | `id` = LangGraph `thread_id` |
| `audit_logs` | organization_id?, user_id?, action, resource_type, resource_id, metadata JSONB, ip, request_id | Sirf insert hota hai, update/delete nahi |

---

## 5. API (`/api/v1`)

| Group | Endpoints |
|---|---|
| Auth | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me` |
| Orgs | `GET /organizations`, `GET /organizations/{id}/members`, `POST /organizations/{id}/members`, `PATCH`/`DELETE …/members/{user_id}` |
| Workspaces | `GET/POST /workspaces`, `PATCH/DELETE /workspaces/{id}` |
| Projects | `GET/POST /workspaces/{id}/projects`, `PATCH/DELETE /projects/{id}` |
| Datasets | `POST /datasets/upload`, `GET /datasets`, `GET /datasets/{id}`, `DELETE /datasets/{id}`, `GET /datasets/{id}/preview`, `GET /datasets/{id}/download` |
| EDA / Insights / Report | `GET /datasets/{id}/eda`, `POST /datasets/{id}/insights`, `GET /datasets/{id}/report` |
| Workflows | `POST /workflows` (start), `GET /workflows`, `GET /workflows/{id}`, `POST /workflows/{id}/resume` |

- Active workspace header se jayega: `X-Workspace-ID`.
- List endpoints pe pagination: `?limit=&offset=`, response `{items, total}`.
- Ek jaisa error format: `{"error": {"code", "message", "request_id"}}`.
- Abhi wale `/eda/{name}` jaise name-based routes hat jayenge (ID-based routes aayenge).

---

## 6. Frontend changes
- **Tailwind CSS v4** (`@tailwindcss/vite`), aur maujooda CSS ko components mein migrate karna.
- Pages: Login, Register; app layout mein user menu + workspace switcher.
- `authStore` (Zustand): access token memory mein, `/auth/refresh` se silent refresh, 401 aaye to ek baar refresh karke retry.
- Protected routes (`<RequireAuth>`), viewer role ke liye upload/run buttons disable.
- API calls ID-based ho jayengi.

---

## 7. Windows compatibility risks

| # | Risk | Asar | Mitigation |
|---|---|---|---|
| 1 | psycopg async + `ProactorEventLoop` | App crash | Sync driver + threadpool (2.1, 2.2) |
| 2 | **Is machine pe PostgreSQL 18 `0.0.0.0:5432` pe sun raha hai** (saare network interfaces) | DB network pe khula ho sakta hai | `postgresql.conf` mein `listen_addresses = 'localhost'`, `pg_hba.conf` mein sirf `127.0.0.1/32` + `scram-sha-256`; Windows Firewall rule check |
| 3 | Purana `env/` venv toota hua hai (Python 3.11 hat gaya) | Backend start nahi hota | Naya `.venv` Python 3.12.10 se |
| 4 | PowerShell `Set-Content`/`Out-File` `.env` ko BOM ke saath likh sakta hai | Pehli key (`DATABASE_URL`) galat padh sakti hai | Scripts mein `-Encoding utf8NoBOM` / Python se likhna; config mein BOM strip |
| 5 | Windows reserved file names, 260-char path limit | Upload fail | UUID storage keys (2.6) |
| 6 | Windows pe khuli file delete/rename nahi hoti | Dataset delete fail | Har file `with` se band; delete pe retry + error log |
| 7 | `uvicorn --workers N` Windows pe `spawn` use karta hai | Memory wali state har worker mein alag | Saari state Postgres mein (checkpointer + tables); rate limiter abhi single-process (Phase 8 mein DB-backed) |
| 8 | Timezone (Windows local IST vs UTC) | Galat timestamps | Hamesha `timestamptz` + UTC; UI mein local time |
| 9 | Package wheels | Compile errors | **Verified:** SQLAlchemy 2.1, Alembic 1.20, psycopg 3.3 (binary), psycopg-pool, langgraph-checkpoint-postgres 3.3, PyJWT, argon2-cffi, pydantic-settings, slowapi, sab ke win_amd64 / pure-Python wheels Python 3.12 ke liye available hain |

---

## 8. Implementation order (chhote commits)

1. Restructure into `app/` + `pydantic-settings` config + logging (behaviour same).
2. DB setup: `scripts/create_db.ps1`, SQLAlchemy models, pehli Alembic migration.
3. Auth: register/login/refresh/logout + tests.
4. Orgs/workspaces/projects + RBAC + tests.
5. Storage abstraction + `datasets` table; EDA/insights/report ID-based aur tenant-scoped.
6. `workflows` table + `PostgresSaver`; pipeline resume-after-restart test.
7. Audit logs + request ID middleware.
8. Legacy import: `uploads/*.csv` → chosen workspace (`scripts/import_legacy_uploads.py`).
9. Frontend: Tailwind, auth pages, workspace switcher, ID-based API.
10. Docs update (README, PROJECT_JOURNEY.md).

## 9. Done kab maana jayega
- [ ] `alembic upgrade head` khaali DB pe chal jaye.
- [ ] User A, user B ka dataset/workflow kisi bhi endpoint se na dekh paye (tests).
- [ ] Pipeline column approval pe ruke → **server restart** → resume → complete (test).
- [ ] Refresh token reuse karne pe session revoke ho (test).
- [ ] Viewer role upload/run na kar paye (test).
- [ ] UI: register → upload → EDA → pipeline → download, sab login ke saath.
- [ ] Saare tests Windows pe `pytest` se pass.

# ML Engine: setup

How to run ML Engine on a Windows machine for development, run it in production, and run the tests. Back to the [README](../README.md).

## First-time setup (PowerShell)

### 1. Python environment

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The text (NLP) agent uses small pretrained models: a MiniLM sentence model and a spaCy name model. After step 2 (the script reads `backend\.env`), download them once with `python -m scripts.download_models` (~110 MB; add `--multilingual` for Hindi or mixed text, ~480 MB more). It fetches pinned versions into `STORAGE_ROOT\model_cache` (`backend\storage\model_cache` by default, or `NLP_MODEL_DIR`) (no symlinks, so no Developer Mode needed) and checks their hashes; the server then works offline. Without them, text runs still work with the word-based (TF-IDF) models only. `--verify` checks an existing copy, `--wheels DIR` installs spaCy models from wheel files you downloaded yourself (for a server without GitHub access).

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

LLM keys (`GROQ_API_KEY`, `GOOGLE_API_KEY`) are read from the project-root `.env` or `backend\.env`. See `backend\.env.example` for every setting. Without any key the agents still run, using their deterministic fallback policies, and the UI marks them as `fallback`.

Keep `STORAGE_ROOT` short (at most 71 characters, for example `D:\aml-storage`): Windows limits paths to 260 characters unless LongPathsEnabled is on, and the app refuses to start when files could exceed that.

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

# terminal 2: the worker runs every workflow (profiling agents, training) in the background
cd backend; .\.venv\Scripts\Activate.ps1
python -m app.worker

# terminal 3
cd frontend
npm install
npm run dev
```

Without a worker, runs stay "Waiting for a worker". More workers can run side by side (on one or several machines that share the database); each job is claimed by exactly one of them. If a worker dies, its job goes back to the queue after `JOB_STALE_SECONDS` (default 120) and another worker continues from the last checkpoint, keeping models that already finished.

Settings for training (in `.env`): `WORKER_CPUS` (CPU threads one job may use; default all but one), `JOB_HEARTBEAT_SECONDS` (10), `JOB_STALE_SECONDS` (120), `TRAINING_BUDGET_CAP_SECONDS` (optional hard cap over the budget the user approves). `STORAGE_ROOT` must be at most 55 characters long so the deepest model file path stays under the Windows 260-character limit (checked at startup).

Experiment tracking (optional): set `MLFLOW_TRACKING_URI`. For a single dev machine a file is enough, e.g. `sqlite:///C:/aml/mlflow.db` (artifacts then go under `STORAGE_ROOT/mlflow`). In production run the MLflow server as its own service from its own venv (`pip install mlflow`, then `mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri postgresql://... --artifacts-destination ...`), never on a public address, and point `MLFLOW_TRACKING_URI` at `http://127.0.0.1:5000`. `MLFLOW_UI_URL` adds a link in the Models page. The app only installs the small `mlflow-skinny` client. If MLflow is down, training still finishes and the live log shows a warning.

Inference limits: `PREDICT_MAX_ROWS` (1000 per JSON request), `PREDICT_FILE_MAX_ROWS` (100000), `PREDICT_FILE_MAX_MB` (50), `MODEL_CACHE_SIZE` (8 loaded models per process).

Open http://localhost:5173 and register. Vite forwards `/api` to the backend, so the browser sees a single origin (IIS will do the same in production). API docs: http://localhost:8000/docs

### 5. Import the old `backend/uploads/*.csv` files (optional)

Register in the app first, then:

```powershell
cd backend
python -m scripts.import_legacy_uploads --email you@example.com
```

Files are copied into your Default workspace. The originals stay where they are, and running the script again skips files it already imported.

## Production on Windows (services, IIS, backups)

For a server, run the API and the worker as Windows services behind IIS, and back up every night. In an elevated PowerShell:

```powershell
.\deploy\windows\install.ps1 -HttpPort 8080 -BackupDir D:\MLEngineBackups   # install
.\deploy\windows\upgrade.ps1 -InstallRequirements                           # after git pull
.\deploy\windows\restore.ps1 -Dest D:\MLEngineBackups -Verify               # check the newest backup
.\deploy\windows\uninstall.ps1                                              # remove (data stays)
```

- The API (uvicorn) listens on 127.0.0.1 only. IIS serves the app and forwards `/api`.
- Backups (database and files) are kept for 7 days.
- Stopping the worker lets the running job finish its current step, and the job then continues later.

Several workers: `install.ps1 -Workers 2 -RemoteWorker`.

To put it on the internet for free with Cloudflare Tunnel, and the settings to change first (HTTPS cookies, sign-up approval, SMTP email, virus scan), see **Going live** in the deploy guide.

Details, options and restore steps: [deploy/windows/README.md](../deploy/windows/README.md).

## Tests

The tests need an empty PostgreSQL database. They reset its schema on every run, so never point them at real data.

```powershell
# one time, as postgres:  CREATE DATABASE aml_test OWNER aml_platform;
$env:TEST_DATABASE_URL = "postgresql+psycopg://aml_platform:<password>@localhost:5432/aml_test"
cd backend
python -m pytest
```

LLM agents are replaced by deterministic fakes, so the tests cost nothing and run offline. Jobs run inline (`RUN_JOBS_INLINE=true`) and the training budget is capped at 3 seconds. The tests cover:

- **Accounts and tenants**: authentication, refresh-token rotation and reuse detection, roles, tenant isolation, sign-up approval, invites, limits.
- **Data**: uploads, EDA, dataset versions, saved profiles, every data quality rule, image ZIP layouts.
- **Agents and approvals**: the LLM gateway and its fallbacks, a hostile LLM that tries to change the target, routing to each lead agent, every approval gate and its validation, retry from a checkpoint.
- **Jobs**: the queue, heartbeats, a dead worker's job requeued, Stop while queued or running, the worker stop.
- **Training**: every lead agent end to end, preprocessing fitted on the training split only, no future data in time-series backtests, test edges and holdout labels hidden in graphs.
- **Remote compute**: Kaggle against an offline fake (encrypted token, isolated helper, only training data uploaded, weights loaded without pickle and scored here) and the local runner (token, claim, requeue, refused results, both paths).
- **Models and API**: the registry, prediction over JSON and CSV, API keys scoped to one model, a tampered model file refused, MLflow tracking that never fails a training, drift.

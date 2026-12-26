# ML Engine

ML Engine is a multi-user machine-learning platform for Windows. Upload a dataset, look at it with automatic EDA and AI insights, then run an agent workflow: agents propose every step (cleaning, features, models), you approve or edit each plan, and the platform trains, compares and serves the models. It runs without Docker or WSL.

```
backend/    FastAPI + SQLAlchemy + LangGraph (Python 3.12)
  app/        api/v1, core, db, models, repositories, services, agents, workflows
  alembic/    database migrations
  scripts/    create_db.ps1, import_legacy_uploads.py
  runner/     the ML Engine runner (searches on the user's own computer)
  tests/      pytest suite (needs a PostgreSQL test database)
frontend/   React + Vite + Tailwind + TanStack Query + Zustand + Recharts
deploy/     windows/: install, upgrade, restart, backup and restore scripts
docs/       PROJECT_JOURNEY.md, phases/PHASE_*_DESIGN.md (one design per phase)
```

## What it does

- **EDA and insights**: a profile of every column, data quality rules, charts and AI insights, each in its own section, also without running a pipeline.
- **One lead agent per kind of data**: a master orchestrator detects the data and hands it to the right lead agent.

| Data | Lead agent | What it does |
|---|---|---|
| Table | Tabular | Cleaning, encoding, scaling and features, then classification, regression or clustering with scikit-learn, XGBoost, LightGBM and CatBoost |
| Timeline | Time series | Frequency, gaps, trend and seasons; backtests ETS, SARIMA, Prophet and lag models against naive baselines; forecasts with 80% / 95% ranges |
| Unusual rows | Anomaly detection | Isolation Forest, LOF, One-Class SVM, ECOD, COPOD and others; you set the cut-off; it explains each flagged row |
| Free text | NLP | Masks personal data; predicts labels with TF-IDF, MiniLM embeddings or fine-tuned MiniLM; finds topics; suggests labels with AI only if allowed |
| Links between things | Graph | Predicts node labels, suggests new links, finds communities |
| ZIP of images | Vision | Checks images and copies, trains on pretrained DINOv2 / ResNet features, optional fine-tuning |

- **You stay in control**: every plan waits for your approval, you choose the models and can set their hyperparameters, and no agent can remove the target or leak test data into training.
- **Training anywhere, scored here**: the heavy part of training can run on your own computer (the ML Engine runner) or on your own Kaggle account (CPU, or a free GPU for neural networks) instead of the server. The hidden test data never leaves the server, and every final score is computed there.
- **Honest results**: a live log, a Stop button, real progress only, a leaderboard scored on hidden test rows, and a recommendation.
- **Models and API**: a model registry (versions, staging, production), MLflow tracking, drift checks, and prediction over an API (JSON or CSV). **Use as API** gives one model its own key and ready-to-paste code.
- **Ready for other people**: organizations, workspaces and roles, sign-up with admin approval, email invites and password reset, limits per organization, and a virus scan of uploads.
- **Production on Windows**: Windows services, IIS, nightly backups and a restore check (see `deploy/windows`).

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

Details, options and restore steps: [deploy/windows/README.md](deploy/windows/README.md).

## Data formats: what to upload

Upload a **CSV** (up to 500 MB) or a **ZIP of images** (up to 2 GB). Datasets from Kaggle or anywhere else work as long as they fit one of these shapes. The ML Pipeline picks the agent from the data itself; you can always change it with **Data type**.

| Data type | File | What it must contain | Example datasets |
|---|---|---|---|
| Table (prediction) | CSV | One row per example and a column to predict (the target) | Titanic, house prices, heart disease |
| Time series | CSV | A date column with regular steps (daily, weekly, monthly ...) and a number column to forecast; optional extra columns, or a column that splits several series (store, product) | Store sales, daily temperature, energy use |
| Unusual rows (anomalies) | CSV | Number and category columns; a yes/no label such as `is_fraud` is optional and only used to check the result, never to train | Credit card fraud, sensor readings |
| Text (NLP) | CSV | One or more free-text columns (reviews, tickets, emails); a label column to predict, or none to find topics | IMDB reviews, SMS spam, support tickets |
| Graph | CSV of links, plus an optional CSV of nodes | Links: two columns holding the ids at each end (`source` / `target`, `sender_id` / `receiver_id`), optional weight and time. Nodes (a second upload): a unique id column that matches the link ids, plus node columns and an optional label | Social networks, citations, money transfers |
| Images | ZIP | **One folder per class**: `cats/1.jpg`, `dogs/2.png` ... Also understood: shared top folders (`archive/Data/`), **split folders** `train/`, `val/`, `test/` with the class folders inside them, and a **labels CSV** in the ZIP (a column naming the image by path, file name or file name without extension, plus a label column; optional split and `is_aug` columns). File names with `aug` and an `is_aug` column mark **augmented copies**. All images in one folder and no labels CSV = no labels: you get groups and odd images instead. jpg, png, bmp, webp, gif, tiff; up to 20,000 images, 3 GB unzipped, 25 megapixels each | Cats vs dogs, flowers, plant disease, grocery products |

Things to fix before uploading:

- **A ZIP that holds a CSV** (as many Kaggle downloads do): unzip it and upload the CSV. Any ZIP is read as images.
- **Images with `train/`, `val/`, `test/` folders, a labels CSV or augmented copies**: upload the ZIP as it is. The **Images: preparation** approval then shows what was found: augmented copies are dropped by default (copies on both sides of the split would inflate the score), images longer than 1,024 px are shrunk in a new version, and you choose the hidden test: the platform's own split (default) or the dataset's own `test/` split.
- **A ZIP with another ZIP inside**: unzip the inner one first.
- **A CSV over 500 MB or an image ZIP over 2 GB**: upload a sample.
- **Several CSV files**: upload each one; only graph data uses two (links and nodes).
- **A CSV that only lists image file names**: it is refused with advice, because the images themselves are needed (upload the ZIP).
- **The dataset's licence**: check it on the source page before any commercial use.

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

## Sections

| Section | What it does | Uses LLM |
|---|---|---|
| Datasets | Upload, list, delete (trash icon on each dataset, confirmed in place; refused while a pipeline on it is still running); a version history per dataset (v1 = original upload, later versions = pipeline outputs); preview, download as CSV or Parquet, compare two versions | No |
| Automatic EDA | Overview, rule-based insights, per-column distributions, missing values, correlation heatmap, target analysis | No |
| AI Insights | First says what kind of data this is (table, time series, text, network) and why, then a Summary Agent explanation written for that kind, with what you can do next. Each dataset and version gets its own insights | Gemini |
| Data Quality | Rule-based quality report: score, findings by severity, affected rows, fix suggestions, target leakage checks | No |
| Profile Report | Full YData profiling HTML report | No |
| ML Pipeline | Orchestrator → Tabular Lead Agent: profiler, quality, column roles, problem identification → **your review (target + columns)** → missing values ∥ outliers → cleaning plan → **your approval** → cleaning → encoding plan → **your approval** → encoding → scaling plan → **your approval** → scaling → feature engineering → model selection (dataset complexity profile + rules shortlist) → **your training approval (models, metric, budget, folds, features)** → training (cross-validation + Optuna, successive halving, within the budget) → holdout evaluation, saved models, feature importance → recommendation → report. Live log and leaderboard while it runs, Stop at any time (finished models are kept), retry from checkpoint | Groq (Gemini as fallback provider) |
| ML Pipeline: time series | Chosen automatically for data with a regular date column (or pick **Data type: Time series**). Time-Series Lead Agent: timeline and target → **your review (value to forecast, horizon, one series or all combined)** → analysis (frequency, gaps, trend, seasonality, stationarity, unusual values) → cleaning plan → **your approval** → regular gap-free series saved as a new version → model selection → **your training approval (models, metric, budget, backtest windows)** → rolling-origin backtest + Optuna → holdout check on the last `horizon` points → forecast chart with 80% / 95% ranges → recommendation | Groq (Gemini as fallback provider) |
| Approvals | Every question any run is waiting on (with a count in the sidebar): approve as proposed, edit the plan (validated by the same rules as agents), or reject; full history of who decided what. Open questions expire after 7 days | No |
| Notifications | A tab inside **Approvals** (a dot in the sidebar when something is unread): run completed / failed / cancelled, approval needed, with a link to the run | No |
| ML Pipeline: anomalies | Pick **Data type: Find unusual rows** (never chosen automatically; a rare yes/no column such as `is_fraud` only makes it a suggestion). Anomaly Detection Lead Agent: columns and optional label → **your review (columns, label for checking only, expected share)** → preparation plan (missing values, categories, scaling, log of skewed columns) → **your approval** → detector selection by data size → **your training approval** → training (with a label: PR-AUC on folds + Optuna, 30% holdout; without: stability over subsamples, no tuning) → **your cut-off on the score histogram** → every row scored, new version with `anomaly_score` and `is_anomaly`, the most unusual rows with reasons → recommendation | Groq (Gemini as fallback provider) |
| ML Pipeline: text (NLP) | Chosen automatically when free text is the main content (or pick **Data type: Text**). NLP Lead Agent: text columns, possible labels and language → **your review (task: predict a label, predict a number, find topics, or label with AI help; text columns; other columns that help; language model)** → cleaning plan (HTML, links, emails, phones, names masked; duplicates removed, always for prediction) → **your approval** → cleaned text as a new version → then one of: model selection → **your training approval** (TF-IDF + Logistic Regression / SVM / Naive Bayes / Ridge, MiniLM embeddings + Logistic Regression / Ridge / LightGBM, fine-tuned MiniLM) → training with cross-validation, 20% holdout, words each model relies on, its most confident mistakes, typical texts per label; or topics (K-Means for 3-15 topics, silhouette) → **your choice of topic count and names**; or AI labelling (needs **AI data sharing** on: 200 masked texts labelled by the LLM) → **you check the labels** → model trained on your labels only → every row labelled (`label_source` human / model) | Groq (Gemini as fallback provider); text rows only when the workspace allows it |
| ML Pipeline: graph | Chosen automatically when two columns are the ends of links and share their ids (`sender_id` / `receiver_id`, `source` / `target`; suggested for pairs like `member_a` / `member_b`), or pick **Data type: Graph**. Graph Lead Agent: edge columns, weight, time, direction, node tables in the workspace whose ids match → **your review (task: predict node labels, suggest new links, or find communities; node table and its columns; label)** → preparation plan (self-loops, merged duplicates, weights, lonely nodes, largest part only) → **your approval** → cleaned edges as a new version → then one of: model selection → **your training approval** → node prediction (20% of labelled nodes hidden for the test) or link prediction (10% newest links hidden before anything is computed), with a picture of the graph, the most confident mistakes and every node labelled (`label_source` known / model) or the top 10 new links per active node; or communities (Louvain at 6 levels of detail, modularity) → **your choice of split and names**, traits from the node table, important nodes and bridges | Groq (Gemini as fallback provider); never node ids, only column names and aggregates |
| ML Pipeline: images | Chosen automatically for a ZIP of images. Vision Lead Agent: images, classes, broken files, exact and near copies → **your review (task: classify by folder, or find groups; classes to keep; pretrained models DINOv2-small / ResNet-18)** → **your preparation plan (augmented copies, shrink large images, the platform's or the dataset's test split)** → broken images, copies and augmented copies removed, large images shrunk, a new version → pretrained features computed once (copies of one picture always stay on one side of every split) → **your training approval** (Logistic Regression or LightGBM on each model's features on CPU, or a fine-tuned model on your Kaggle GPU) → cross-validation, 20% hidden test, per-class scores, thumbnails of the mistakes; or groups (K-Means, silhouette) and odd images → **your choice of group count and names** | No (images never go to an LLM) |
| Compute | **Your computer**: download the ML Engine runner (ZIP with `setup.ps1`), add a runner (its token is shown once, only its hash is stored; on your computer it is kept with Windows DPAPI), see which runners are online. On a tabular or forecasting training approval, **Run on: My computer** sends the hyperparameter search there: only the training rows (for a forecast: the series before its hidden last points) go out, only the chosen settings and their CV scores come back, every setting is checked against the model's search space, and the final fit and the holdout score run on this server. **Kaggle**: connect your own Kaggle account (API token, checked with Kaggle, stored encrypted with Windows DPAPI, never shown again) for **Kaggle GPU** (graph neural networks, fine-tuned text and image models) and **Kaggle CPU** (tabular and forecasting searches, same rules as your computer; Prophet stays on the server). An admin turns on **Remote GPU** per workspace; Kaggle runs need a consent tick and are deleted from your account afterwards. The leaderboard shows **Searched on your computer · scored here**, **Searched on Kaggle CPU · scored here** or **Kaggle GPU · re-scored here** | No |
| Team & usage | Invite people to your organization by email (a one-time link, valid 7 days), members and their roles, open invites; how much of the organization's limits is used (storage, runs in the last 24 hours, trainings running now, API calls) | No |
| Platform admin | Only for platform admins. **Accounts**: approve or reject new sign-ups (they get an email). **System**: workers alive, jobs running and waiting, failed jobs, free disk, database size, last backup, and every organization's usage | No |
| Models | Registry of trained models: versions, stages (staging, production, archived), model card (input columns, metrics, libraries), download; **Try it** form, batch CSV predictions, code snippet (forecasting models: **Forecast** N steps ahead with a chart; anomaly models: score 0-1, flag and reasons per row; text models: a text box, the label and the words that pushed it, or the topic name; graph models: a node id and its label, or a node's top new links and a pair score); API keys for your own systems, for one model or all (admins); **Use as API** on the training leaderboard sets it all up in one step; **Drift** tab: compares new data (a dataset, or the prediction inputs kept when **Keep prediction inputs** is on) with the training data, column by column (KS / Wasserstein for numbers, chi-square / Jensen-Shannon for categories, PSI) | No |

## API (`/api/v1`)

Every route except `/auth/*` and `/health` needs `Authorization: Bearer <token>`. Optional `X-Organization-ID` and `X-Workspace-ID` headers choose the active organization and workspace; without them the defaults are used.

| Group | Endpoints |
|---|---|
| Auth | `GET /auth/config`, `POST /auth/register` (`202` while waiting for approval), `/auth/login`, `/auth/refresh`, `/auth/logout`, `GET /auth/me`, `POST /auth/forgot-password`, `/auth/reset-password`, `GET /auth/invites/{token}`, `POST /auth/invites/accept` |
| Invites | `GET/POST /organizations/{id}/invites` (needs SMTP), `DELETE /organizations/{id}/invites/{invite_id}` |
| Usage and platform admin | `GET /usage`, `GET /admin/accounts?status=`, `POST /admin/accounts/{id}/approve`, `/reject`, `GET /admin/system` |
| Organizations | `GET /organizations`, `GET/POST /organizations/{id}/members`, `PATCH/DELETE /organizations/{id}/members/{user_id}` |
| Workspaces | `GET/POST /workspaces`, `PATCH/DELETE /workspaces/{id}` (`name`, `llm_data_sharing`, `remote_compute`: admins only), `GET/POST /workspaces/{id}/projects`, `PATCH/DELETE /projects/{id}` |
| Datasets | `POST /datasets/upload`, `GET /datasets`, `GET/DELETE /datasets/{id}` |
| Versions | `GET /datasets/{id}/versions`, `/versions/compare?a=&b=`, `/versions/{n}`, `/versions/{n}/preview`, `/versions/{n}/download?format=csv\|parquet` |
| Analyses (saved per version; `version` defaults to the latest) | `GET /datasets/{id}/profile?version=&target=` (EDA), `/quality?version=&target=`, `/report?version=`, `POST /datasets/{id}/insights?version=`, `POST /datasets/{id}/versions/{n}/refresh` |
| Deprecated | `GET /datasets/{id}/preview`, `/download` (v1), `/eda` |
| Workflows | `POST /workflows` (`version`, `target_column`, `modality` optional; no version = the newest version that can start a run, graph result tables skipped), `GET /workflows`, `GET /workflows/{id}`, `GET /workflows/{id}/agents`, `POST /workflows/{id}/resume` (approves the current question; kept for older clients), `POST /workflows/{id}/retry`, `POST /workflows/{id}/cancel` (stops a queued or running run too), `GET /workflows/{id}/artifacts/{cleaned\|encoded\|scaled\|ts_cleaned\|anomaly_scored\|text_prepared\|text_labeled\|text_topics\|graph_prepared\|graph_nodes\|graph_links}`, `GET /workflows/{id}/events?after=` (live log), `GET /workflows/{id}/models` (leaderboard), `GET /workflows/{id}/models/{algorithm}/download` (fitted pipeline, joblib) |
| Runners (your own) | `GET/POST /runners` (`{"name"}`; the token is returned once), `DELETE /runners/{id}`, `GET /runners/download` (the runner ZIP). Called by the runner with `X-Runner-Token`: `POST /runner/hello`, `POST /runner/claim` (`204` = no work), `GET /runner/tasks/{id}/data`, `POST /runner/tasks/{id}/progress` (answers `{"cancel"}`), `POST /runner/tasks/{id}/finish`. Tabular and forecast training plans: `where: {"lightgbm": "local" \| "kaggle"}` (forecasts: `{"ts_lightgbm_lags": "local"}`) |
| Connected accounts (your own) | `GET /me/connections`, `PUT /me/connections/kaggle` (`{"token"}`, or `{"username", "key"}` for an old kaggle.json; checked with Kaggle; never returned), `POST /me/connections/kaggle/check`, `DELETE /me/connections/kaggle`. Graph training plan: `where: {"graph_sage": "kaggle"}` + `remote_consent: true` |
| Notifications | `GET /notifications?unread_only=`, `POST /notifications/read` (`ids`, or none = all) |
| Models | `GET/POST /models` (register `workflow_id` + `algorithm` + `name`; same name = new version), `GET /models/{id}`, `GET /models/{id}/usage`, `GET /models/{id}/drift?source=dataset|predictions&dataset_id=&dataset_version=`, `POST /models/{id}/versions/{n}/stage`, `GET /models/{id}/versions/{n}/card`, `/download`, `GET /tracking/status` |
| Inference (user token or `X-API-Key`) | `POST /models/{id}/predict?version=` (`{"records": [...]}`; no version = production), `POST /models/{id}/predict-file?version=` (CSV in, CSV with predictions out), `POST /models/{id}/forecast?version=` (forecasting models: `{"horizon": N}`, up to 3x the trained horizon, with 80% / 95% ranges). Graph models: `{"node": id}`, `{"source": id, "k": 10}` or `{"source": id, "target": id}`; a node the model never saw = `400 unknown_node` |
| API keys | `GET/POST /api-keys` (`{"name", "expires_days", "model_id"}`; with `model_id` the key can call that model only, otherwise every model of the workspace), `DELETE /api-keys/{id}` (the key is shown once; only its hash is stored). A key used on another model gets `403` |
| One-step API (admins) | `POST /models/quick-api` (`{"workflow_id", "algorithm", "name", "expires_days"}`): registers the trained model (or reuses its registration), makes it the production version and returns a key for this model only, the endpoint and an example body |
| Approvals | `GET /approvals?status=pending\|approved\|rejected\|cancelled\|expired\|all`, `GET /approvals/{id}`, `POST /approvals/{id}/decision` (`action`: approve \| reject, `plan`, `columns_to_remove`, `target_column`, `comment`); an invalid plan edit returns `400 invalid_plan` with `details` |

Errors always have the same shape: `{"error": {"code", "message", "request_id"}}`. Limits answer `413 storage_quota`, `429 daily_run_limit` or `429 api_key_rate_limit` (with `Retry-After`).

An analysis is computed the first time it is opened for a version and then read from the database. Files above `PROFILE_INLINE_MAX_MB` (25 MB) are analysed by the worker: the request answers at once with `status: running` (the report: `202`) and the UI checks again every 2 seconds.

## Roles

| | owner | admin | member | viewer |
|---|---|---|---|---|
| View datasets, EDA, workflows | ✔ | ✔ | ✔ | ✔ |
| Upload, run and approve pipelines | ✔ | ✔ | ✔ | |
| Manage workspaces, projects, members | ✔ | ✔ | | |
| Change owners | ✔ | | | |
| Register models, staging, predict | ✔ | ✔ | ✔ | |
| Production / archive a model, API keys | ✔ | ✔ | | |

# ML Engine: API and roles

The REST API under `/api/v1` and what each role may do. Interactive docs run at `http://localhost:8000/docs`. Back to the [README](../README.md).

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
| Workflows | `POST /workflows` (`version`, `target_column`, `modality` optional; no version = the newest version that can start a run, graph result tables skipped), `GET /workflows`, `GET /workflows/{id}`, `GET /workflows/{id}/agents`, `POST /workflows/{id}/resume` (approves the current question; kept for older clients), `POST /workflows/{id}/retry`, `POST /workflows/{id}/cancel` (stops a queued or running run too), `GET /workflows/{id}/artifacts/{cleaned\|encoded\|scaled\|ts_cleaned\|anomaly_scored\|text_prepared\|text_labeled\|text_topics\|graph_prepared\|graph_nodes\|graph_links}`, `GET /workflows/{id}/events?after=` (live log), `GET /workflows/{id}/models` (leaderboard), `GET /workflows/{id}/models/{algorithm}/download` (fitted pipeline, joblib), `GET /workflows/{id}/models/{algorithm}/export` (notebook ZIP), `GET /workflows/{id}/models/{algorithm}/fix` (Fix & retrain preview: direction, new settings, the fit before), `POST /workflows/{id}/models/{algorithm}/fix` (approver; starts the new run, returns it; the run's `fix_of` shows the fit before and after). Tabular training plan: `imbalance` = `{"strategy": "auto"|"class_weight"|"smote"|"undersample"|"none", "threshold": bool}` (classification; threshold for two classes); the approval payload's `imbalance_info` has the class balance and the suggestion. Classification `test_metrics` include `per_class` (precision, recall, F1, rows per class) and, when tuned, `threshold` (cut-off, metric at 0.5 and at the cut-off, recall/precision curve). The leaderboard's `details.fit` holds the fit check (verdict `ignores_small_class` too): `train`, `cv`, `test`, `baseline`, `gap`, `verdict` (`overfitting` / `underfitting` / `good` / `baseline` / `not_measurable` / `unknown`), `message`, `advice`, and `curve` for the best model |
| Runners (your own) | `GET/POST /runners` (`{"name"}`; the token is returned once), `DELETE /runners/{id}`, `GET /runners/download` (the runner ZIP). Called by the runner with `X-Runner-Token`: `POST /runner/hello`, `POST /runner/claim` (`204` = no work), `GET /runner/tasks/{id}/data`, `POST /runner/tasks/{id}/progress` (answers `{"cancel"}`), `POST /runner/tasks/{id}/finish`. Tabular and forecast training plans: `where: {"lightgbm": "local" \| "kaggle"}` (forecasts: `{"ts_lightgbm_lags": "local"}`) |
| Connected accounts (your own) | `GET /me/connections`, `PUT /me/connections/kaggle` (`{"token"}`, or `{"username", "key"}` for an old kaggle.json; checked with Kaggle; never returned), `POST /me/connections/kaggle/check`, `DELETE /me/connections/kaggle`. Graph training plan: `where: {"graph_sage": "kaggle"}` + `remote_consent: true` |
| Notifications | `GET /notifications?unread_only=`, `POST /notifications/read` (`ids`, or none = all) |
| Models | `GET/POST /models` (register `workflow_id` + `algorithm` + `name`; same name = new version), `GET /models/{id}`, `GET /models/{id}/usage`, `GET /models/{id}/drift?source=dataset|predictions&dataset_id=&dataset_version=`, `POST /models/{id}/versions/{n}/stage`, `GET /models/{id}/versions/{n}/card`, `/download`, `/export` (notebook ZIP: model, its code, `requirements.txt`, pretrained models, `example.ipynb`), `GET /tracking/status` |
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

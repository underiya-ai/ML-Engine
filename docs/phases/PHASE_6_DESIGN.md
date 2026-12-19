# Phase 6 Design: Experiment aur Model Management

> Status: ✅ Implemented (19 Dec 2026)
> Branch: `phase-6-model-management` (Phase 5 ke upar)

## 1. Goal

Phase 5 ke baad har workflow ka ek leaderboard aur `.joblib` files hain, lekin:
- model ko naam dekar "rakhne" ka tareeka nahi (registry nahi),
- trained model se prediction lene ka koi API nahi,
- experiments ka MLflow mein record nahi.

Phase 6 ye teeno deta hai: **MLflow tracking → Model Registry → Export → Inference API (+ API keys)**.

## 2. Architecture faisle

| # | Faisla | Kyun |
|---|---|---|
| 1 | **Registry apne Postgres mein** (`registered_models`, `model_versions`). MLflow sirf experiment tracking. | MLflow mein tenant (organization) ka concept nahi. Registry pe har query `organization_id` se filter honi chahiye, jaise baaki app mein. Source of truth ek jagah rahe. |
| 2 | **MLflow optional aur best-effort.** `MLFLOW_TRACKING_URI` set ho to har trained model ek MLflow run banta hai (params, CV score, holdout metrics, model file). Set na ho to tracking band, aur UI saaf bolta hai "MLflow not configured". MLflow fail ho to training fail nahi hoti, sirf warning event. | Tracking side-system hai; uske down hone se customer ka training kaam nahi rukna chahiye. |
| 3 | **App mein `mlflow-skinny` (client only).** MLflow server alag venv mein alag Windows Service (Phase 8), sirf `127.0.0.1` pe. | Full `mlflow` app mein Flask, docker-py, graphene jaise ~20 extra packages laata. Spec: "MLflow as an independently managed service", "do not expose MLflow publicly". |
| 4 | **Global `mlflow.set_tracking_uri` nahi, `MlflowClient(tracking_uri=...)`.** | Fluent API global state hai; worker mein kai jobs/threads pe galat run mein log ho sakta hai. |
| 5 | **Register = file copy.** Version ki `.joblib` registry ke apne folder mein copy hoti hai + SHA-256 DB mein. | Workflow delete ho jaye to bhi registered model chalta rahe. SHA-256 se load se pehle tamper check (joblib = pickle = code execution, isliye sirf apni, verified files load hoti hain). |
| 6 | **Stages:** `none → staging → production → archived`. Ek model ka ek hi production version (partial unique index). Naya production purane ko apne aap `archived` karta hai, ek transaction mein. | Standard model lifecycle; DB constraint galti ko impossible banata hai. |
| 7 | **Production/Archive sirf admin (`model:deploy`).** Register, staging aur predict member (`model:write`, `model:predict`). | Live traffic badalna bada faisla hai. |
| 8 | **Model file mein ab feature plan + input schema.** Raw input row pe wahi feature engineering lagti hai jo training mein lagi; phir saved pipeline (impute/encode/scale/model). | Training-serving skew na ho. Client ko engineered columns (jaise `Fare_per_Age`) bhejne ki zaroorat nahi. |
| 9 | **Inference:** `POST /models/{id}/predict` (JSON, max 1000 rows) aur `/predict-file` (CSV upload → CSV with predictions, max 100k rows). Version na diya to production version. | Online aur batch, dono common use case. |
| 10 | **API keys** per workspace (`aml_...`), sirf `predict` scope. DB mein sirf SHA-256 hash; key ek hi baar dikhti hai; revoke + optional expiry; `last_used_at`. | Bahari systems JWT login nahi karte. High-entropy key ke liye SHA-256 kaafi hai (password ki tarah Argon2 ki zaroorat nahi), aur lookup fast rehta hai. |
| 11 | **Loaded model cache** (process mein LRU, 8 models), key = version id + sha256. | Har request pe disk se unpickle slow hai. |
| 12 | **Har prediction request ka chhota record** (`prediction_requests`: version, rows, latency, kaun). Input data save nahi hota. | Phase 8 monitoring/drift ki neev, aur usage-based billing ke liye count. |
| 13 | **Library version check.** Version banate waqt sklearn/xgboost/lightgbm/catboost ke versions save; load pe alag hon to response mein warning. | Pickle alag library version pe galat chal sakta hai. |

## 3. Naye tables

- `registered_models`: id, organization_id, workspace_id, name (workspace mein unique), description, problem_type, created_by.
- `model_versions`: model_id, version (model mein unique), workflow_id (SET NULL), algorithm, artifact_key, sha256, metric, cv_mean, cv_std, test_metrics, signature (input schema, target, classes), library_versions, stage, mlflow_run_id, created_by.
- `api_keys`: workspace, name, prefix (dikhane ke liye), key_hash (unique), scopes, last_used_at, expires_at, revoked_at.
- `prediction_requests`: model_version_id, rows, latency_ms, source (`user`/`api_key`), user_id/api_key_id.
- `model_candidates.mlflow_run_id` (naya column).

## 4. API

| Method | Path | Kaam |
|---|---|---|
| POST | `/models` | Workflow ke trained model ko register (naam pehle se hai to naya version) |
| GET | `/models`, `/models/{id}` | List, versions ke saath detail |
| POST | `/models/{id}/versions/{v}/stage` | Stage badlo |
| GET | `/models/{id}/versions/{v}/card` | Model card (schema, metrics, data, libraries, use karne ka code) |
| GET | `/models/{id}/versions/{v}/download` | `.joblib` export |
| POST | `/models/{id}/predict` | JSON prediction (JWT ya `X-API-Key`) |
| POST | `/models/{id}/predict-file` | CSV batch prediction |
| GET/POST/DELETE | `/api-keys` | Keys banao/dekho/revoke (admin) |
| GET | `/tracking/status` | MLflow on hai ya nahi |

## 5. Windows risks

| Risk | Kya kiya |
|---|---|
| MLflow file store MLflow 3 mein maintenance mode | Dev/test ke liye `sqlite:///...`, production mein MLflow server (Phase 8). Test se check kiya. |
| `mlflow` import ~7 s | Lazy import, sirf jab tracking on ho. |
| sqlite file lock (kai processes) | Dev ke liye theek; production mein HTTP server URI. |
| Model file paths lambe | Registry key chhoti: `{org}/{ws}/models/{model}/v{n}.joblib`. |

## 6. Kya nahi (baad ke phases)

- Real-time drift aur Evidently reports → Phase 8.
- Per-key rate limit aur quota → Phase 8/9.
- GPU / alag inference servers → future.

## 7. Implementation ke baad (19 Dec 2026)

**Tests:** 9 naye (`tests/test_registry.py`), poora suite 100 pass. `alembic check` saaf; migration upgrade → downgrade → upgrade chala.

**Live run** (asli server, train.csv, MLflow sqlite):
- Training 26 s, dono models MLflow mein log hue (parent run + har model ka child run, model file artifact ke saath).
- LightGBM register → production → API key se 5 rows predict: 5/5 sahi, ~50-60 ms (cache ke baad).
- 891 rows ka CSV batch predict chala; `usage` endpoint ne 3 requests / 901 rows dikhaye.

**Design se badlaav:**

| Design | Asal mein | Kyun |
|---|---|---|
| — | Archived version pe predict `409 version_archived` | Retire kiya model galti se traffic na le |
| — | API key se registry padhna mana (sirf predict) | Key leak ho to bhi model files/schema nahi milte |
| — | `/models/{id}/usage` endpoint | Requests, rows, average latency per version (billing/monitoring ki neev) |

**UI:** naya Models page (Registry + API keys tabs, Try it form, Batch CSV, Model card, Use from code), leaderboard pe Register button. Saath mein poore app ka design saaf kiya: sidebar 3 steps mein (Understand data → Build model → Use model) icons ke saath, halke cards, padhne layak tables, aur har page ka subtitle seedhi bhasha mein. Headless Edge screenshots se check kiya.

**Bug mila aur theek kiya:** frontend `api.js` mein registry ka `models()` naya function purane `models(runId)` (leaderboard) ko overwrite kar raha tha (JS object mein duplicate key, koi error nahi). Screenshot mein khaali leaderboard se pakda; naam `registryModels` kiya.

**Naya naam aur colours:** UI ab **ML Engine** kehlata hai. Logo apna original SVG hai (`components/Logo.jsx`): neeche blue, upar yellow aur green seedhiyan, aur ek red ball, matlab data seedhiyan chadh ke model banta hai. Colours user ki di hui image se liye: blue `#2d6be4`, red `#e8333c`, green `#22a447`, yellow `#f5b400`, purple `#8b5cf6`, pink `#d6478a`. Text hamesha dark rehta hai; rang sirf fills, icons aur pattiyon mein (yellow text white pe padha nahi jaata). Sidebar ke 3 steps blue/green/red, stat cards pe rangeen upar wali patti, aur ek favicon.

# Project Journey: ML Engine

Ye document batata hai ki project ab tak **step-by-step kaise bana**: har chhota kaam, kis file mein, aur kaunsi technology kyun use hui.
Ye git history (23 commits, 11 Aug 2026 → 23 Aug 2026) aur code padh kar likha gaya hai.

---

## Tech stack jo aapne use kiya

| Kaam | Tool / Library | Kahan use hua |
|---|---|---|
| API server | **FastAPI** + **Uvicorn** | `main.py`, `api/*` |
| File upload | `UploadFile` + **python-multipart** | `service/upload_service.py` |
| Data handling | **pandas**, **NumPy** | profile, cleaning, encoding, scaling |
| Auto HTML report | **ydata-profiling** | `service/profiling_service.py` |
| Agent workflow | **LangGraph** (`StateGraph`, `interrupt`, `MemorySaver`) | `controller/graph.py` |
| LLM | **LangChain** + **Groq** (`openai/gpt-oss-120b`) + **Gemini** (`gemini-3-flash-preview`) | `utils/llm.py` |
| Structured output | **Pydantic** models | `schema/state.py` |
| Encoding / Scaling | **scikit-learn** (`OneHotEncoder`, `OrdinalEncoder`, `LabelEncoder`, `StandardScaler`, `RobustScaler`, `MinMaxScaler`, `MaxAbsScaler`) | categorical + scaling executors |
| Secrets | **python-dotenv** (`.env` file) | `utils/config.py` |

**Main design idea:** **LLM sirf plan banata hai, Python code us plan ko execute karta hai.**
Har stage ke do hisse hain: *Plan Agent* (LLM, JSON deta hai) → *Executor* (pandas/sklearn, deterministic).
Isse LLM kabhi data ko seedha nahi chhoota, aur result reproducible rehta hai.

---

## Timeline: chhote-chhote kaam

### Day 1 (11 Aug): Foundation
1. **`6a6232b` Initial project setup**: `.gitignore` aur ek starting `main.py` banaya.
2. **`b3b685b` Upload service**: `service/upload_service.py` banaya.
   - Sirf `.csv` allow, baaki pe `HTTP 400`.
   - File ko **1 MB ke chunks** mein `uploads/` folder mein save kiya (`while chunk := await file.read(1024*1024)`), taaki badi file RAM na bhar de.
   - `Agents/`, `service/`, `tools/` folders aur `requirements.txt` banaye.
3. **`fb0232b` Profiling service**: `service/profiling_service.py`: **ydata-profiling** se poori HTML report (`ProfileReport(df, explorative=True)`), jo `uploads/reports/` mein save hoti hai. Pehla `api/file_api.py` bhi bana.

### Day 2–3 (12–13 Aug): Apna Profile Extractor
4. **`2e64120`** `schema/state.py` + `service/profile_extractor.py` banaye.
   ydata ki HTML report LLM ko nahi di ja sakti, isliye aapne **khud ka structured profile** banaya:
   rows/columns, dtypes, numerical vs categorical columns, missing count + %, unique values, duplicates.
5. **`a3b7a8d` Structure fix**: sab kuch `backend/` folder mein shift kiya, `backend/main.py` bana, root ka `main.py` hataya.
6. **`95619e6`** Profile extractor mein add kiya:
   - **Statistics**: mean, median, min, max, std, q25, q75
   - **Skewness**
   - **Outliers (IQR method)**: `Q1 − 1.5·IQR` se `Q3 + 1.5·IQR` ke bahar wali values
   - **Pearson correlation** pairs
   - **Alerts**: >50% / >10% missing, high skew, duplicates
   - `safe_number()`: numpy values ko JSON-safe banana (NaN → `None`)
   - Pehla LLM prompt: `prompts/summary_agent_prompt.py`

### Day 4 (14 Aug): Agents + LangGraph
7. **`9798dd1`, `36fefa6`**: `Agents/summary_agent.py`, `Agents/profile_extractor_agent.py`, `Agents/profiling_report_agent.py`.
   `utils/config.py` (`.env` se `GROQ_API_KEY`, `GOOGLE_API_KEY`) aur `utils/llm.py` (Groq + Gemini clients).
8. **Summary Agent**: Gemini ko `with_structured_output(SummaryState)` diya, taaki answer hamesha fixed Pydantic format mein aaye (dataset summary, data quality, outlier/missing/correlation insights, cleaning recommendations).
9. **`d13e209`**: **`controller/graph.py`**: pehla **LangGraph `StateGraph`** bana. `MLState` (TypedDict) poore pipeline ki shared memory hai. Report ke liye alag route `api/profile_report_api.py` (`/reports/{report_name}`): report pehle se ho to wahi do, warna generate karo.
10. **`928877b`, `c4aa818`**: report API polish + **Cleaning Agent** (`Agents/cleaning_agent.py`, `prompts/cleaning_prompt.py`). LLM sirf allowed actions mein se choose karta hai (`fill_missing`, `handle_outliers`, `transform_skewness`, …), Pydantic `Literal` se validate.

### Day 5 (15 Aug): Cleaning execution
11. **`0a6fc0f`**: **`service/cleaning_service.py`** + `Agents/cleaning_executor_node.py`. Plan ke har action ko pandas se execute kiya:
    - fill missing (mean/median/mode/constant), drop duplicates, drop missing rows
    - dtype convert (numeric/datetime), text strip
    - outliers → **IQR clip**, skewness → **log1p** (sirf non-negative values pe)
    - Har change aur warning ka record, cleaned file `uploads/cleaned/` mein
12. **`0481784`**: Groq ke saath structured output ka issue aaya. Fix: Groq se **plain JSON** maanga aur `json.loads` kiya.

### Day 6–7 (16–17 Aug): Column roles + Human-in-the-loop
13. **`c221d73`**: **Column Identifier Agent**: har column ka *role* (identifier, entity_identifier, numerical_feature, categorical_feature, datetime, text, boolean, constant) + confidence + reason. Important rule: "high cardinality ka matlab ID nahi hota", "numeric dtype ka matlab numeric feature nahi hota".
14. **`ff364ba`**: Cleaning prompt ko roles ke hisaab se update kiya: identifiers pe outlier/skew operations nahi, aur **koi column automatically drop nahi**.
15. **`5c7fe10`**: **Human-in-the-loop**: graph mein `human_column_selection` node, jo LangGraph **`interrupt()`** se ruk jata hai. 2 APIs bani:
    - `POST /files/upload`: graph chalao, column selection pe ruk jao, `thread_id` return karo
    - `POST /files/continue`: `Command(resume=selected_columns)` se wahi graph aage chalao
    - `MemorySaver` checkpointer `thread_id` ke basis pe state yaad rakhta hai.
16. **`d6e4333`**: cleaning executor fix.

### Day 8–10 (21–23 Aug): Encoding + Scaling
17. **`459aed0`**: **Categorical Plan Agent** (Gemini): one_hot / ordinal / label / frequency / binary / keep, rules ke saath (low cardinality → one-hot, high → frequency, ticket jaise codes pe label encoding nahi).
18. **`37a1343`, `bbff0fe`**: **Categorical Handling executor**: sklearn encoders se actual encoding, output `uploads/encoded/`.
19. **`ae8bdf8`**: **Scaling Plan Agent**: standard / robust / minmax / maxabs / keep. Outliers zyada hon to robust; IDs, target, one-hot columns scale nahi.
20. **`2c56328`**: scaling plan node graph mein joda.
21. **`8eb7866`**: **Scaling executor** (`service/scaled_executor_service.py`), output `uploads/scaled/`.

**Final graph (aapka):**
```
START → profile_extractor → summary_agent → column_identifier → human_column_selection (⏸ interrupt)
      → cleaning_agent → cleaning_executor → categorical_plan → categorical_handling
      → scaling_plan → scaling_executor → END
```

---

## Is rebuild mein kya badla (Dec 2026)

### Bugs fix kiye
| Bug | Asar | Fix |
|---|---|---|
| `scaled_executor_service.py` mein `else:` galat indentation se **`for` loop ka `else`** ban gaya tha | Har run mein ek galat "not supported" warning; agar plan mein 0 actions hon to `NameError` crash | File saaf likhi, `SCALERS` dictionary se |
| Categorical/scaling executors `changes`, `warnings`… jaise keys return kar rahe the jo `MLState` mein nahi hain | LangGraph unhe chupchap **drop** kar deta tha, isliye encoding/scaling ka report API tak pahunchta hi nahi tha | `categorical_handling_state`, `scaling_state`, `scaled_file_path` state mein add kiye |
| `/files/continue` sirf cleaning result return karta tha | Encoding/scaling output dikhta nahi tha | Naya `/pipeline/continue` poori state return karta hai |
| LLM kabhi JSON ko ```` ```json ```` fence mein lapet deta hai | `json.loads` crash | `utils/json_utils.py → parse_llm_json()` |
| Upload file name pe koi check nahi tha (`../../x.csv`) | Path traversal | `Path(filename).name` + `resolve_dataset()` |
| `env/` virtualenv ka base Python 3.11 machine se hat chuka hai | `env\Scripts\python` nahi chalta | README mein naya venv banane ka tarika |

### Naya: alag-alag sections
Pehle upload karte hi poora LLM pipeline chal jata tha. Ab **upload sirf file save karta hai**, aur har feature apna section hai:

| Section (React) | Backend API | LLM? |
|---|---|---|
| **Datasets**: upload, list, preview, download | `/api/v1/datasets…` | ❌ |
| **Automatic EDA**: overview, insights, per-column charts, missing, correlation heatmap, target analysis | `GET /api/v1/eda/{name}?target=` | ❌ (pure pandas, fast) |
| **AI Insights**: Summary Agent ki plain-language report | `POST /api/v1/insights/{name}` | ✅ Gemini |
| **Profile Report**: YData HTML report | `GET /api/v1/reports/{name}` | ❌ |
| **ML Pipeline**: stepper + approval screen + cleaning/encoding/scaling results + downloads | `/api/v1/pipeline/start`, `/continue`, `/{thread_id}` | ✅ |

Frontend stack: **React 18 + Vite + React Router + TanStack Query + Zustand + Recharts** (master prompt ke hisaab se).

---

## Phase 1: Product Foundation (17 Dec 2026)

Design: [phases/PHASE_1_DESIGN.md](phases/PHASE_1_DESIGN.md)

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| Backend restructure: routes, logic, agents, DB alag | (folder design) | `backend/app/` |
| Settings validation, BOM-safe `.env` | **pydantic-settings** | `app/core/config.py` |
| Database + migrations | **SQLAlchemy 2.x** (sync) + **psycopg 3** + **Alembic** | `app/models/`, `alembic/` |
| Password hashing | **Argon2id** (`argon2-cffi`) | `app/core/security.py` |
| Login tokens | **PyJWT** access token (15 min) + httpOnly refresh cookie (30 din, rotation + reuse detection) | `app/services/auth.py` |
| Multi-tenancy | `organization_id` har table pe + tenant repositories | `app/repositories/tenant.py`, `app/api/deps.py` |
| Roles | owner / admin / member / viewer permission map | `app/core/permissions.py` |
| File storage | `LocalStorage` (UUID paths), baad me S3/Azure | `app/services/storage.py` |
| Restart-safe approvals | LangGraph **PostgresSaver** (`MemorySaver` hata diya) | `app/workflows/runtime.py` |
| Audit log + request IDs + JSON logs | `logging`, middleware | `app/services/audit.py`, `app/core/logging.py` |
| Rate limit (login/register) | **slowapi** | `app/core/rate_limit.py` |
| Frontend | **Tailwind v4**, login/register, workspace switcher, silent token refresh | `frontend/src/` |
| Tests | **pytest**, fake LLM planners, alag test DB | `backend/tests/` (23 tests) |

### Ek important seekh: Windows + async Postgres
psycopg ka async mode Windows ke default event loop (`ProactorEventLoop`) pe nahi chalta.
Isliye DB access **sync** rakha, aur LangGraph `graph.invoke()` FastAPI ke threadpool mein chalta hai.
Kaam waise bhi CPU (pandas) aur LLM calls ka hai, isliye async se koi khaas fayda nahi tha.

### Ek aur seekh: `ydata-profiling` + naya `setuptools`
`ydata-profiling` 4.18 abhi bhi `pkg_resources` import karta hai, jo naye `setuptools` (81+) mein nahi hai.
Isliye `requirements.txt` mein `setuptools<81` pin kiya.

---

## Phase 2: Dataset Management (18 Dec 2026)

Design: [phases/PHASE_2_DESIGN.md](phases/PHASE_2_DESIGN.md)

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| Dataset versions: v1 = original upload (byte-for-byte), har pipeline stage ka naya version, lineage | SQLAlchemy, `SELECT ... FOR UPDATE` | `app/models/dataset.py`, `app/services/versions.py` |
| Upload pe ek hi pass mein size + SHA-256 + UTF-8 check, duplicate warning | `hashlib`, incremental decoder | `app/services/tabular_io.py` |
| Encoding detection (Excel ki cp1252 CSV ab chalti hai) | **charset-normalizer** | `app/services/tabular_io.py` |
| Derived versions Parquet mein (types bache rehte hain, ~3x chhoti file) | **pyarrow** | `write_table()` |
| Saved profiles: EDA/Quality/Insights/Report ek version pe ek baar compute, DB mein save | `INSERT ... ON CONFLICT`, 409 jab chal raha ho | `app/services/profiles.py` |
| Data Quality report: 14 rules, severity, affected rows, fix salah, leakage check, score formula | pandas (no LLM) | `app/services/quality.py` |
| Migration jo purane datasets ka v1 bana deti hai (file move nahi hoti) | **Alembic** | `alembic/versions/20261218_*` |
| Frontend: sidebar version selector, Versions table, Compare, Data Quality page | React, Zustand | `frontend/src/` |
| Tests | pytest | `test_versions.py`, `test_profiles.py`, `test_quality.py` (44 total) |

### Measured numbers (211k rows, 47.5 MB CSV)
Upload 0.7 s; EDA pehli baar 11 s, doosri baar 0.02 s; Quality pehli baar 4.2 s, doosri baar 0.01 s; Parquet export 13.9 MB.

### Seekh
- `expire_on_commit=False` ki wajah se purana object memory mein reh gaya aur refresh "running" dikhata raha. Result explicit `UPDATE` se likhne pe theek hua.
- Windows Defender rename ke waqt file lock kar leta hai, isliye `replace_with_retry`.

## Phase 3: Agent Architecture (18 Dec 2026)

Design: [phases/PHASE_3_DESIGN.md](phases/PHASE_3_DESIGN.md)

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| Master Orchestrator: modality router (rules + evidence) → specialist subgraph → final report | LangGraph parent graph + conditional edge | `app/agents/orchestrator/` |
| Tabular Lead Agent: 9 sub-agents + review + 3 executors, missing values ∥ outliers parallel | LangGraph subgraph (fan-out / join) | `app/agents/tabular/` |
| Agent contract: analyze → LLM plan → Pydantic → repair → fallback → validate | `AgentSpec`, `run_agent()` | `app/agents/base.py` |
| LLM gateway: timeout, 429/5xx retry + backoff, Groq ↔ Gemini fallback, one repair | `complete_json()` | `app/core/llm.py` |
| Target guard: target kabhi drop/fill/encode/scale nahi hota | deterministic rules | `app/agents/guards.py` |
| Agent history table (source, model, attempts, duration, rejected) | SQLAlchemy + Alembic | `app/models/agent_run.py` |
| Graph registry: purane `tabular_prep` runs purane graph pe, naye `ml_workflow` | runtime | `app/workflows/runtime.py` |
| UI: target dropdown, review (target + columns), routing card, agent timeline | React | `frontend/src/pages/Pipeline.jsx` |
| Tests | pytest, hostile fake LLM | `test_agents.py`, `test_orchestrator.py` (63 total) |

### Seekh
- Pehle cleaning/encoding/scaling ke LLM plans validate hi nahi hote the; executor anjaan actions chupchaap chhod deta tha. Ab har item Pydantic + semantic validation se guzarta hai, aur reject hua item reason ke saath record hota hai.
- LangGraph subgraph apni state parent ko tabhi deta hai jab woh khatam ho. Review pe ruki ya fail hui run ke outputs dekhne ke liye `get_state(subgraphs=True)` chahiye.
- Live run ne do cheezein pakdi jo tests nahi pakad sakte the: Gemini profiler 139 s le raha tha, aur lamba storage path Windows ki 260 character limit todta tha.

## Phase 4: Human-in-the-Loop (18 Dec 2026)

Design: [phases/PHASE_4_DESIGN.md](phases/PHASE_4_DESIGN.md)

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| Har executor se pehle gate: review, cleaning, encoding, scaling | LangGraph `interrupt()` + conditional edges | `app/agents/tabular/gates.py`, `graph.py` |
| Approval record: kya poocha, kya lagu hua, kisne, kab, edited, comment, expiry | `approval_requests` table (partial unique index: ek workflow ka ek hi pending) | `app/models/approval.py` |
| Plan edit pe wahi rules jo LLM plan pe (target guard, method column ke layak) | gate validators, 400 `invalid_plan` + details | `gates.validate_edit` |
| Approval Center + sidebar pending count + shared editors | React + TanStack Query | `pages/Approvals.jsx`, `components/approvals.jsx` |
| Retry from checkpoint, cancel, stale "running" pakadna, 7 din expiry | `invoke(None)`, row locks, lazy checks | `app/services/workflows.py`, `approvals.py` |
| Tests | pytest | `tests/test_approvals.py` (73 total) |

### Seekh
- **Sabse bada:** LangGraph mein resume value interrupt id ke bina bhejo to failed subgraph ke retry pe woh value agle gate pe bhi lag jaati hai, aur gate bina insaan ke paar ho jaata hai. Test ne pakda, chhote experiment se samjha, ab resume `{interrupt_id: value}` se hota hai aur gate khud bhi check karta hai.
- "Approval" ek DB record hai, sirf graph ka pause nahi. Isse history, audit, expiry aur Approval Center ek query se milte hain.
- Validate pehle, resume baad mein: galat edit pe run wahin ruka rehta hai, kuch nahi chalta.


## Phase 5: Autonomous ML Pipeline (19 Dec 2026)

Design: [phases/PHASE_5_DESIGN.md](phases/PHASE_5_DESIGN.md)

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| Background jobs: queue, worker process, heartbeat, mara worker = job wapas queue mein | Postgres `jobs` table + `FOR UPDATE SKIP LOCKED` | `app/jobs/`, `app/worker.py` |
| Live log, Stop button, notifications | `workflow_events` (seq cursor), cooperative stop, `notifications` table | `app/jobs/events.py`, `signals.py`, `app/services/models.py` |
| Leakage-free preprocessing: approved plans → per-column pipeline, sirf train data pe fit | scikit-learn `ColumnTransformer` + `Pipeline` | `app/ml/data.py`, `transformers.py` |
| Feature engineering agent (ratio, sum, date parts...) | LLM plan + validator | `app/agents/tabular/features.py`, `app/ml/features.py` |
| Dataset complexity profile + rules shortlist + model selection agent | linear vs tree quick test, size rules | `app/ml/complexity.py`, `model_selection.py` |
| Training approval: user models chunta hai (rules ke bahar wale bhi, warning ke saath), metric, budget, folds | LangGraph gate + validator | `training_gate.py` |
| 14 algorithms, CV + Optuna, successive halving, budget | sklearn, XGBoost, LightGBM, CatBoost, Optuna | `app/ml/models.py`, `train.py` |
| Holdout evaluation, saved model file, permutation importance | joblib, sklearn | `app/ml/evaluate.py`, `training.py` |
| Recommendation agent (tie ke andar hi, number check) | LLM + validator | `recommendation.py` |
| UI: training editor, live panel, leaderboard, results, bell | React + TanStack Query + Recharts | `components/training.jsx`, `notifications.jsx` |
| Tests | pytest | `tests/test_jobs.py`, `tests/test_training.py` (91 total) |

### Seekh
- **Windows + OpenMP:** XGBoost, LightGBM aur sklearn teeno ek process mein crash kar sakte the. Sabse pehle smoke test kiya: teeno `vcomp140` use karte hain, koi takraav nahi. CatBoost ko `allow_writing_files=False` dena padta hai, warna woh `catboost_info/` folder bana deta hai.
- **LangGraph stream todne se chalta subgraph nahi rukta.** Isliye Stop ka check har agent ki shuruaat mein hai.
- **Leakage:** Phase 3-4 mein scaler poore data pe fit hota tha. Ab pehle split, phir fit, sirf train pe. Test isse check karta hai.
- **Imaandari:** UI ka har number database se aata hai. LLM ka text bhi check hota hai: jo number results mein nahi, woh poora jawab reject.
- **Windows path limit:** model files gehre folder mein jaati hain, isliye `STORAGE_ROOT` 55 characters tak seemit kiya, aur startup pe check hota hai.

## Phase 6: Experiment aur Model Management (19 Dec 2026)

Design: [phases/PHASE_6_DESIGN.md](phases/PHASE_6_DESIGN.md)

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| Experiment tracking: har workflow ek parent run, har trained model ek child run (params, CV, holdout metrics, model file) | MLflow (`mlflow-skinny` client, `MlflowClient` with explicit URI) | `app/services/tracking.py`, `training.py` (`_track`) |
| Model registry: naam, versions, stages, ek hi production version | Postgres tables + partial unique index | `app/models/registry.py`, `app/services/registry.py` |
| Model file mein feature plan + input schema + library versions | joblib bundle format 2 | `app/ml/evaluate.py`, `app/ml/inference.py` |
| Inference: JSON aur CSV, raw columns pe wahi feature engineering, SHA-256 check, LRU cache | pandas, joblib, hashlib | `app/ml/inference.py`, `app/api/v1/models.py` |
| API keys (sirf hash save, ek baar dikhti hai, revoke, expiry) aur usage count | SHA-256, `prediction_requests` table | `app/services/api_keys.py` |
| UI: Models page (Try it, Batch CSV, Model card, Use from code, API keys), leaderboard pe Register; poore app ka naya saaf design | React, plain SVG icons, Tailwind | `pages/Models.jsx`, `components/icons.jsx`, `App.jsx`, `styles.css` |
| Tests | pytest | `tests/test_registry.py` (100 total) |

### Seekh
- **MLflow tenant nahi samajhta**, isliye registry apne Postgres mein rakhi; MLflow sirf tracking. Source of truth ek jagah.
- **MLflow 3 ka file store maintenance mode mein hai** (Windows pe test se pata chala). Dev ke liye sqlite, production mein alag MLflow server service.
- **joblib = pickle = code chal sakta hai.** Isliye registry ki file ka SHA-256 DB mein, aur load se pehle match. Test mein file mein ek byte joda to 409.
- **Training-serving skew:** client raw columns bhejta hai, engineered features (jaise date parts) server pe wahi code dobara banata hai.
- **JS object mein duplicate key chupchap overwrite karti hai.** `api.models` do baar likha gaya tha, leaderboard khaali dikh raha tha. Screenshot se pakda; isliye UI ko asli browser mein dekhna zaroori hai, sirf build pass hona kaafi nahi.
- **UI har kisi ke liye:** technical shabd ("Router → Profiler") hata ke seedhi bhasha ("Agents read the data and find the target"), sidebar ko 3 steps mein baanta.

## Phase 7a: Time-Series Lead Agent (19 Dec 2026)

Design: [phases/PHASE_7A_TIMESERIES_DESIGN.md](phases/PHASE_7A_TIMESERIES_DESIGN.md). Phase 7 ka pehla specialist; baaki (Anomaly, NLP, Graph, Vision) ek-ek karke.

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| Router: regular timeline + numeric column = time series (user override se tabular) | pandas | `app/agents/orchestrator/router.py` |
| Series loading, frequency (daily se yearly, month-end, anchored quarters), regular grid, gap filling, outlier smoothing | pandas `resample` | `app/ml/timeseries/series.py` |
| Analysis: trend, seasonality (STL strength), stationarity (ADF + KPSS), outliers (MAD) | statsmodels | `app/ml/timeseries/analysis.py` |
| 8 forecasters, ek interface (`fit` / `predict`); lag models recursive | statsmodels, Prophet, scikit-learn, LightGBM, XGBoost | `app/ml/timeseries/models.py` |
| Rolling-origin backtest under a budget + Optuna; MASE / MAE / RMSE / sMAPE; intervals from backtest errors | Optuna, numpy | `app/ml/timeseries/backtest.py` |
| Agents + 3 approval gates + subgraph; shared gate dispatch for services | LangGraph | `app/agents/timeseries/`, `app/agents/approval_gates.py` |
| Registry: forecasting bundle, `POST /models/{id}/forecast` | joblib | `app/ml/timeseries/bundle.py`, `app/services/registry.py` |
| UI: time-series steps, 3 approval forms, Series tab, forecast chart, Models "Forecast" | React, Recharts | `components/tsApprovals.jsx`, `components/charts.jsx`, `pages/Pipeline.jsx`, `pages/Models.jsx` |
| Tests | pytest | `tests/test_timeseries.py` (122 total) |

### Seekh
- **Time series mein random split = future se leakage.** Isliye rolling-origin backtest: har window sirf apne se pehle ke data pe train hoti hai; last `horizon` points holdout.
- **Asli data ne 2 bug pakde jo synthetic tests ne nahi.** (1) 2 saal ke daily data pe STL ne 365-din ke season ko "strength 1.0" diya (sirf 2 cycles = overfit), aur sab models "too short" ho gaye. Fix: sabse chhota strong season, kam se kam 3 cycles. (2) `Promo` (0/1) aur `Sales` ko "series id" maan liya. Fix: (timestamp, id) jodi unique ho aur ids ki ginti per-timestamp rows ke paas ho.
- **Lambda pickle nahi hota.** Lag model ne estimator banane ka function (lambda) apne andar rakha tha, joblib save fail hota. Ab sirf naam (`"lightgbm"`) aur params rakhta hai.
- **Prophet pickle-safe nahi** (Stan backend). Uska apna JSON format `__getstate__` / `__setstate__` mein.
- **Backtest mein jeetne wala holdout mein haar sakta hai** (Prophet: backtest 0.80, holdout 1.29). Isliye dono number dikhate hain; recommendation backtest pe, holdout ek imaandaar check.
- **Interval = asli errors.** Har step ke 80%/95% range backtest ke absolute errors ke quantile se; model ke apne assumptions pe nahi.

## Phase 7b: Anomaly Detection Lead Agent (19 Dec 2026)

Design: [phases/PHASE_7B_ANOMALY_DESIGN.md](phases/PHASE_7B_ANOMALY_DESIGN.md). User ke faisle: agent user chunta hai ("Find unusual rows"), label sirf jaanch ke liye, scikit-learn + PyOD, threshold agent suggest kare aur user approve kare.

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| Router: anomaly kabhi apne aap nahi, sirf suggestion (rare 0/1 column, naam jaise fraud) | pandas | `app/agents/orchestrator/router.py` |
| Preparation model ke andar: impute, one-hot / frequency encoding, log1p, robust / standard scaling | scikit-learn `ColumnTransformer` | `app/ml/anomaly/prep.py` |
| 7 detectors ek interface mein (score: zyada = zyada unusual) | scikit-learn, PyOD | `app/ml/anomaly/models.py` |
| Percentile, label metrics (PR-AUC, ROC-AUC, precision@k), stability, consensus, threshold suggestion, histogram | numpy, scipy, scikit-learn | `app/ml/anomaly/scores.py` |
| Training under a budget: label ho to stratified folds + Optuna + 30% holdout; na ho to stability | Optuna | `app/ml/anomaly/train.py` |
| "Ye row ajeeb kyun hai" (robust z, rare category, rare missing) | pandas | `app/ml/anomaly/explain.py` |
| Agents + 4 approval gates + subgraph | LangGraph | `app/agents/anomaly/` |
| Naya version `anomaly_scored`, registry, `/predict` aur CSV pe score + flag + reasons | joblib | `app/ml/anomaly/bundle.py`, `app/ml/inference.py`, `app/services/registry.py` |
| UI: "Find unusual rows", 7 steps, 4 approval forms (cut-off slider over histogram), findings card, Models "Try it" | React, Recharts | `components/adApprovals.jsx`, `components/charts.jsx`, `components/training.jsx`, `pages/Pipeline.jsx`, `pages/Models.jsx` |
| Tests | pytest | `tests/test_anomaly.py` (138 total) |

### Seekh
- **Bina label ke accuracy nahi hoti.** Isliye "stability" (alag samples pe train karke scores kitne same) aur "consensus" (baaki models se kitna milta hai) dikhate hain, accuracy ka dikhawa nahi.
- **Label sirf jaanch ke liye.** Pehle label alag karte hain (70/30 stratified), models kabhi nahi dekhte; review validator label ko feature banne hi nahi deta.
- **Har library ka score ulta-seedha.** scikit-learn mein chhota = unusual, PyOD mein bada; `Detector` class ek convention (bada = unusual) mein badal deti hai.
- **LOF masking:** asli data pe fraud rows ek jhund bana leti thi, LOF ko woh normal lagi (holdout 0.28). Holdout ne pakda; isi liye holdout hai.
- **Threshold training ke baad hi tay ho sakta hai**, asli score distribution pe; isliye alag gate.
- **Screenshots ne 2 bug pakde:** table mein checkbox / chips "[object Object]" ban rahe the, aur doosra run pichhle run ke `anomaly_score` / `is_anomaly` columns pe seekh sakta tha.

## Phase 7c: NLP (Text) Lead Agent (20 Dec 2026)

Design: [phases/PHASE_7C_NLP_DESIGN.md](phases/PHASE_7C_NLP_DESIGN.md). User ke faisle: label ho ya na ho dono (prediction, topics, AI labelling); English + multilingual option; models setup script se ek baar download, phir offline; text + baaki columns saath; SetFit-style fine-tuning 7c mein; NER privacy + insight ke liye; summary extractive, LLM summary sirf opt-in; LLM labelling sirf workspace setting on ho to. GPU (Kaggle) wala system deep learning ke saath baad mein.

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| Router: free text main content ho to `text` | pandas | `app/agents/orchestrator/router.py` |
| Pinned pretrained models (MiniLM English / multilingual, spaCy en / xx), bina symlink, hash check, offline load | huggingface-hub, spaCy | `scripts/download_models.py`, `app/ml/nlp/pretrained.py` |
| Cleaning + masking (HTML, link, email, phone, naam), language guess, entities | regex, spaCy | `app/ml/nlp/text.py` |
| Text features: TF-IDF, frozen embeddings (disk cache), SetFit-style fine-tuning (khud ka torch loop) | scikit-learn, sentence-transformers, PyTorch | `app/ml/nlp/featurize.py` |
| 8 text models, shared Trainer ka subclass | scikit-learn, LightGBM, Optuna | `app/ml/nlp/models.py`, `app/ml/nlp/train.py`, `app/ml/train.py` |
| Explanation (words, galtiyan), topics (K-Means + silhouette + c-TF-IDF), labelling sample + agreement | numpy, scikit-learn | `app/ml/nlp/explain.py`, `topics.py`, `labeling.py` |
| Workspace setting `llm_data_sharing` (default off, sirf admin) | SQLAlchemy, Alembic | `app/models/organization.py`, `app/services/privacy.py`, `app/api/v1/workspaces.py` |
| Agents + 5 approval gates + subgraph | LangGraph | `app/agents/nlp/` |
| Naye versions `text_prepared`, `text_labeled`, `text_topics`; registry; `/predict` pe label + words ya topic | joblib | `app/ml/nlp/bundle.py`, `app/ml/inference.py` |
| UI: "Text" data type, 7 steps, 5 approval forms (labels table, topic bar chart + naam), text results, sidebar mein "AI data sharing", Models pe text box | React | `components/nlpApprovals.jsx`, `components/textFindings.jsx`, `pages/Pipeline.jsx`, `pages/Models.jsx`, `App.jsx` |
| Tests | pytest | `tests/test_nlp.py` (151 total) |

### Seekh
- **Privacy ek setting nahi, ek rule hai.** Setting band ho to LLM ko sirf column facts jaate hain; test check karta hai ki koi text row prompt mein na ho. Setting DB se har baar taaza padhi jaati hai.
- **Duplicates = chhupi leakage.** Same text train aur test dono mein ho to score jhootha accha dikhta hai; prediction ke liye duplicate hatana zaroori (validator band karne nahi deta).
- **Windows pe Hugging Face cache symlink banata hai** (Developer Mode chahiye). Hal: `local_dir` mein pinned revision download, 0 symlinks.
- **Model jo use karta hai aur insaan ko jo dikhate hain, alag ho sakta hai.** Model "tra" jaise tukde use karta hai; explanation sirf poore words dikhata hai.
- **Live run ne 4 bug pakde** jo unit tests se chhoot gaye the (topic count, mask tags dobara cleaning pe, explanation words, stepper). Isliye har phase ke baad asli LLM + browser check.

## Phase 7d: Graph ML Lead Agent (20 Dec 2026)

Design: [phases/PHASE_7D_GRAPH_DESIGN.md](phases/PHASE_7D_GRAPH_DESIGN.md). User ke faisle: teeno kaam (node prediction, link prediction, communities); edges CSV + optional node table (doosra dataset); graph features + chhota GNN, CPU pe. Kaggle GPU runner design mein likha, lekin user ne kaha "abhi mat karo".

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| Router: edge columns + shared ids = `graph`; `member_a/member_b` jaise naam = sirf suggestion | pandas | `app/agents/orchestrator/router.py` |
| Graph banana (id map: 7, 7.0, "7" ek hi node), preparation (self-loops, duplicates merge, weights) | pandas, numpy, scipy | `app/ml/graph/build.py`, `prep.py` |
| Node features: degree, PageRank, clustering, core, betweenness, Louvain community, spectral embedding | networkx, scipy | `app/ml/graph/features.py`, `communities.py` |
| Imaandar splits: node holdout, link test edges pehle hatana, time split, negatives | numpy | `app/ml/graph/splits.py` |
| Link heuristics (Common neighbours, Jaccard, Adamic-Adar, RA, PA) + pair features | scipy sparse | `app/ml/graph/heuristics.py` |
| GCN / GraphSAGE apne code mein (PyG torch 2.16 pe nahi chalta) | PyTorch | `app/ml/graph/gnn.py` |
| 15 graph models, shared Trainer ka subclass + label propagation baseline | scikit-learn, LightGBM, Optuna | `app/ml/graph/models.py`, `train.py` |
| Node table join (tenant guard, unique id column), bundle + `/predict` (node, top-k links, pair score) | joblib | `app/ml/graph/nodes.py`, `bundle.py`, `app/ml/inference.py` |
| Agents + 4 approval gates + subgraph, community traits + naam | LangGraph | `app/agents/graph/` |
| Naye versions `graph_prepared`, `graph_nodes`, `graph_links`; naya run result table pe kabhi nahi | SQLAlchemy | `app/services/workflows.py`, `app/api/v1/workflows.py` |
| UI: "Graph" data type, 6 steps, 4 approval forms, graph picture (SVG, legend, tooltip), results, Models pe node / links | React | `components/graphApprovals.jsx`, `components/graphFindings.jsx`, `pages/Pipeline.jsx`, `pages/Models.jsx` |
| Tests | pytest | `tests/test_graph.py` (12 tests) |

### Seekh
- **Link prediction ki sabse badi galti:** test edge graph mein reh jaaye to "common neighbours" jawab bata deta hai. Isliye test edges sabse pehle hatate hain, phir hi koi feature banta hai.
- **Structure khud ek feature hai.** Fraud ring kisi column se nahi, graph ke shape (spectral embedding) se pakda gaya.
- **Ids ka match "values ka match" nahi.** 0-33 ids kisi bhi count column se match kar jaate hain; id column ko unique hona chahiye.
- **Result bhi ek version hai, lekin input nahi.** "Latest" pe dobara chalaya to graph ki jagah per-node table pe chala; ab result versions skip hote hain.
- **Library na chale to apna chhota code.** PyTorch Geometric import nahi hua; 2-layer GCN / SAGE ~150 lines mein, koi naya dependency nahi.
- **Laptop sleep = wall-clock budget khatam.** Run ne sach dikhaya (62 min), kuch chhupaya nahi.


## Phase 7R: Remote GPU (Kaggle) (20 Dec 2026)

Design: [phases/PHASE_7R_REMOTE_GPU_DESIGN.md](phases/PHASE_7R_REMOTE_GPU_DESIGN.md). User ka sawaal: "students ke paas GPU nahi hota, kya hum free GPU de sakte hain?" Free GPU providers dekhe (Kaggle, Colab, Lightning, Paperspace, SageMaker Studio Lab); sirf Kaggle ka official API + CLI hai jo server se chal sake. User ke faisle: Kaggle, abhi (7e se pehle), har user apna token (Kaggle terms: personal use).

### Kya bana
| Kaam | Tool | Kahan |
|---|---|---|
| User ka Kaggle account: token Kaggle se check, DPAPI se encrypt, kabhi wapas nahi | ctypes (Windows DPAPI), FastAPI | `app/services/remote_gpu/secrets.py`, `app/api/v1/connections.py`, `app/models/compute.py` + migration |
| Kaggle library sirf alag process mein (khaali home, sirf us user ka token, server ke secrets nahi) | subprocess, kaggle 2.2.5 | `app/services/remote_gpu/kaggle_helper.py`, `kaggle.py` |
| Generic runner: upload → wait → push (T4, time limit) → poll → download → delete; crash ke baad wahi run poll | Python | `app/services/remote_gpu/runner.py` |
| Fixed training script (LLM ya user ka code nahi), weights `.npz` (pickle nahi) | PyTorch, numpy | `app/services/remote_gpu/templates/graph_gnn.py` |
| Graph package (sirf training labels / training edges), weights check (naam, shape, NaN), yahin dobara score | numpy, scipy | `app/ml/graph/remote.py` |
| Teen taale: workspace switch (admin), approver ka apna account, consent tick | SQLAlchemy | `app/services/remote_gpu/access.py`, `app/agents/graph/gates.py`, `app/services/approvals.py` |
| Offline fake Kaggle jo script sach mein chalata hai (tests + demo) | subprocess | `app/services/remote_gpu/fake.py` |
| UI: "Free GPU" page, sidebar "Remote GPU" switch, training gate pe "Run on" + consent, leaderboard badge | React | `pages/Accounts.jsx`, `App.jsx`, `components/graphApprovals.jsx`, `components/training.jsx` |
| Tests | pytest | `tests/test_remote_gpu.py` (10 tests); poora suite 173 pass |

### Seekh
- **Bahar ke number pe bharosa nahi.** Kaggle se sirf weights aate hain; score hamesha server apne hidden test data pe nikalta hai.
- **Library ka side effect bhi risk hai.** `import kaggle` turant login karta hai aur help print karta hai, isliye woh server process mein kabhi load nahi hota.
- **Windows ki 260 character path limit.** Link model ka path 268 ho gaya aur `FileNotFoundError` aaya; folder naam chhote kiye (`gpu/link_sage/u`).
- **Test bhi galat ho sakta hai.** Directed graph mein (u,v) aur (v,u) alag links hain; pehla test unhe ek maan raha tha aur jhootha "leak" dikha raha tha.
- **Crash aur error alag hain.** Error pe Kaggle se run aur data delete; worker crash pe state bachti hai, retry wahi run poll karta hai, quota barbaad nahi.

### Pehli baar asli setup (20 Dec 2026)
Tests alag temporary database pe chalte the; normal tareeke se chalane pe ye mila:
- `backend\.env` hi nahi thi (setup script kabhi chala nahi) → `scripts\create_db.ps1` chalaya.
- Settings error ne Groq key ka hissa print kiya → `hide_input_in_errors=True` (`app/core/config.py`); keys rotate.
- PostgreSQL ka `postgres` password bhool gaye → `pg_hba.conf` backup, localhost lines thodi der `trust`, `\password`, backup wapas.
- **Setup script ka bug:** `.env` na ho to `$null += "..."` string banata hai, `SECRET_KEY` `DATABASE_URL` ke saath ek line mein chipak gaya → `@(...)` arrays (`scripts/create_db.ps1`), teen cases test.
- Purana Vite `localhost` → IPv6, uvicorn IPv4 → login 500; `VITE_BACKEND_URL=http://127.0.0.1:8000`.
- Doosra dataset upload karne pe har section pehla dataset dikhata raha: upload ke baad purani list ne selection reset kar diya (race). Fix: list refresh ke baad select, refresh ke beech reset nahi (`hooks.js`, `pages/Datasets.jsx`); har section ke upar "Dataset / Version" bar (`App.jsx`). Headless Edge se do uploads ke saath check.
- AI Insights har dataset pe ek jaisa dikhta tha (naam `original.csv`, ids ko categorical bolta). Fix: router ka `detect_frame` reuse karke `services/data_kind.py` (kind, evidence, facts, next steps); prompt kind ke hisaab se, asli naam, khaali sections khaali; analyzer version 2; UI mein "What this data is" aur "What you can do next". Asli Gemini se payments / accounts / sales teen alag jawab.
- Notifications sidebar popup se hata ke Approvals page ka aakhri tab bana diya (unread count, type badge, Review / Open run); sidebar pe sirf ek dot (`components/notifications.jsx`, `pages/Approvals.jsx`).
- Bug: 0/1 label (float, NaN = khaali) pe `where(..., None)` NaN hi rehta tha aur `str(NaN)` se "nan" class ban gayi; unlabeled nodes predictions mein "known" dikhte. Fix `pd.isna` / `astype(object)` (`ml/graph/train.py`, `ml/graph/bundle.py`, `agents/graph/training.py`), naya test. GPU nahi chala kyunki workspace mein Remote GPU band tha (aur 600 nodes pe GPU ka fayda nahi).
- Asli Kaggle run: upload "No such file". Kaggle library resume-state file ka naam poore path se banati hai (`TEMP\.kaggle-uploads\D__..._u_file.json`), jo 260 characters se lamba ho gaya. Fix: helper folder ke parent mein chdir karke sirf naam deta hai, temp home `storage\rt\<10 hex>` (`services/remote_gpu/kaggle_helper.py`, `kaggle.py`), naya test.
- Worker ki poori samjhaish (kaise bana: `jobs` table, SKIP LOCKED claim, heartbeat + Stop, sweep, safe points, graceful shutdown, checkpoint se resume, inline mode tests mein) interview notes section 13.13 mein likhi. Seekh: code badalne ke baad worker bhi restart karna hota hai.
- Kaggle `SaveKernel` 409 Conflict: dataset aur notebook ka slug/title ek hi tha → dataset ab `...-data`; helper Kaggle ka response text bhi error mein deta hai (redacted). Aur decision ke baad (job queued) page purana gate + "Start training" dikhata tha, kyunki checkpoint mein interrupt worker ke resume tak rehta hai → snapshot `interrupt` sirf `awaiting_approval` pe; tests.
- Kaggle push ka `ref` URL path (`/code/owner/slug`) tha, status/logs/output/delete sirf `owner/slug` maante hain → `kernel_ref()` normalize (saved purane refs bhi), test. 1.0 score ki jaanch: label shuffle pe F1 0.49 (chance), to leakage nahi; sample fraud ring apni community hai.
- 20 Dec 2026: dataset tile pe delete (inline confirm; running pipeline ho to server 409 deta hai), aur Kaggle GPU pe chal rahe model ka live status leaderboard mein (kadam + beeta hua time, koi fake percent nahi).
- 25 Dec 2026 (Phase 7H): har training approval mein hyperparameters Auto/Manual (fixed, range, options), saare 5 agents ke liye. Search space ek recording trial se padha, user ki values OverrideTrial se; server pe validation; results mein "set by you / tuned by agent". GNN aur SetFit ke liye fixed values (Kaggle pe bhi).
- 25 Dec 2026 (Phase 7R2): NLP ka fine-tuned MiniLM (SetFit) ab user ke Kaggle GPU pe bhi. Har fold Kaggle pe fine-tune, embeddings wapas, CV aur holdout score server pe; weights safetensors + sha256 + strict shape check. CPU models saath-saath. "Run on" chooser graph aur NLP ka shared component.
- 25 Dec 2026: chhupa Windows crash mila: Hugging Face tokenizer ka thread pool job thread mein chalne ke baad usi process mein Prophet/polars crash karta tha (7c se tha, tests mein asli MiniLM na hone se chhupa). Fix: `TOKENIZERS_PARALLELISM=false` (pretrained.py + worker).
- 25 Dec 2026 (Phase 7e): images ka agent. Class folders wala ZIP upload (zip slip, bomb, symlink checks), pretrained DINOv2-small + ResNet-18 ke frozen embeddings + LogReg/LightGBM CPU pe, near-copy group split se leakage band, galat predictions ki gallery, bina labels ke groups + odd images, predict-image API (sirf bytes).
- 25 Dec 2026 (Phase 7e2): image backbones (DINOv2-small, ResNet-18) ki fine-tuning user ke Kaggle GPU pe. Sirf training images (256 px JPEG, number naam, labels number), har fold Kaggle pe, embeddings + safetensors wapas, CV aur hidden test score server pe, weights bundle ke andar sha256 ke saath. Saath mein fix: vision gate leaderboard ke "set by you" mein, aur Windows path limit ke liye chhota cache naam.
- 25 Dec 2026 (Phase 7e3): Kaggle-style image ZIPs seedha chalte hain: upar ke folders hatana, train/val/test folders se split column, ZIP ki labels CSV se classes, augmented copies ki pehchaan. Naya gate "Images: preparation" (augmented hatana, 1024 px tak resize alag version mein, hidden test = apna split ya dataset ka test). Image ZIP 2 GB tak.
- 25 Dec 2026 (Phase 8): Windows production setup. `deploy/windows` mein install/upgrade/uninstall scripts: WinSW services (API sirf 127.0.0.1, worker), ek service user (DPAPI ki wajah se), ACL wale env files, IIS reverse proxy (sirf `/api` + `/health`, 2 GB upload, CSP). Raat ka backup (pg_dump + nayi storage files, 7 din, aakhri hamesha) aur restore (sirf naye DB mein, `--verify`). Testing mein mila: service ko Ctrl+C nahi pahunchta, to worker stop file se aaram se rukta hai; PS 5.1 `-File` mein `$PSScriptRoot` param default mein khaali; report iframe ko sandbox kiya.
- 26 Dec 2026 (Model API): model-wise API key. Key ab ek model tak seemit ho sakti hai (`api_keys.model_id`, doosre model pe 403). Leaderboard pe **Use as API**: ek click mein register (ya purana reuse) + production + sirf us model ki key + curl/Python/JS code. Endpoint mein version nahi, to naya model production mein aaye to callers ko kuch badalna nahi.
- 26 Dec 2026 (Go-live): internet pe kholne ki taiyari. Sign-up pe admin approval, SMTP email se password reset aur team invites (token ka sirf hash), har org ki limits (5 GB, 1 training, 20 runs/din, API 60/min), kai workers + Kaggle ke liye alag queue, badi EDA worker pe, admin ka System page (workers, disk, backup), Windows Defender se upload scan, aur model drift (KS / chi-square / PSI, Evidently ke bina). Cloudflare Tunnel se free live karne ki guide.
- 27 Dec 2026 (Phase 10a): Local runner + Kaggle CPU. Tabular ka hyperparameter search user ke apne computer (ZIP + setup.ps1, DPAPI token, HTTPS polling) ya Kaggle CPU pe; wapas sirf Optuna ke raw choices + CV score, server ReplayTrial se har choice check karke params khud banata hai, final fit aur holdout score server pe. Pickle kabhi wapas nahi. Saath mein worker stop ka fix (stop.log, 110 s self-exit, restart.ps1).
- 27 Dec 2026 (Phase 10b): Time series bhi My computer / Kaggle CPU pe. Forecast models ka backtest search (Ridge / LightGBM / XGBoost on lags, ETS, SARIMA) runner ya Kaggle pe; sirf holdout se pehle ki series jaati hai, raw choices model context ke saath replay hote hain, holdout score aur intervals server pe. Prophet server pe hi. Away folders ab chhote path mein (Windows 260 limit).
- 27 Dec 2026 (README): README saaf kiya: chhota intro, 'What it does' (har lead agent ek table mein), purana 'What's new (Phase 7R)' hataya, tests ka lamba paragraph chhote points mein, folder list mein runner aur deploy.
- 27 Dec 2026 (Versions): same data dobara chalane pe naya version nahi banta. Run ke input ki parent chain mein same label + SHA-256 + size wala version mile to wahi reuse (`workflows.reused_versions`, migration f6b2d8c4e1a7). Wajah: naya run 'Latest' (pichhle run ka output) se shuru hota tha.
- 27 Dec 2026 (Cleaning): cleaning approval pe har fill/outlier/skewness step mein "drop the column" option. Column ke baaki steps apne aap hat jaate hain; target pe drop refuse.
- 27 Dec 2026 (Encoding + Scaling): encoding aur scaling approval pe "drop" (sirf user chun sakta hai, target pe refuse; scaling pe sirf dataset ke apne columns). Column files, features aur training se bahar.
- 27 Dec 2026 (UI): purana logo hi rakha (halka saaf), wordmark mein "ML" thoda mota. Training approval ab workspace ka abhi ka Remote GPU switch dikhata hai (pehle gate khulte waqt ki value).
- 27 Dec 2026 (README): README ab tasveer-pehle: 3 Mermaid diagram (flow, approve loop, training kahan chalti hai), 8 asli screenshots (demo account, public Titanic + synthetic sales data, docs/images). Lambi details docs/SETUP.md, docs/USER_GUIDE.md, docs/API.md mein shift (kuch delete nahi hua).

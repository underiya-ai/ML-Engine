# Phase 5 Design: Autonomous ML Pipeline

**Status:** ✅ Implemented (19 Dec 2026). Aapke faisle: training "Claude ki tarah" chale (2.1), algorithms: scikit-learn + XGBoost + LightGBM + CatBoost, default budget 10 minute, models aakhir mein user chunta hai (rules ke bahar wale bhi, warning ke saath). Design se jo alag hua, woh section 10 mein hai.
**Pichla phase:** [Phase 4](PHASE_4_DESIGN.md) (approval gates, retry, cancel)

---

## 1. Scope

Master spec Phase 5 mein ye maangta hai:
- Data preprocessing
- Feature engineering
- Algorithm selection
- Model training
- Optuna tuning
- Model evaluation
- Model recommendation

Abhi kya hai aur kya kami hai:

| # | Abhi | Kami |
|---|---|---|
| 1 | Pipeline scaled data (v4) pe khatam hoti hai | Koi model train nahi hota |
| 2 | Cleaning, encoding, scaling **poore data** pe fit hote hain | Train/test split ke saath ye **data leakage** hai: test rows ki median/mean/scale bhi seekh li jaati hai |
| 3 | Har run HTTP request ke andar chalta hai (~13 s) | Training minutes legi; request timeout ho jaayegi, server restart pe kaam kho jaata hai, beech mein rok nahi sakte |
| 4 | Encoding agent string column ko `keep` de sakta hai (live run: `Sex`) | Model ko numbers chahiye; training fail ya galat |
| 5 | Koi feature engineering nahi | Date columns, ratio jaise features bekaar padi rehti hain |

**Is phase mein nahi:**
- MLflow, model registry, model download, inference API: Phase 6
- GPU training, distributed training: Phase 8 ke baad
- Time-series / NLP / image models: Phase 7
- Deep learning (PyTorch) tabular models: baad mein (CPU pe boosting tabular data pe aam taur pe behtar aur sasta hai)
- FLAML / AutoGluon: abhi nahi. Optuna + apna search kaafi hai, aur AutoGluon ki Windows dependencies bhaari hain. Phase 6 ke baad dekhenge.

---

## 2. Main design decisions

### 2.1 "Claude ki tarah" chalna: background job + live progress

Aapne kaha training waise chale jaise Claude chalata hai. Claude Code lamba kaam aise chalata hai:
1. Kaam **background** mein chalta hai; aap baaki kaam karte raho.
2. **Live output** dikhta hai: abhi kya ho raha hai.
3. Aap **beech mein rok** sakte ho.
4. Khatam hone pe **notification** aata hai.
5. Kuch toota to wahin se **dobara** chala sakte ho.

Isko product mein aise banayenge:

| Claude jaisa | Platform mein |
|---|---|
| Background | Postgres **job queue** (`jobs` table) + alag **worker process** (`python -m app.worker`). API turant `202` deta hai. |
| Live output | Worker har kadam pe `workflow_events` mein line likhta hai ("LightGBM trial 12/40: F1 0.812"). UI har 2 s padhta hai aur live log + leaderboard dikhata hai. |
| Beech mein rokna | `POST /workflows/{id}/cancel` running job pe bhi: `cancel_requested` flag. Worker har trial/model ke beech check karta hai, jo models ban chuke woh bache rehte hain. |
| Notification | Run khatam / approval chahiye / fail: in-app notification (sidebar ke upar bell + count). Email/Slack baad mein. |
| Dobara chalana | Job ka **heartbeat**. Worker mar gaya to 2 minute mein doosra worker job utha leta hai aur LangGraph checkpoint se chalta hai. Jo models train ho chuke unhe dobara nahi train karte. |

**Sirf training nahi, poora workflow worker pe chalega:** start, har approval ke baad ka hissa, retry, sab ek job. Isse ek hi raasta rehta hai, HTTP request kabhi nahi atakti, aur Phase 4 ka "15 minute stale" jugaad heartbeat se badal jaata hai.

**Kyun job queue, thread nahi:** thread server process ke saath marta hai aur kai servers pe nahi chalta. Queue Postgres mein hai (Phase 2 mein Phase 8 ke liye rakhi thi), Windows pe Celery ki zarurat nahi. `SELECT ... FOR UPDATE SKIP LOCKED` se kai workers ek hi job do baar nahi uthate.

Dev mein ek terminal aur: `python -m app.worker`. Phase 8 mein ye Windows Service banega.

### 2.2 Leakage-free training: split pehle, fit baad mein

```
cleaned version (v2) se pehle wala input  ──►  row-level safe steps (duplicates, target missing rows)
        │
        ├─► holdout test split (20%, classification mein stratified, seed fixed)
        │
        └─► train split ──► sklearn Pipeline:
                              imputer (approved cleaning methods)
                              outlier clip / log1p (approved)
                              encoder (approved methods)
                              scaler (approved methods)
                              model
            Pipeline sirf train pe fit hoti hai; CV folds ke andar bhi har fold pe dobara fit.
```

- Phase 4 ke approved plans hi training mein lagte hain, lekin **train data pe dobara fit** hote hain (`ColumnTransformer`). Insaan ne jo approve kiya, model mein wahi jaata hai.
- v2/v3/v4 versions bane rehte hain: dekhne, download aur EDA ke liye. Training unhe input nahi banati (unmein test rows ki statistics ghus chuki hain).
- Test split sirf **ek baar**, final evaluation pe use hota hai. Optuna sirf CV score dekhta hai.

**Kyun:** master spec: *"Prevent target leakage and train/test contamination."* Ye Phase 3 ki likhi hui kami thi (interview PDF section 8).

### 2.3 Naye agents aur nodes

```
... scaling_executor
  → feature_engineering   (rules + LLM: date parts, ratios; validated)      [naya]
  → model_selection       (LLM + rules: shortlist, budget split, metric)    [naya]
  → ⏸ approve_training    (models, budget, metric, CV folds)                [naya gate]
  → training              (worker job: CV + Optuna, live events)            [naya]
  → evaluation            (holdout metrics, confusion matrix, importance)   [naya, rules]
  → recommendation        (LLM explains; choice rule-checked)               [naya]
  → final_report
```

| Agent | LLM? | Kya karta hai | Guard |
|---|---|---|---|
| Feature Engineering | haan (plan), execution rules | Datetime → year/month/day-of-week; do numeric columns ka ratio/difference jab LLM saboot ke saath maange | Target ya target se bane features mana; har feature ka formula record; max 20 naye |
| Model Selection | haan | Problem type, rows, columns, imbalance dekh ke shortlist + har model ka budget + primary metric | Sirf allowed list se; budget ka total ≤ approved budget; problem type ke layak models |
| Training | nahi | CV + Optuna, har model ka best, live events | Seed fixed, time budget hard limit, cancel check |
| Evaluation | nahi | Holdout test metrics, confusion matrix, feature importance | Numbers sirf code se |
| Recommendation | haan (sirf samjhana) | Best model chunne ki wajah, trade-offs (speed vs score) | Chuna gaya model leaderboard mein ho aur top score se 1 std ke andar; LLM ke text mein koi number nahi jo leaderboard mein na ho. Warna rules wala recommendation |

Gate `approve_training`: **models user chunta hai** (agent sirf suggest karta hai; rules ke bahar kiye models bhi warning ke saath chune ja sakte hain, section 2.4.1), budget (1-60 min), metric aur CV folds bhi user badal sakta hai. Phase 4 jaisa: validate pehle, resume baad mein.

**Numeric check (live run wali kami):** training gate ka validator dekhta hai ki encoding ke baad har feature numeric hai. String column pe `keep` ho to 400 with reason, aur encoding agent ka validator bhi aage se string pe `keep` mana karega jab target ho.

### 2.4 Algorithms

| Problem | Models | Primary metric (default) |
|---|---|---|
| Classification | Logistic Regression, Decision Tree, Random Forest, SVM (≤ 20k rows), KNN (≤ 50k rows), Gradient Boosting (HistGB), XGBoost, LightGBM, CatBoost | F1 macro (imbalance ho to), warna accuracy; ROC AUC bhi dikhega |
| Regression | Linear (Ridge), Decision Tree, Random Forest, SVR (≤ 20k), KNN (≤ 50k), HistGB, XGBoost, LightGBM, CatBoost | RMSE; MAE, R² bhi |
| Clustering (target nahi) | KMeans, Gaussian Mixture, Agglomerative (≤ 20k), DBSCAN | Silhouette; Davies-Bouldin bhi; k Optuna se |

### 2.4.1 Dataset ki complexity ke hisaab se algorithm selection

Har dataset pe saare models andhadhundh nahi chalenge. Pehle ek **complexity profile** banta hai (deterministic, code se), phir usi ke hisaab se shortlist aur budget.

**Step 1: Complexity profile (rules, LLM nahi)**

| Signal | Kaise nikalta hai | Kyun zaroori |
|---|---|---|
| Size | rows, features (encoding ke baad) | Bade data pe SVM/KNN bahut slow |
| Features vs rows | features / rows | Kam rows, zyada features = overfitting ka risk, regularized simple models |
| Categorical bhaar | high-cardinality columns ki ginti | CatBoost categories khud achhe se sambhalta hai |
| Missing values | missing % | HistGB, LightGBM, XGBoost missing khud sambhalte hain |
| Class imbalance | minority class % | Balanced weights, F1/AUC metric |
| Classes | 2 ya kai | Multiclass mein kuch models ka cost badhta hai |
| Non-linearity | 3-fold quick test: linear model vs chhota tree model ka score gap | Gap bada = data non-linear, boosting/forest ko zyada budget |
| Outliers / skew | Phase 2-3 ke profile se | Robust models aur scalers |
| Multicollinearity | bahut correlated feature pairs | Ridge/regularization |

Profile ka nateeja ek label bhi deta hai: **simple / moderate / complex**, saboot ke saath (UI mein dikhega: "complex: 30% gap between linear and tree baseline, 4 high-cardinality columns, 12% minority class").

**Step 2: Rules se shortlist (hard limits)**
- 20k se zyada rows: SVM bahar; 50k se zyada: KNN bahar.
- 100k se zyada rows: sirf linear + HistGB/LightGBM/XGBoost/CatBoost (fast models).
- Rows < 1,000 ya features/rows zyada: simple/regularized models aage, boosting chhote search space ke saath.
- High-cardinality categoricals: CatBoost zaroor.
- Simple data (linear ≈ tree): linear model ko bhi poora mauka, kyunki woh samajhna aasaan aur fast hai.

**Step 3: LLM agent (Model Selection)** profile aur shortlist dekh ke order aur budget baant'ta hai, har model ke liye reason ke saath. Woh shortlist ke bahar ka model nahi chun sakta (validator).

**Step 3.5: Aakhri faisla user ka (training approval gate)**
- Saare models list mein dikhte hain. Agent ke suggested models pehle se ticked, har ek ke reason ke saath.
- Rules ne jo models bahar kiye (jaise 200k rows pe SVM) woh bhi list mein hain, unticked, **warning** ke saath: "is data pe ~2 ghante lagenge, 10 minute ke budget mein poora nahi hoga". User phir bhi chun sakta hai (aapka faisla).
- Training sirf user ke chune hue models pe chalti hai. Budget hard limit hamesha lagi rehti hai: slow model budget khatam hone pe ruk jaata hai, leaderboard pe "stopped: budget" reason ke saath.
- Kam se kam ek model chunna zaroori; problem type ke layak na ho (jaise classification pe KMeans) to 400 with reason.

**Step 4: Adaptive budget (training ke dauraan)**
- Pehle har shortlisted model ka sasta baseline.
- Phir **successive halving**: jo models achha kar rahe hain unhe zyada Optuna trials, kamzor wale jaldi band. Yaani data khud batata hai ki kaun sa algorithm is dataset ke layak hai, sirf andaza nahi.

**Kyun aise:** saare models pe barabar time = bade data pe budget barbaad, chhote data pe overfitting. Complexity profile + adaptive budget se 10 minute ka budget wahan lagta hai jahan fayda hai, aur har faisle ka saboot UI aur approval gate pe dikhta hai.

- Har model ka Optuna search space code mein fixed (LLM space nahi banata).
- Imbalance: `class_weight="balanced"` / `scale_pos_weight` option search mein.
- Bada data: CV aur tuning max 200k rows ke sample pe; final fit poore train pe. Ye report mein likha jaayega.

### 2.5 Budget aur CPU

- Default **10 minute** (aapka faisla), approval gate pe 1-60 minute.
- Model selection budget baant'ta hai: pehle har model ka ek default-params baseline (sasta), phir bache time mein top 3-4 models pe Optuna.
- Hard limit: budget khatam to chal raha trial poora hota hai, naya nahi; final fit + evaluation budget ke bahar (chhote hote hain).
- CPU: worker `WORKER_CPUS` (default: cores - 1 = 7). Ek worker ek waqt mein ek training job. Thread oversubscription rokne ke liye `threadpoolctl` se BLAS threads limit.

### 2.6 Nayi tables

| Table | Kya |
|---|---|
| `jobs` | id, organization_id, workflow_id, kind, payload, status (queued/running/succeeded/failed/cancelled), attempts, locked_by, heartbeat_at, cancel_requested, run_after, error, timestamps |
| `workflow_events` | workflow_id, ts, level, step, message, data (live log; UI isse padhti hai) |
| `model_candidates` | workflow_id, algorithm, status, params, cv_mean, cv_std, test_metrics, fit_seconds, trials, rank, artifact_key |
| `notifications` | user_id, workspace_id, kind (run_completed / approval_needed / run_failed), workflow_id, read_at |

Trained models `storage/.../workflows/{id}/models/{algorithm}.joblib` mein. Sirf apni banai files load hoti hain (joblib pickle hai; bahar se aayi file kabhi load nahi). Phase 6 mein MLflow/registry.

### 2.7 Determinism aur imaandari

- Har split, CV aur Optuna sampler ka seed `workflow_id` se banta hai: same run dobara chale to same split.
- UI mein har number DB se aata hai. LLM sirf text likhta hai aur woh text bhi check hota hai.
- Agar koi model fail ho (jaise SVM memory), woh leaderboard pe "failed" reason ke saath dikhta hai, chupta nahi.

---

## 3. Database

Naye tables: `jobs`, `workflow_events`, `model_candidates`, `notifications` (2.6).
`approval_requests.kind` mein `training_plan`. `workflows.status` mein `queued`.
Migration + downgrade test.

---

## 4. API (`/api/v1`)

| Endpoint | Kya |
|---|---|
| `POST /workflows`, `POST /approvals/{id}/decision`, `POST /workflows/{id}/retry` | Ab `202` + snapshot (status `queued`/`running`); kaam worker pe |
| `GET /workflows/{id}/events?after=` | Live log (UI 2 s pe) |
| `GET /workflows/{id}/models` | Leaderboard |
| `POST /workflows/{id}/cancel` | Ab running run pe bhi (cooperative) |
| `GET /notifications`, `POST /notifications/read` | In-app notifications |

---

## 5. Frontend

- Pipeline page pe naye steps: Features → Model selection → ⏸ Training approval → Training → Evaluation → Recommendation.
- **Training editor:** models ke checkbox, budget slider, metric, CV folds; har model ka andaza ("~1 min").
- **Live panel:** event log (Claude ke task output jaisa) + live leaderboard (score, std, trials, time) + Stop button.
- **Results:** leaderboard, best model card, confusion matrix / residual chart, feature importance, recommendation text.
- Sidebar: notification bell.

---

## 6. Naye/badle files

| File | Kya |
|---|---|
| `app/models/job.py`, `event.py`, `model_candidate.py`, `notification.py` + migration | Tables |
| `app/jobs/queue.py` | enqueue, claim (SKIP LOCKED), heartbeat, requeue stale |
| `app/worker.py` | Worker loop, graceful shutdown (Ctrl+C / Ctrl+Break) |
| `app/ml/` (naya package) | `preprocess.py` (approved plans → ColumnTransformer), `models.py` (registry + search spaces), `train.py` (CV + Optuna + budget), `evaluate.py` |
| `app/agents/tabular/` | `features.py`, `model_selection.py`, `recommendation.py`, gates + graph |
| `app/services/workflows.py` | Run = job enqueue; snapshot mein events/leaderboard |
| `frontend/src/pages/Pipeline.jsx`, `components/training.jsx` | Training editor, live panel, results |

Nayi dependencies: `xgboost`, `lightgbm`, `catboost`, `threadpoolctl` (sklearn ke saath pehle se aata hai). Wheels Python 3.12 Windows ke liye check kiye: xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10.

---

## 7. Windows compatibility risks

| # | Risk | Asar | Bachav |
|---|---|---|---|
| 1 | XGBoost, LightGBM aur sklearn alag OpenMP runtimes (vcomp / libomp) | Ek process mein dono load hone pe crash ya hang | Worker startup pe teeno import karke chhota smoke fit; `threadpoolctl` se threads limit; CI test teeno ek process mein |
| 2 | CatBoost current folder mein `catboost_info/` likhta hai | Repo/IIS folder mein kachra, permission error | `allow_writing_files=False`, `train_dir` workflow folder mein |
| 3 | Windows pe `fork` nahi, sirf `spawn` | Multiprocessing slow start, `if __name__ == "__main__"` zaroori | Worker ek process; parallelism library threads se (n_jobs), naye processes nahi |
| 4 | Ctrl+C / service stop | Job adhoora | `SIGINT` + `SIGBREAK` handle; current trial ke baad ruk ke job `queued` wapas; heartbeat backup |
| 5 | Defender model files scan karta hai | Save slow / file lock | `replace_with_retry` (pehle se), temp file + rename |
| 6 | Lambe paths (models/`{algorithm}.joblib`) | 260 limit | Phase 3 ka path budget check; naye keys `LONGEST_KEY` mein jodenge |
| 7 | Install size (~250 MB) | Server disk | README mein likha; sab wheels, koi compiler nahi chahiye |

---

## 8. Implementation order

1. Requirements (`xgboost`, `lightgbm`, `catboost`) + OpenMP smoke test (risk 1) sabse pehle; fail hua to yahin rukenge.
2. `jobs` + worker + heartbeat; maujooda workflow (Phase 4 tak) worker pe chalana; saare purane tests (job ko test mein inline chalane ka mode).
3. `workflow_events` + live log API.
4. `app/ml/preprocess.py`: approved plans → ColumnTransformer; leakage test (test split ki statistics train pipeline mein nahi).
5. Feature engineering agent.
6. Model registry + search spaces + training (CV, Optuna, budget, cancel) + `model_candidates`.
7. Complexity profile + rules shortlist + model selection agent + `approve_training` gate + numeric check.
8. Evaluation + recommendation agent (number check).
9. Notifications.
10. Frontend: training editor, live panel, results, bell.
11. Live run (asli Groq, train.csv + ek regression dataset), worker restart beech training mein.
12. Docs, interview PDF.

---

## 9. Done kab maana jaayega

- API kabhi run ke liye wait nahi karti (`202`); worker band ho to run `queued` dikhta hai (test).
- Training ke beech worker maara jaaye to doosra worker job uthata hai, bane hue models dobara train nahi hote (test).
- Running run cancel: chal raha trial poora, phir ruk jaata hai; bane models bache (test).
- Leakage test: test rows ki statistics train Pipeline mein nahi (test).
- Classification, regression aur clustering teeno pe leaderboard aur holdout metrics (test).
- Complexity profile: bade data pe SVM/KNN shortlist se bahar, non-linear data pe linear/tree gap saboot mein dikhe, successive halving kamzor models ko jaldi rokta hai (test).
- Seed same → same split aur same baseline scores (test).
- Recommendation model leaderboard se bahar ka nahi; LLM ka banaya number reject (hostile LLM test).
- String column pe `keep` training gate pe 400 (test).
- Live UI: events aur leaderboard training ke dauraan badalte hain (live run).
- Saare purane tests, `npm run build`, `alembic check`, interview PDF mein Phase 5 section.

---

## 10. Implementation mein design se kya alag hua (aur kyun)

| Design mein | Asal mein | Kyun |
|---|---|---|
| Run shuru/approve pe `202 Accepted` | Status code wahi purane (`201`/`200`), body mein `status: "queued"` | Purane clients aur tests na tootein; asli baat (API wait nahi karti) waisi hi hai |
| String column pe `keep` training gate pe 400 | Encoding gate pe hi 400 (sirf datetime/text role wale columns `keep` ho sakte hain). Purane runs ke `keep` columns training mein apne aap bahar, reason ke saath | Galti jitni jaldi pakdi jaaye utna achha; user ko encoding pe hi sahi option dikhta hai |
| Features ka alag gate | Features training approval ke andar hi (tick/untick) | Ek aur gate = ek aur click; features aur models ek saath decide karna aasaan hai |
| Chhota data | 20 se kam training rows pe training skip, saaf message ke saath | Itne kam data pe CV score bematlab hote; nakli score dikhane se behtar skip |
| Budget | Setting `TRAINING_BUDGET_CAP_SECONDS` (optional) user ke budget ke upar hard cap | Tests 3 second mein; production mein admin kharcha seemit kar sake |
| Stop | Stop check har agent/step ki shuruaat mein aur training ke har fold/trial ke beech | LangGraph mein stream todne se chalta subgraph nahi rukta (test ne pakda) |
| Complexity label | Har label ke saath uski har wajah (missing %, halki non-linearity bhi) | Live run mein "moderate" bina wajah ke dikha; label hamesha saboot ke saath |

**Live run (19 Dec, train.csv, asli Groq, alag worker process):** 5 models, budget 2 minute. Do models ke baad worker zabardasti band kiya: naye worker ne attempt 2 mein job uthaya, dono models rakhe, baaki 3 train kiye. XGBoost CV f1_macro 0.806 (#1), holdout 0.822; LLM recommendation number-check se pass. Regression ka live run nahi kiya; regression tests mein cover hai.

# Phase 7b Design: Anomaly Detection Lead Agent

> Status: ✅ Implemented (19 Dec 2026)
> Branch: `phase-7-specialist-agents` (7a commit `73ac34e` ke upar)
> Phase 7 order: Time-Series ✅ → **Anomaly** → NLP → Graph → Vision.

## 1. Goal

Bahut se users ke paas label nahi hota: unke paas transactions, sensor readings ya server logs hote hain, aur sawaal hota hai **"inmein ajeeb (unusual) rows kaunsi hain?"**. Tabular pipeline ko target chahiye, isliye woh is sawaal ka jawab nahi de sakti.

Phase 7b ek alag **Anomaly Detection Lead Agent** (LangGraph subgraph) banata hai. Ye bina label ke (unsupervised) models train karta hai, har row ko ek "unusual score" deta hai, user ke saath threshold tay karta hai, aur ek naya dataset version (`anomaly_scored`) plus ek registered model deta hai jo nayi rows ko score kar sake.

User ke faisle (19 Dec 2026):
1. **Agent user chunta hai** ("Goal: Find unusual rows"). Router sirf suggestion deta hai.
2. **Label sirf jaanch ke liye.** Models label kabhi nahi dekhte; label ho to usse asli metrics (PR-AUC, precision@k) nikalte hain. Label na ho to koi accuracy number nahi dikhega.
3. **Algorithms: scikit-learn + PyOD.**
4. **Threshold: agent suggest kare, user approve kare** (slider).

## 2. Flow (subgraph)

```
modality_router ── anomaly (user goal) ──► anomaly_lead
  START → anomaly_profiler          (rules: feature candidates, label candidates, size)
        → anomaly_problem           (LLM + fallback: features, optional label, expected share)
        → approve_anomaly_review ⏸  (user: features, label column, expected share)
        → anomaly_preparation       (LLM + fallback: missing values, categoricals, scaling, log)
        → approve_anomaly_prep ⏸    (approve / edit / reject)
        → anomaly_model_selection   (rules shortlist by data size + LLM choice)
        → approve_anomaly_training ⏸ (user: models, budget)
        → anomaly_training          (fit every model; label → holdout metrics, else stability)
        → anomaly_threshold         (rules: suggested cut-off from score distribution)
        → approve_anomaly_threshold ⏸ (user: slider over the real score histogram)
        → anomaly_evaluation        (score every row, new version "anomaly_scored", bundle, "why" per row)
        → recommendation            (Phase 5 wala agent: number check ke saath)
  → final_report
```

## 3. Architecture faisle

| # | Faisla | Kyun |
|---|---|---|
| 1 | **Router anomaly ko kabhi apne aap nahi chunta.** Start pe `modality: "anomaly"` (UI: "Goal → Find unusual rows"). Router sirf *suggestion* deta hai jab ek 0/1 column bahut rare ho (≤ 5%) ya naam mein `fraud / anomaly / outlier / attack / fault` ho. | Anomaly data normal table jaisa dikhta hai; galat guess se user ka sawaal hi badal jaata. |
| 2 | **Alag subgraph, shared services.** Agent contract, `step_run`, approvals, job queue, events, `model_candidates`, recommendation, registry, MLflow: sab reuse. | Master spec rule 20 (reusable services). |
| 3 | **Label kabhi feature nahi.** Review validator label ko features se hatata hai. Training mein label sirf metrics ke liye. | Spec: "Never allow ... data leakage." Label se seekha model "unsupervised" nahi rehta. |
| 4 | **Preparation model ke andar (sklearn `Pipeline`).** Missing fill (median / most frequent), categoricals (one-hot ≤ 20 levels, warna frequency encoding), optional `log1p` for skewed positive columns, scaling (robust / standard). Fit train rows pe hi. | Wahi steps nayi rows pe bhi chalte hain (`/predict`), aur holdout pe leakage nahi hota. |
| 5 | **Algorithms (registry):** Isolation Forest, LOF (`novelty=True`), One-Class SVM, Robust Covariance (sklearn); ECOD, COPOD, HBOS (PyOD). Data size ke rules se shortlist: LOF ≤ 50k rows, One-Class SVM ≤ 20k rows, Robust Covariance ≤ 30 features aur rows > 5 × features. Rules ke bahar wale model user chun sakta hai, warning ke saath (Phase 5 jaisa). | Bina tuning ke fast models (ECOD/COPOD) aur classic models dono; badi files pe slow models time budget nahi khaate. |
| 6 | **Score ek hi disha mein: zyada = zyada unusual.** Har model ka score rank-normalize hota hai (0-1, training rows ke percentile se) taaki models aur threshold comparable rahein. | sklearn mein "chhota = unusual" hota hai, PyOD mein ulta; ek convention se bugs nahi hote. |
| 7 | **Label ho tab:** stratified split, 70% tune/fit, 30% holdout (label models ko nahi dikhta, sirf scoring ke liye). Metrics: **PR-AUC (default)**, ROC-AUC, precision@k (k = asli positives ki ginti). Optuna sirf label hone pe chalta hai (objective = tune split pe PR-AUC). | Rare positives pe accuracy dhokha deti hai; PR-AUC imbalance pe honest hai. Holdout ko tuning nahi dekhti. |
| 8 | **Label na ho tab:** accuracy jaisa koi number nahi. Har model ke liye **stability** (data ke 3 alag 80% subsamples pe train karke saari rows ke scores ka Spearman correlation) aur **consensus** (baaki models ke average rank se correlation). UI saaf kehta hai: "Bina label ke ye accuracy nahi, sirf stability hai." Optuna nahi chalta (default params). | Spec: "Never invent model scores, metrics." Stability asli maapa hua number hai, accuracy ka dikhawa nahi. |
| 9 | **Threshold alag gate pe, training ke baad.** Agent asli score distribution se suggest karta hai: expected share (review se) ke aas paas sabse bada gap ("knee"), aur `median + 3.5 × MAD` rule. User slider se badal sakta hai aur har cut-off pe kitni rows flag hongi turant dikhta hai. | Threshold scores ke bina tay nahi ho sakta; user ka faisla tha "agent suggest, user approve". |
| 10 | **Output = naya dataset version `anomaly_scored`** (original columns + `anomaly_score` + `is_anomaly`), Parquet. Original file waisi hi. | Spec: "Preserve original datasets and create new dataset versions." |
| 11 | **"Ye row ajeeb kyun hai?"** Top 50 unusual rows ke liye har feature ka robust z-score (median/MAD, training rows se); sabse bade 3 features reason bante hain ("Amount 14× typical, hour = 3"). Rules, LLM nahi. | User ko list ke saath wajah chahiye; LLM se banayi wajah galat ho sakti hai. |
| 12 | **Registry: problem_type `anomaly_detection`.** Bundle = preparation + model + score-normalizer + threshold. `/predict` aur batch CSV wahi rehte hain; output har row ka `anomaly_score`, `is_anomaly`, top reasons. | Nayi rows bhi table hi hain, isliye naya endpoint nahi chahiye. |
| 13 | **LLM sirf choice aur explanation mein** (features/label, preparation plan, model choice, recommendation), validator ke peeche. Profiler, threshold, metrics, reasons: rules. | Numbers kabhi LLM se nahi. |

## 4. Approval kinds aur DB

- `approval_requests.kind` mein 4 naye: `anomaly_review`, `anomaly_prep_plan`, `anomaly_training_plan`, `anomaly_threshold` (migration check constraint badalta hai, 7a jaisa).
- Naya table nahi. `model_candidates` (keys `ad_isolation_forest`, `ad_ecod`, ...) aur `dataset_versions` (label `anomaly_scored`) reuse.
- Gates `app/agents/approval_gates.py` ke dispatch mein jud jaate hain.

## 5. API

- `POST /workflows` body mein `modality: "anomaly"` (target_column optional, ignore hota hai).
- Snapshot ke evaluation mein `anomaly`: histogram (40 bins), threshold, flagged count, top rows + reasons, label ho to metrics.
- `POST /models/{id}/predict` anomaly model pe `[{anomaly_score, is_anomaly, reasons}]` deta hai.

## 6. Windows risks

| Risk | Kya kiya |
|---|---|
| **PyOD → numba / llvmlite (compiled)** | Dono ke Windows wheels hain aur venv mein pehle se the (ydata-profiling ke saath). Smoke test: ECOD 1.5 s, COPOD 0.7 s, HBOS 3 s on 50k × 20; pickle ok. PyOD import fail ho to woh models "not installed" ke saath shortlist se bahar, sklearn wale chalte rahenge. |
| **numba ki pehli compile (JIT) slow** | Pehli call pe ~seconds; worker process lamba chalta hai isliye sirf ek baar. Budget mein gina jaata hai. |
| **LOF / One-Class SVM memory O(n²)** | Row limits (rule 5) aur fit ke liye sample cap 50k rows (scoring sab rows pe, batch mein). |
| **Threads** | Isolation Forest / LOF `n_jobs` = `AML_WORKER_CPUS`, Phase 5 jaisa. |

## 7. Kya nahi (baad mein)

- Time-series anomalies (sequence ke andar spike): 7a ke analysis mein outlier mask hai, alag agent baad mein.
- Autoencoder / deep models (PyTorch ke saath, 7c).
- Label se supervised training (user ka faisla: label hai aur prediction chahiye to tabular chalao).
- Drift monitoring (Phase 8).

## 8. Implementation order

1. `app/ml/anomaly/`: preparation pipeline, algorithm registry, score normalizer, metrics (PR-AUC, precision@k, stability, consensus), threshold suggestion, reasons, bundle. Unit tests.
2. Router suggestion + orchestrator branch + approval kinds migration + gates dispatch.
3. Agents: profiler, problem, review gate, preparation + gate, model selection + gate.
4. Training (candidates, events, budget, stop, Optuna only with label), threshold node + gate, evaluation (version, bundle, MLflow), recommendation reuse.
5. Registry: anomaly bundle in `/predict`, batch CSV, model card.
6. Frontend: Goal picker, 4 approval editors (threshold slider over histogram), results (histogram, top rows + reasons, metrics or stability), Models "Try it".
7. Tests end-to-end, docs, interview notes.

## 9. Done kab

- Bina label wala CSV → goal "anomaly" → review → prep → training → threshold → `anomaly_scored` version → register → `/predict` se nayi row ka score (test).
- Label column features mein kabhi nahi jaata, chahe user edit mein daale (test).
- Label ho to holdout metrics; label na ho to UI/API mein accuracy-type number nahi (test).
- Chhupaye gaye anomalies (synthetic data) top ranks mein aate hain (test).
- Threshold gate pe badla cut-off hi flagged count tay karta hai (test).
- Saare purane tests pass.

## 10. Implementation ke baad (19 Dec 2026)

- **Tests:** 16 naye (`tests/test_anomaly.py`): scores aur thresholds, label metrics aur stability, reasons, har detector planted anomalies ko upar rank karta hai aur pickle hota hai, label split pehle, end-to-end (label ke saath aur bina), label kabhi feature nahi, registered model nayi rows score karta hai (JSON + CSV), threshold pe reject, purane run ke output columns kabhi feature nahi. Kul **138 pass**. Migration upgrade → downgrade → upgrade theek, `alembic check` saaf.
- **Live check (asli API + alag worker + asli Groq LLM, 8,000 card transactions, 115 fraud):**
  - Auto routing **tabular** hi raha, `anomaly` sirf suggestion ("'is_fraud' marks rare cases (1.4%)").
  - LLM ne `is_fraud` ko label chuna (sirf jaanch ke liye), `txn_id` aur `timestamp` rules ne bahar kiye.
  - LLM preparation: median, auto, robust, log `amount` aur `distance_km` (skewness 19 aur 10).
  - LLM ne 6 detectors chune, metric PR-AUC; training + threshold ~60 s.
  - COPOD / ECOD / HBOS / OCSVM: holdout PR-AUC 1.0; Isolation Forest 0.97 precision; **LOF holdout 0.28** (neeche dekho).
  - 115 rows flagged, label ke 115 mein se 115 pakde; top row ki reasons: "amount = 3,472 is unusually high (typical 31.12)", "distance_km = 391.4 ...", "country = 'BR' is rare (0.39%)".
  - Register → production → API key se `/predict` 172 ms, nayi fraud-jaisi row `is_anomaly: true` reasons ke saath.
- **Design se badlaav / seekh:**
  - **LOF masking:** fraud rows ek doosre jaisi thi (ek chhota jhund). LOF padosiyon se tulna karta hai, to jhund ke andar fraud "normal" lagta hai. CV (kam rows) pe 1.0, holdout (zyada rows → bada jhund) pe 0.28. Code bug nahi; holdout ne pakda. Ranking CV pe hi rehti hai (holdout pe ranking = cheating).
  - Jo model pehle se perfect score pe hai (≥ 0.999) uski tuning nahi hoti, aur har model max 40 trials: budget bekaar nahi jaata.
  - Pichhle anomaly run ke columns (`anomaly_score`, `is_anomaly`) naye run mein kabhi feature nahi (doosra run `anomaly_scored` version pe chala tha aur woh list mein aa gaye the).
  - LangGraph checkpoint numpy number save nahi karta: node outputs `to_jsonable` se guzarte hain.
  - Recommendation ki rules wali line ab problem ke hisaab se: "cross-validated" (tabular), "backtest" (forecasting), "measured" (anomaly).

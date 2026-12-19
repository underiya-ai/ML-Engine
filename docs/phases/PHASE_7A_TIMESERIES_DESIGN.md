# Phase 7a Design: Time-Series Lead Agent

> Status: ✅ Implemented (19 Dec 2026)
> Branch: `phase-7-specialist-agents` (Phase 6 wale `main` ke upar)
> Phase 7 order (user ka faisla): **Time-Series → Anomaly → NLP → Graph → Vision**. Har ek ka alag design, code, tests aur commit.

## 1. Goal

Abhi router time-series data ko pehchaan leta hai (jaise "'Date' is a daily timeline"), lekin use **tabular** ki tarah hi chalata hai. Tabular pipeline har row ko alag maanti hai aur rows ko random shuffle karke CV karti hai. Time-series mein ye do galtiyan hain:
1. **Future se leakage:** random split mein kal ka data training mein aur aaj ka test mein chala jaata hai.
2. **Galat sawaal:** user ko "ek row ka Sales" nahi chahiye, use **aane wale din/hafton ka forecast** chahiye.

Phase 7a ek alag **Time-Series Lead Agent** (LangGraph subgraph) banata hai. Ye timeline samajhta hai, gaps bharta hai, chronological backtesting se forecasting models train karta hai, aur forecast plus uncertainty band deta hai.

## 2. Flow (subgraph)

```
modality_router ── time_series ──► time_series_lead
  START → ts_profiler            (rules: timestamp / target / series-id candidates, frequency)
        → forecast_problem       (LLM + fallback: target, timestamp, horizon)
        → approve_ts_review  ⏸   (user: timestamp, target, series filter / aggregation, horizon)
        → ts_analysis            (rules: gaps, trend, seasonality, stationarity, outliers)
        → ts_cleaning            (LLM + fallback: gap filling, outlier capping)
        → approve_ts_cleaning ⏸  (approve / edit / reject)
        → ts_cleaning_executor   (regular timeline → new dataset version "ts_cleaned", Parquet)
        → forecast_model_selection (rules shortlist + LLM choice)
        → approve_ts_training ⏸  (user: models, metric, budget, backtest windows)
        → ts_training            (rolling-origin backtest + Optuna, live leaderboard)
        → ts_evaluation          (last `horizon` points = holdout; refit on all; forecast + intervals)
        → recommendation         (Phase 5 wala agent hi: number check ke saath)
  → final_report
```

## 3. Architecture faisle

| # | Faisla | Kyun |
|---|---|---|
| 1 | **Router: regular timeline + numeric column ⇒ `time_series`.** Pehle tabular jeetta tha. Ab score ≥ 0.75 (regular timeline) ho aur kam se kam ek numeric column ho to time-series. Tabular suggestion ban jaata hai; user start pe `modality: "tabular"` dekar override kar sakta hai. | Date + Sales jaisa data lagbhag hamesha forecasting ke liye hota hai. Galat routing ka rasta (override) khula rehta hai. |
| 2 | **Alag subgraph, shared services.** Agent contract (analyze / prompt / fallback / validate), `step_run`, approvals, job queue, events, `model_candidates`, recommendation agent, registry, MLflow: sab reuse. Naya sirf time-series ka logic. | Master spec rule 20: "Build reusable services rather than duplicating logic between specialist agents." |
| 3 | **Review bhi ek gate (`ts_review`).** Plan = `{timestamp_column, target_column, series_column, series_value, aggregation, horizon}`. Ye usi validator se guzarta hai jaise baaki gates. | Tabular review ka special code nahi chahiye; approvals service generic rehti hai. |
| 4 | **7a mein ek series forecast hoti hai.** Agar ek timestamp pe kai rows hain (jaise har store ki), to user chunta hai: ek series (`Store = A`) ya sabka aggregate (sum / mean). | Multi-series (global) model alag problem hai; pehle ek series ko sahi karna. Saaf limitation docs mein. |
| 5 | **Univariate forecast (sirf target ki history).** Doosre columns (price, promo) features nahi bante. | Future ke liye unki values pata nahi hotin. Bina future values ke unhe use karna leakage hai. Exogenous regressors baad mein. |
| 6 | **Cleaning executor naya dataset version banata hai (`ts_cleaned`).** Regular timeline, gaps bhare hue, sirf `timestamp` + `target`. Original file waisi hi rehti hai. | Spec: "Preserve original datasets and create new dataset versions after transformations." |
| 7 | **Backtesting = rolling origin, expanding window.** K windows (default 3), har window ka test = `horizon` points, train = usse pehle ka sab kuch. Last `horizon` points **holdout** hain, tuning unhe kabhi nahi dekhta. | Time order kabhi nahi tootta, isliye leakage nahi hota. Wahi tareeka jo real forecast mein hota hai. |
| 8 | **Lag features sirf past se.** Boosting/linear models recursive forecast karte hain: har step ki prediction agle step ka lag banti hai. Rolling features `shift(1)` ke baad. | Leakage-free; training aur forecasting ka tareeka ek hi hai. |
| 9 | **Models:** Naive, Seasonal Naive (baseline), ETS (Holt-Winters), SARIMA, Prophet, Ridge on lags, LightGBM on lags, XGBoost on lags. Baseline hamesha shortlist mein. | Classic + strong ML (user ka faisla: "classic + chhote pretrained"). Deep learning forecaster PyTorch ke saath (7c) aayega. |
| 10 | **Metrics:** MASE (default), MAE, RMSE, sMAPE. Sab "lower is better". | MASE scale-free hai aur seasonal-naive se tulna karta hai (1.0 se kam = baseline se behtar). sMAPE zero ke paas tootta hai, isliye default nahi. |
| 11 | **Forecast interval = backtest errors se.** Har horizon step ke liye backtest ke absolute errors ka 80% / 95% quantile. | Har model pe ek jaisa, honest (asli errors se), aur model ke apne interval na hon tab bhi chalta hai. |
| 12 | **Saved model = final refit poori series pe.** Bundle mein forecaster, last timestamp, frequency, interval widths, history tail. Registry mein problem_type `forecasting`. Naya endpoint `POST /models/{id}/forecast {horizon}`. | Forecast hamesha sabse naye data ke baad se shuru hona chahiye. |
| 13 | **Rules-only agents jahan numbers ka sawaal hai** (profiler, analysis); LLM sirf choice aur explanation (target/horizon, cleaning plan, model choice, recommendation), validator ke peeche. | Spec: "Never invent model scores"; LLM sirf reasoning karta hai. |

## 4. Approval kinds aur DB

- `approval_requests.kind` mein 3 naye: `ts_review`, `ts_cleaning_plan`, `ts_training_plan` (migration check constraint badalta hai).
- Naya table nahi. `model_candidates` (algorithm keys `ts_ets`, `ts_lightgbm`, ...) aur `dataset_versions` (label `ts_cleaned`) reuse.
- Gates ka ek dispatch module (`app/agents/approval_gates.py`): kind → payload / validate_edit / proposed_plan. Services ab tabular `gates` ko seedha import nahi karti.

## 5. API

- Workflow APIs wahi. Snapshot mein `modality: "time_series"` aur evaluation mein `forecast` (history tail, holdout actual vs predicted, future forecast + interval).
- `POST /api/v1/models/{id}/forecast?version=N` body `{"horizon": 14}` → `[{timestamp, forecast, lower_80, upper_80, lower_95, upper_95}]`. API key ya JWT (`model:predict`). Horizon 1 se 365 tak, aur training horizon se 3 guna tak.
- `/predict` forecasting model pe 400 `use_forecast` deta hai.

## 6. Windows risks

| Risk | Kya kiya |
|---|---|
| **Prophet ko cmdstan (C++) chahiye** | `prophet` 1.1+ ka Windows wheel apna cmdstan saath laata hai, compiler nahi chahiye. Smoke test is machine pe pass hua (2.2 s fit). Prophet import fail ho to woh model shortlist se "not installed" reason ke saath bahar, baaki chalta hai. |
| **cmdstan ki temp files / lambe path** | Prophet `%TEMP%` mein likhta hai. `STORAGE_ROOT` ka chhota path check (Phase 2) wahi rehta hai. |
| **SARIMA lambi series pe slow** | 3,000 points se upar SARIMA shortlist se bahar (warning ke saath user phir bhi chun sakta hai). Seasonal period 52 se upar ho to seasonal order band. Budget deadline har fit ke beech check. |
| **statsmodels warnings ka shor** | Fit ke andar `ConvergenceWarning` dabaye jaate hain; fail hua fit "failed" candidate banta hai, poora run nahi. |
| **Threads** | LightGBM/XGBoost `n_jobs` wahi worker setting (`AML_WORKER_CPUS`). |

## 7. Kya nahi (baad mein)

- Multi-series global model, hierarchical forecasting.
- Exogenous regressors (holidays, promo, price).
- Deep learning forecaster (PyTorch ke saath).
- Drift monitoring (Phase 8).

## 8. Implementation order

1. `app/ml/timeseries/`: series loading, frequency, regularize, analysis, features, models, backtest, bundle. Unit tests.
2. Router policy + orchestrator branch + approval kinds migration + gates dispatch.
3. Agents: profiler, forecast_problem, review gate, analysis, cleaning + gate + executor, model selection + gate.
4. Training + evaluation nodes (reuse candidates, events, budget, stop), recommendation reuse.
5. Registry: forecasting bundle, `/forecast` endpoint, card.
6. Frontend: pipeline steps, approvals (ts review / cleaning / training), forecast chart, Models "Try it" forecast.
7. Tests end-to-end, docs, interview notes.

## 9. Done kab

- Daily sales CSV upload → router `time_series` → review → cleaning version banta hai → models train → holdout metrics + forecast chart → register → `/forecast` se future values (test).
- Backtest mein koi test point training se pehle ka nahi (test).
- Gaps wali series regular ho jaati hai, original file nahi badalti (test).
- Override `modality: "tabular"` purana rasta chalata hai (test).
- Saare purane tests pass.

## 10. Implementation ke baad (19 Dec 2026)

- **Tests:** 22 naye (`tests/test_timeseries.py`), kul 122 pass. Migration upgrade → downgrade → upgrade theek, `alembic check` saaf.
- **Live check (asli API + alag worker + asli LLM, 2 stores ki 2 saal ki daily sales):** router ne `time_series` chuna; LLM ne target `units_sold` aur horizon proposed kiya; review mein `store = Delhi` aur horizon 28 chuna; analysis: weekly season (0.68), trend up, 9 gaps; LLM cleaning plan (linear + 1 value smooth); naya version `ts_cleaned`; LLM ne 5-6 models chune; training worker mein ~130 s; SARIMA jeeta (backtest MASE 0.793, holdout 0.776); register → production → API key se 14-din ka forecast 147 ms.
- **Design se badlaav:**
  - Main season = **sabse chhota strong season**, kam se kam 3 cycles ke saath (365-din ka season 2 saal mein overfit hota tha). Lambe season "also" mein dikhte hain.
  - Backtest ki minimum length ab season pe nirbhar nahi; season maangne wale models (Seasonal Naive) khud fail hote hain, poora run nahi.
  - Series-id column ka rule: (timestamp, column) jodi unique aur column ki values per-timestamp rows ke aas-paas (warna `Promo`, `Sales` bhi id ban jaate).
  - Model card mein series ke last 120 points, taaki Models page ka forecast chart history ke saath dikhe.

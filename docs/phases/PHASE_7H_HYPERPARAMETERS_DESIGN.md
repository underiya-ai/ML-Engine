# Phase 7H: Hyperparameters set by the user (Auto / Manual) — Design

Status: implemented (25 Dec 2026). NLP SetFit-on-Kaggle ([PHASE_7R2_NLP_SETFIT_GPU_DESIGN.md](PHASE_7R2_NLP_SETFIT_GPU_DESIGN.md)) se pehle banega.

User ki shikayat: "hyper parameter hamare hisaab se aur user ke hisaab se set hone chahiye, agent ne khud se set kar liye hai". Abhi:
- GNN (GCN/GraphSAGE): hidden 64, dropout 0.5, lr 0.01 code mein fixed; epochs early stopping se.
- Baaki saare models: Optuna code mein likhi ranges ke andar khud dhundhta hai. User kuch nahi badal sakta.

User ke faisle (20 Dec 2026):
- Har model ke saath **Auto** (default) ya **Manual**.
- **Saare agents**: tabular, time-series, anomaly, NLP, graph.

## 1. User ko kya dikhega

Training approval mein har chune hue model ki row pe ek "Hyperparameters: Auto ▾" control:

- **Auto:** aaj jaisa. Agent Optuna se hamari default ranges mein dhundhta hai. Jin models mein tuning nahi hoti (GNN, SetFit), unke liye hamari default values.
- **Manual:** har parameter ki line, jisme hamari default aur hamari allowed seema (rules) likhi ho. Har line pe teen choice:
  - *Auto*: ye parameter agent dhundhe (default range mein).
  - *Fixed*: user ek value de, jaise `max_depth = 8`.
  - *Range*: user min-max de (hamari seema ke andar), Optuna sirf usme dhundhe.
  - Category wale parameter (jaise `class_weight`) ke liye fixed value, ya kuch options ka chhota set.
- Jin models mein tuning hoti hi nahi (GNN, SetFit, baselines), wahan sirf *Fixed* aur *Default*.

Results mein har parameter ke saath likha aayega ki wo kisne tay kiya: **set by you** ya **tuned by agent**. Screenshot wali "Best hyperparameters" table mein bhi yahi dikhega.

## 2. Kaise banega (ek shared system, har model dobara nahi likhna)

| # | Faisla | Kyun |
|---|---|---|
| H1 | **Search space padhna:** har registry ka `space(trial, ...)` ek "recording trial" ke saath ek baar chalaya jaata hai. Wo har `suggest_int / suggest_float / suggest_categorical` ka naam, type, min, max, log aur choices note karta hai. Isse har model ki parameter list apne aap ban jaati hai. | 86 `suggest_*` calls (tabular 45, time series 19, NLP 15, anomaly 7) ko dobara likhna nahi padta. Naya model aaye to wo bhi apne aap. |
| H2 | **User ki choice lagana:** Optuna ke trial ko ek `OverrideTrial` mein lapet ke diya jaata hai. Fixed parameter pe wo user ki value deta hai, aur Range pe Optuna ko user ki chhoti range. Model ka code nahi badalta. | Ek jagah ka code, saare Trainers (tabular, NLP, graph feature models, anomaly, time series) pe lagu. |
| H3 | Saare parameter Fixed hon to tuning nahi hoti. Model ek baar user ki values se CV hota hai, aur budget doosre models ko milta hai. Baseline (pehla fit) bhi user ki fixed values se hota hai. | Faltu trials nahi. |
| H4 | **Validation server pe, gate mein:** value hamari seema mein ho, int pe int, log range mein min > 0, min ≤ max, category list ke andar ho, aur parameter us model ka hi ho. Galat ho to `400 invalid_plan` aur har galti ka reason (jaise "dropout: must be between 0 and 0.9"). | Agents aur user dono same rules se check hote hain (Phase 4 ka principle). UI bhi check karta hai, lekin asli rule server pe. |
| H5 | **Hamari seema = hamari default range**, aur jahan zaroori ho wahan thodi badi "allowed" range (jaise `n_estimators` default 50-500, allowed 10-2000). Ye ek chhoti table `ml/hyperparams.py` mein. | User ko azaadi mile, lekin ghanton chalne wali ya crash karne wali values na ja sakein. |
| H6 | **GNN aur SetFit** ke liye parameter list haath se: GNN `hidden` (8-512), `lr` (1e-4 - 0.1), `dropout` (0-0.9), `weight_decay` (0-0.01), `max_epochs` (10-2000), `patience` (5-200); SetFit `lr`, `pairs_per_text`, `max_pairs`, `batch`. Sirf Fixed (in pe Optuna nahi chalta). Kaggle GPU pe bhi wahi values jaati hain. | Ye `DEFAULTS` dict se chalte hain, `space()` se nahi. |
| H7 | Plan mein naya field: `hyperparams: {model: {param: {"mode": "fixed", "value": 8} | {"mode": "range", "low": 2, "high": 12} | {"mode": "choices", "values": [...]}}}`. Khaali = Auto. Retry pe pehle se trained models ki values nahi badalti. | Purane plans aur runs bina badlaav ke chalte hain. |
| H8 | Agent kabhi hyperparameters ka suggestion nahi deta (LLM numbers nahi banata). Wo sirf Auto chunta hai; Manual sirf user. | "Never invent numbers" rule. |

## 3. Code

- **NEW** `ml/hyperparams.py`: `RecordingTrial`, `describe(algorithm_registry, key, problem/ctx) -> [ParamSpec]`, `OverrideTrial`, `validate(plan_hyperparams, specs) -> errors`, aur GNN/SetFit ki haath se likhi specs.
- `ml/train.py` (shared Trainer), `ml/anomaly/train.py`, `ml/timeseries/backtest.py`: `algo.space(trial, ...)` ki jagah `algo.space(OverrideTrial(trial, overrides), ...)`, baseline mein fixed values, aur sab fixed ho to tuning skip.
- `ml/graph/gnn.py` + remote template: plan ki values `DEFAULTS` ke upar.
- Har gate (tabular, timeseries, anomaly, nlp, graph): payload mein har shortlisted model ki `param_specs`, aur `hyperparams` ki validation.
- `model_candidates.params` ke saath `params_source: {param: "user" | "agent"}` (details mein, schema badlaav nahi).
- Frontend: training approval mein shared `HyperparamEditor` component (Auto/Manual, har parameter ki line, seema ka hint, galti wahi line pe), aur results ki table mein "set by you / tuned by agent".

## 4. Windows / performance risks

| Risk | Hal |
|---|---|
| Galat value se model crash ya ghanton chale | Seema (H5) + budget ki limit pehle jaisi; crash = sirf woh model failed, reason ke saath. |
| Time-series space `ctx` pe depend (season length) | Recording usi run ke `ctx` se gate banate waqt. |
| Conditional parameters (ek value pe doosra parameter) | Recording jo path deti hai uske parameter dikhte hain. Baaki Auto rehte hain, aur Manual mein unknown naam refuse hota hai (H4). |

## 5. Tests

- Recording: har registry ke har model ki spec bane, aur default range code se match kare.
- Fixed value sach mein model tak pahunche (fitted estimator ka attribute check).
- Range: Optuna ke saare trials range ke andar.
- Sab fixed ho to trials = 1.
- Validation: seema ke bahar, galat type, min > max, unknown parameter, log range mein 0: sab 400 reason ke saath.
- GNN: hidden/dropout user ki value se train ho (local aur fake Kaggle dono).
- Purana plan (bina `hyperparams`) pehle jaisa chale.
- Har gate (5 agents) mein ek test.

## 6. Implementation order

1. `ml/hyperparams.py` + unit tests.
2. Shared Trainer, phir anomaly aur time-series trainers.
3. GNN (local + Kaggle template) aur SetFit defaults.
4. Paanchon gates: specs payload + validation.
5. Frontend editor + results labels.
6. Notes + PDF + journey.

## 7. Done kab

Saare tests pass. Har agent ke training approval pe Manual mein value daal ke run karo: leaderboard aur "Best hyperparameters" mein wahi value "set by you" ke saath dikhe.

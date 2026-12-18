# Phase 3 Design: Agent Architecture

**Status:** ✅ Implemented (18 Dec 2026), 63 tests pass, real Groq run on train.csv: start 6 s, resume 7 s, all 7 LLM agents valid on the first answer.

**Design se alag kya hua (implementation ke dauraan):**
- Profiler aur Encoding agents ka pehla provider **Groq** hai (Gemini fallback). Live run mein Gemini wale profiler ne 139 s liye, Groq ne 2 s.
- Paused (review) ya failed subgraph apni state parent ko tab tak nahi deta jab tak woh khatam na ho. Isliye service `get_state(subgraphs=True)` se dono ki state milake padhti hai: review ke waqt agent outputs dikhte hain, aur failure se pehle bane stages versions bante hain.
- Executors aur deterministic steps (`modality_router`, `human_review`, `cleaning_executor`, `encoding_executor`, `scaling_executor`, `final_report`) bhi `agent_runs` mein `source=rules` ke saath record hote hain, taaki timeline poori ho.
- Target pe sirf ek hi action allowed hai: missing target wali rows hatana (`drop_missing_rows`).
- Phase 2 ka chhoota hua kaam bhi kiya: Windows path-length check startup pe (`STORAGE_ROOT` ≤ 71 characters, ya LongPathsEnabled).
**Pichla phase:** [Phase 2](PHASE_2_DESIGN.md) (dataset versions, saved profiles, data quality)

---

## 1. Scope

Master spec Phase 3 mein ye maangta hai:
- Master ML Orchestrator
- LangGraph state management
- Tabular Lead Agent
- Tabular specialist sub-agents
- Structured agent outputs

Abhi ek hi seedhi pipeline hai (`tabular_prep`): profile → summary → column roles → approval → cleaning → encoding → scaling. Isme ye kamiyan hain:

| # | Abhi ki problem | Asar |
|---|---|---|
| 1 | Koi orchestrator nahi. Har dataset seedha tabular pipeline mein jaata hai. | Time-series ya text data bhi tabular ki tarah treat hota hai. Phase 7 ke agents jodne ki jagah nahi. |
| 2 | Cleaning, encoding aur scaling ke LLM plan **Pydantic se validate nahi hote** (sirf `parse_llm_json`). Executor anjaan action chupchaap chhod deta hai. | Galat plan ka pata nahi chalta. User ko lagta hai sab hua, jabki kuch actions skip hue. |
| 3 | Pipeline ko **target column** pata hi nahi. | Agent target column ko hata sakta hai, ya scale/encode kar sakta hai. Master spec: *"Never allow an agent to silently remove a target variable."* |
| 4 | Agents Phase 2 ke saved EDA/Quality results use nahi karte. Profile dobara compute hota hai, aur poora profile JSON har prompt mein jaata hai. | Slow, mehenga, aur bada prompt = LLM ki galti ka zyada chance. |
| 5 | Koi record nahi ki kis agent ne kab, kis model se, kitne time mein, kya output diya. | Debugging aur audit mushkil. UI sirf final state dikha sakta hai. |
| 6 | LLM call fail (429 rate limit, timeout, invalid JSON) = poora workflow fail. | Groq free tier pe aksar hota hai. |

**Is phase mein nahi:**
- Model training, Optuna, evaluation, recommendation (Phase 5). Model Selection Agent bhi Phase 5 mein, training ke saath.
- Feature engineering aur feature selection (Phase 5, master spec ke hisaab se).
- Approval Center UI aur approval requests table (Phase 4). Abhi ka single approval step rahega, bas usme target confirm karna jud jaayega.
- Time-Series, NLP, Vision, Anomaly, Graph agents (Phase 7). Orchestrator unhe **pehchanega** aur saaf batayega, lekin chalayega sirf tabular.
- Background job queue (Phase 8).

---

## 2. Main design decisions

### 2.1 Do level: Orchestrator graph + specialist subgraphs

```
Master Orchestrator (parent graph)
 ├─ intake            : workflow request + dataset version + (optional) target
 ├─ modality_router   : data kis type ka hai? (tabular / time_series / text / image / graph)
 ├─ dispatch ──► Tabular Lead Agent (subgraph)        ← Phase 3
 │            └► unsupported_modality (saaf message)  ← Phase 7 ke agents yahan judenge
 └─ final_report      : kaunse agents chale, kya faisle hue, kaunse versions bane
```

- Tabular Lead Agent ek **compiled subgraph** hai jo parent graph mein node ki tarah juda hai. Dono ek hi Postgres checkpointer share karte hain, isliye subgraph ke andar ka `interrupt()` (approval) bhi restart ke baad resume hota hai.
- Phase 7 mein naya specialist = naya subgraph + router mein ek entry. Orchestrator ka code nahi badlega.

**Kyun:** Master spec: *"Do not force all datasets through a single generic ML pipeline"* aur *"Implement orchestration using LangGraph StateGraph and modular subgraphs."*

### 2.2 Modality router: pehle rules (evidence), phir faisla

Router LLM se data ka type nahi poochhta. Phase 2 ke saved EDA profile se deterministic signals nikalta hai:

| Modality | Signal (evidence) |
|---|---|
| time_series | Datetime column jo lagbhag sorted aur regular interval wala ho (frequency detect hoti hai), aur numeric columns |
| text | Text column jiski average length > 50 characters aur unique ratio high |
| image | Column ki values image paths/URLs (`.jpg`, `.png`) |
| graph | `source`/`target` ya `from`/`to` jaise do ID columns (edge list) |
| tabular | Default: baaki sab |

- Har modality ka score aur evidence list workflow mein save hoti hai, aur UI pe dikhti hai ("Ye time-series lagta hai kyunki `Date` column daily frequency mein hai").
- Ek dataset mein kai signals ho sakte hain (jaise Date column wali sales table). Phase 3 mein: agar tabular chala sakte hain to tabular chalega, aur baaki modalities **suggestions** ki tarah report mein dikhengi.
- User start pe modality khud bhi chun sakta hai (override). Abhi sirf `tabular` chalne layak hai.

**Kyun rules, LLM kyun nahi:** Ye factual sawaal hai (column ka type, interval). Rules testable hain, free hain, aur har baar same jawab dete hain. LLM routing tab aayega jab sach mein judgement chahiye (Phase 7, jaise "text column feature hai ya main input?").

### 2.3 Agent contract: har agent ek jaisa

Har sub-agent ek `AgentSpec` se bana hoga:

```python
AgentSpec(
    name="missing_values",
    version=1,
    output_model=MissingValuePlan,     # Pydantic
    analyze=...,      # deterministic evidence (pandas), LLM nahi
    plan=...,         # LLM: evidence se faisla + reason (optional)
    validate=...,     # semantic checks: column exist karta hai? target ko chhoota to nahi?
    fallback=...,     # LLM na mile / invalid ho to deterministic default policy
)
```

Ek shared `run_agent()` har agent ko chalata hai:
1. `analyze` chalata hai (evidence).
2. `plan` chalata hai: LLM call → JSON → **Pydantic validation**.
3. Validation fail ho to **ek baar repair**: error message ke saath LLM ko dobara bhejta hai.
4. Phir bhi fail, ya LLM configured hi nahi, to `fallback` policy (jaise missing numeric = median). Output pe `source: "fallback"` likha jaata hai. Chupchaap nahi.
5. `validate`: har action check hota hai. Galat action **reject** hota hai aur reason ke saath record hota hai (skip silently nahi).
6. Ek `agent_runs` row likhta hai (section 2.6).

**Kyun:** Master spec: *"Use typed Pydantic state models and structured outputs"* aur *"Never let LLMs directly execute arbitrary Python."* Ek jagah contract hone se naye agent mein ye safety bhoolna mumkin nahi.

### 2.4 Tabular Lead Agent ke sub-agents (Phase 3)

```
Tabular Lead Agent (subgraph)
 1. data_profiler            analyze: saved EDA profile (Phase 2)          LLM: summary (Gemini)
 2. data_quality             analyze: saved Quality report (Phase 2)       LLM: nahi
 3. column_roles             analyze: column kinds                         LLM: har column ka role
 4. problem_identification   analyze: target diya ho to classification/regression rules
                                                                          LLM: sirf jab target na ho → candidates + reason
 5. ⏸ human_review           user: target confirm + columns hatana (interrupt)
 6. missing_values  ┐ parallel  analyze: missing % per column            LLM: fill strategy per column
 7. outliers        ┘           analyze: IQR / 3×IQR counts               LLM: clip / log1p / keep
 8. data_cleaning            plan COMPOSE karta hai (deterministic): approved removals + 6 + 7
                             + quality findings (duplicates, constant columns, category variants)
                             → executor (pandas) → v2 "cleaned"
 9. encoding                 LLM: method per categorical column  → executor → v3 "encoded"
10. scaling                  LLM: method per numeric column      → executor → v4 "scaled"
```

**Badlaav jo zaroori hain:**
- **Cleaning plan ab LLM nahi likhega.** Missing Value aur Outlier agents apne kaam ke liye LLM use karte hain. Data Cleaning agent unke validated outputs ko jodta hai. Ek bada, galti-prone prompt ki jagah do chhote, focused prompts.
- Missing Value aur Outlier agents **ek saath (parallel)** chalte hain (LangGraph fan-out), kyunki dono ek doosre pe depend nahi karte.
- Target column ko koi bhi executor **chhoo nahi sakta**: drop, fill, clip, encode, scale sab pe deterministic guard. Ye LLM pe nahi chhoda.
- Approval step pe user target bhi confirm karta hai. Agent ne target suggest kiya ho to woh pehle se selected aata hai, lekin user badal sakta hai.

**Master spec ke baaki tabular sub-agents** (Feature Engineering, Feature Selection, Model Selection, Training, HPO, Evaluation, Recommendation) Phase 5 mein isi subgraph mein `scaling` ke baad judenge.

### 2.5 State: chhota typed state, bada data DB/files mein

- Graph state **Pydantic models** ka hoga (`OrchestratorState`, `TabularState`), TypedDict ki jagah.
- State mein sirf IDs, paths aur chhote structured outputs. Poora EDA profile state mein **nahi** jaata; woh `dataset_profiles` mein pehle se hai, agent ID se padhta hai.
  - **Kyun:** Checkpointer har step ke baad poora state save karta hai. 10 steps × bada profile = database phoolta hai.
- Har agent apni ek key likhta hai (`state.agents["missing_values"]`), isliye parallel agents ek doosre ka output overwrite nahi karte (LangGraph reducer).

### 2.6 `agent_runs` table: har agent ka record

| Column | Kya |
|---|---|
| workflow_id, organization_id | Kis workflow ka (tenant filter) |
| agent, agent_version | Jaise `missing_values` v1 |
| status | running / succeeded / failed / fallback |
| source | llm / fallback / rules |
| provider, model | Jaise groq / llama-3.3-70b |
| attempts | 1 = pehli baar valid, 2 = repair ke baad |
| started_at, duration_ms | Kitna time laga |
| output (JSONB) | Validated output |
| rejected (JSONB) | Validation mein reject hue actions + reason |
| error | Fail ho to message |

- UI ka agent timeline isi table se banega. **Asli data hai, banawati progress nahi** (master spec: *"Never display fake training progress"*).
- Resume ya retry pe agent dobara chale to nayi row banti hai, purani rehti hai (history).

### 2.7 LLM gateway: retry, fallback provider, timeout

`core/llm.py` mein ek function: `complete_json(prompt, model_cls, preferred="groq")`.
- Timeout (60 s).
- 429/5xx pe backoff ke saath 3 retry.
- Pehla provider fail ho aur doosra configured ho to doosre pe (Groq ↔ Gemini).
- Kaunsa provider/model chala, ye return karta hai (agent_runs mein jaata hai).

### 2.8 Prompt injection se bachav

- Column names aur sample values prompt mein **JSON data block** ki tarah jaate hain, instructions se alag, aur clearly "data" mark hote hain.
- LLM ka output sirf fixed `Literal` choices mein se ho sakta hai; validator har column ko asli column list se check karta hai.
- LLM kabhi Python ya shell nahi chalata. Galat output ka sabse bura asar = ek reject hua action, jo record hota hai.

### 2.9 Purane workflows

- Purane `tabular_prep` workflows ka checkpoint purane state shape mein hai. Unhe naye graph se resume nahi kar sakte.
- **Faisla:** `workflows.type` se graph chuna jaata hai. Runtime mein graph registry: `tabular_prep` (legacy, sirf dekhna aur resume) aur `ml_workflow` (naya, default). Naye runs hamesha `ml_workflow` honge.
- Legacy graph ka code Phase 4 ke baad hata sakte hain, jab koi purana run approval pe ruka na ho.

---

## 3. Database

**Naya table `agent_runs`** (section 2.6). Index: `(workflow_id, started_at)`, `organization_id`.

**`workflows` mein naye columns:**
| Column | Kya |
|---|---|
| `target_column` (nullable) | User ne start pe diya ya approval pe confirm kiya |
| `modality` (nullable) | Router ka faisla, jaise `tabular` |
| `routing` (JSONB, nullable) | Har modality ka score + evidence |

`type` ki allowed values: `tabular_prep` (legacy), `ml_workflow`. Status values wahi rahengi, bas ek nayi: `unsupported` (data tabular nahi aur us type ka agent abhi nahi bana).

Migration: naye columns nullable, purane rows pe `type = 'tabular_prep'` pehle se hai. Downgrade test hoga.

---

## 4. API (`/api/v1`)

| Endpoint | Badlaav |
|---|---|
| `POST /workflows` | Body mein optional `target_column` aur `modality` (override). Naya run `ml_workflow` banta hai. |
| `GET /workflows/{id}` | Naye fields: `modality`, `routing`, `target_column`, `agents` (agent_runs ka list), aur har agent ka structured output. Legacy runs ka response pehle jaisa. |
| `POST /workflows/{id}/resume` | Body mein `columns` (pehle jaisa) + optional `target_column` (confirm/badalna). |
| `GET /workflows/{id}/agents` | Agent runs ki poori history (retries samet). |

---

## 5. Frontend

- **Pipeline page, start:** target column ka dropdown (optional), aur "Auto-detect" option.
- **Routing card:** detected modality, evidence, aur dusri modalities ke suggestions.
- **Agent timeline:** har sub-agent ka status, source (LLM / fallback / rules), model, time. Click karne pe uska structured output aur reject hue actions.
- **Approval step:** target confirm/badalna + columns hatana. Target column ko hatane ki list mein select hi nahi kar sakte.
- Legacy runs pehle jaise dikhte rahenge.

---

## 6. Naye/badle files (backend)

| File | Kya |
|---|---|
| `app/agents/base.py` | `AgentSpec`, `run_agent()`, repair aur fallback logic |
| `app/agents/schemas.py` | Saare agent outputs ke Pydantic models |
| `app/agents/orchestrator/router.py` | Modality signals + scores (deterministic) |
| `app/agents/orchestrator/graph.py` | Master orchestrator graph |
| `app/agents/tabular/*.py` | Har sub-agent ki ek file (profiler, quality, column_roles, problem, missing_values, outliers, cleaning, encoding, scaling) |
| `app/agents/tabular/graph.py` | Tabular Lead Agent subgraph |
| `app/agents/guards.py` | Target protection aur column checks (executors ke liye shared) |
| `app/core/llm.py` | `complete_json()` gateway |
| `app/models/agent_run.py` + migration | Naya table + workflow columns |
| `app/workflows/runtime.py` | Graph registry (type ke hisaab se) |
| `app/services/workflows.py` | Naya snapshot, agent runs, target |
| Purane `app/agents/*_executor.py` | Executors wahi rahenge (pandas/sklearn), bas target guard aur validated plan lenge |

Koi nayi dependency nahi. Sab pehle se installed hai.

---

## 7. Windows compatibility risks

| # | Risk | Asar | Bachav |
|---|---|---|---|
| 1 | Parallel nodes (missing_values + outliers) LangGraph threads mein chalte hain | Do threads ek saath DB connection maangein | SQLAlchemy session per agent run (thread-local nahi share). Checkpointer pool `max_size=10` kaafi hai. Test mein parallel run. |
| 2 | Pydantic state ka checkpoint serialization (PostgresSaver ka JsonPlus/msgpack) | Restart ke baad state load na ho | Restart-and-resume test naye graph ke saath (Phase 1 jaisa: pool band → naya graph → resume). |
| 3 | Subgraph ke andar `interrupt()` | Resume parent pe karna padta hai | Test: approval pe ruka → restart → resume → complete. |
| 4 | Groq rate limit (429) aur network timeout | Workflow fail | Gateway retry + backoff + provider fallback + deterministic fallback policy. |
| 5 | Lambi request (kai LLM calls ek request mein) | IIS timeout | Abhi bhi request ke andar (Phase 8 tak). Parallel agents se time kam. README mein note. |
| 6 | Nayi dependency | Install fail | Koi nayi dependency nahi. |

---

## 8. Implementation order (chhote commits)

1. LLM gateway `complete_json()` + tests (fake LLM).
2. Agent contract `base.py` + `agent_runs` model + migration + tests (validation, repair, fallback, reject).
3. Pydantic output schemas + target guards; executors validated plan lete hain.
4. Tabular sub-agents (ek-ek karke), har ek ke tests.
5. Tabular subgraph (parallel fan-out, approval with target).
6. Modality router + orchestrator graph + graph registry (legacy bhi).
7. API + snapshot + frontend (target, routing card, agent timeline).
8. Restart-and-resume test, real-LLM smoke run.
9. Docs: README, PROJECT_JOURNEY, interview notes PDF (aur notes mein validation wali baat sahi karna).

---

## 9. Done kab maana jaayega

- Naya workflow orchestrator se chalta hai; tabular data tabular subgraph mein jaata hai; time-series jaisa data `routing` mein evidence ke saath pehchana jaata hai.
- Har agent ka output Pydantic se validate hota hai. Invalid output pe repair, phir fallback, aur `agent_runs` mein `source` sahi likha hota hai (tests).
- Target column kabhi drop, fill, encode ya scale nahi hota, chahe LLM bole (test with a malicious fake plan).
- Missing Value aur Outlier agents parallel chalte hain.
- Approval pe ruka workflow server restart ke baad resume hota hai (test).
- Purane `tabular_prep` runs dekhe aur resume kiye ja sakte hain.
- Saare purane 44 tests + naye tests pass. `npm run build` pass. `alembic check` saaf.
- Interview notes PDF mein Phase 3 ka section.

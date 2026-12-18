# Phase 4 Design: Human-in-the-Loop

**Status:** ✅ Implemented (18 Dec 2026), 73 tests pass, `alembic check` clean, asli Groq run (train.csv) ne chaaron gate, ek galat edit (400) aur ek sahi edit ke saath v2/v3/v4 banaye. Design approved (18 Dec 2026). Faisle: har plan pe approval (review, cleaning, encoding, scaling); approval pe plan edit ho sakta hai aur edit bhi validate hota hai; fail hua workflow checkpoint se retry hota hai.
**Pichla phase:** [Phase 3](PHASE_3_DESIGN.md) (orchestrator, Tabular Lead Agent, agent_runs)

---

## 1. Scope

Master spec Phase 4 mein ye maangta hai:
- Approval requests
- Approval UI
- Workflow interruption
- Persistent checkpoints
- Workflow resume and recovery

Abhi kya hai aur kya kami hai:

| # | Abhi | Kami |
|---|---|---|
| 1 | Sirf ek jagah rukna (review: target + columns) | Cleaning, encoding, scaling ke plan bina dekhe chal jaate hain |
| 2 | Approval sirf graph ke `interrupt()` mein hai | Koi record nahi: kisne, kab, kya approve kiya, kya badla. Ek jagah saare pending approvals nahi dikhte |
| 3 | Plan sirf accept ho sakta hai | User agent ka plan theek nahi kar sakta; galat lage to poora run dobara |
| 4 | Fail = khatam | LLM down ya bug ke baad poora kaam dobara karna padta hai |
| 5 | Server crash pe run "running" mein atak jaata hai | Hamesha ke liye running dikhta hai |
| 6 | Run ko rokne ka tareeka nahi | Galat run cancel nahi kar sakte |

Persistent checkpoints (PostgresSaver) Phase 1 se hain; ye phase unka poora use karta hai.

**Is phase mein nahi:**
- Email/Slack notifications (master spec "Notifications" shared service; baad mein)
- "Four-eyes" rule (jo run start kare woh khud approve na kare): enterprise option, baad mein
- Chalte hue (running) run ko beech mein rokna: run request ke andar chalta hai, isliye Phase 8 (background workers) ke baad
- Expired approvals ko apne aap band karne wala scheduler (Phase 8); abhi expiry padhte waqt check hoti hai

---

## 2. Main design decisions

### 2.1 Chaar approval gates

```
Tabular Lead Agent:
  ... problem_identification
  → ⏸ review            (target + columns to remove)        [Phase 3 se]
  → missing_values ∥ outliers → data_cleaning
  → ⏸ approve_cleaning  (composed cleaning plan)            [naya]
  → cleaning_executor → encoding
  → ⏸ approve_encoding  (method per categorical column)     [naya]
  → encoding_executor → scaling
  → ⏸ approve_scaling   (scaler per numeric column)         [naya]
  → scaling_executor
```

- Har gate ek `interrupt()` hai. Pipeline rukti hai, checkpoint Postgres mein save hota hai, aur din baad bhi (server restart ke baad bhi) wahin se chalti hai.
- Har gate ke paas teen raaste: **approve**, **approve with edits**, **reject**.
- **Reject** = workflow `cancelled`. Jo stages pehle ban chuke (jaise cleaned version) woh versions ki tarah bache rehte hain; aage kuch nahi chalta.

**Kyun har plan pe:** aapka faisla. Data badalne wala har kadam insaan dekhta hai. Cost: ek run mein 4 clicks. Isliye UI mein ek click ka "Approve" aur saaf summary ("12 cells bharenge, 0 rows hategi, 2 columns log1p") zaroori hai.

### 2.2 `approval_requests` table: har approval ka record

| Column | Kya |
|---|---|
| organization_id, workspace_id, workflow_id | Tenant + kis run ka |
| kind | `review`, `cleaning_plan`, `encoding_plan`, `scaling_plan` |
| status | `pending`, `approved`, `rejected`, `cancelled`, `expired` |
| interrupt_id | LangGraph interrupt ki id (ek interrupt = ek request, duplicate nahi) |
| payload (JSONB) | Jo poochha gaya: plan, options, impact summary |
| decision (JSONB) | Jo **asal mein lagu hua** (edit ke baad ka validated plan) |
| edited | User ne plan badla ya nahi |
| comment | User ka note (optional) |
| requested_at, expires_at | Expiry: 7 din |
| decided_at, decided_by | Kisne, kab |

- **Ek workflow ka ek hi pending approval:** partial unique index `(workflow_id) WHERE status = 'pending'`.
- Row kab banti hai: jab bhi service dekhti hai ki graph kisi interrupt pe ruka hai aur us `interrupt_id` ki row nahi hai.
- Decision ka row lock (`FOR UPDATE`): do log ek saath approve karein to ek jeetega, doosre ko 409.

**Kyun:** Master spec "Approval requests" + audit. Graph ka interrupt sirf "abhi kya ruka hai" batata hai; table batati hai ki pehle kya hua, kisne kiya, aur kya badla.

### 2.3 Plan edit + validation (user pe bhi wahi niyam)

- **Cleaning:** har step ka method badal sakte ho (fill: median/mean/mode/constant; outlier: clip/log1p) ya step **band** kar sakte ho. Naya step (jaise naya column drop) yahan nahi jodte. Column hatana review ka kaam hai, jahan target ka check hota hai.
- **Encoding / scaling:** har column ka method dropdown se.
- Edit ka validation **wahi functions** karte hain jo LLM ke plan ko check karte hain:
  - target guard (target ko koi nahi chhoo sakta, user bhi nahi)
  - method column ke type ke liye sahi (median sirf numeric pe, log1p negative values pe nahi, one-hot 50 se zyada categories pe nahi)
  - column exist karta hai
- Validation **service mein, resume se pehle** chalti hai. Galat edit = `400` with har galat item ka reason. Pipeline aage nahi badhti, user theek karke dobara bhejta hai.
- Gate node resume ke baad wahi validation dobara chalata hai (defense in depth) aur final plan `state.approved[kind]` mein rakhta hai. Executor sirf approved plan chalata hai.
- `agent_runs` mein gate bhi record hota hai: `source = "human"`, output = final plan, aur `edited`.

**Kyun:** Master spec: *"Never allow an agent to silently remove a target variable"*. Agar edit bina check ke chalta, to UI se target ko scale kiya ja sakta tha. Niyam data pe lagta hai, chahe plan LLM ka ho ya insaan ka.

### 2.4 Approval Center (alag section)

- Sidebar mein naya section **Approvals**, pending count ke saath.
- List: workspace ke saare pending approvals (dataset, run, kind, kab se, expiry), aur history (approved/rejected, kisne).
- Detail: wahi editor jo Pipeline page pe hai. Ek hi component dono jagah.
- Pipeline page pe bhi run ka current approval dikhta hai (jaise abhi).

### 2.5 Recovery: checkpoint se retry

- `POST /workflows/{id}/retry`: sirf `failed` status pe. Graph `invoke(None, config)` se wahin se chalta hai jahan fail hua. Pehle ke agents dobara nahi chalte (unke checkpoints hain).
- `workflows.retry_count` aur audit `workflow.retry`. Har retry `agent_runs` mein nayi rows banata hai, purani (failed) rehti hain.
- **Atka hua "running":** run request ke andar chalta hai. Server beech mein band hua to status `running` hi reh jaata. Padhte waqt check: `running` hai aur 15 minute se koi activity nahi (workflow `updated_at` aur latest `agent_runs.started_at`) → `failed` with "Server stopped while this run was in progress", aur retry button.
  - Startup pe sabko fail mark nahi karte: production mein kai processes hain, ek process ka startup doosre ke chalte run ko maar deta.

### 2.6 Cancel

- `POST /workflows/{id}/cancel`: `awaiting_approval` ya `failed` run ko `cancelled` karta hai. Pending approval bhi `cancelled`.
- `running` ko cancel nahi kar sakte (409). Woh Phase 8 mein, jab run background worker mein hoga.

### 2.7 Workflow statuses

```
running → awaiting_approval → running → ... → completed
   │              │
   │              ├─ reject / cancel → cancelled
   ↓
failed ── retry → running
   └──── cancel → cancelled
unsupported (Phase 3)
```

Naya status: `cancelled`.

---

## 3. Database

**Naya table `approval_requests`** (section 2.2). Indexes: `(workspace_id, status, requested_at)`, partial unique `(workflow_id) WHERE status='pending'`, unique `interrupt_id`.

**`workflows`:** naya column `retry_count` (default 0), status list mein `cancelled`.

**`agent_runs.source`:** naya value `human` (approval gates).

Migration ke saath downgrade test (Phase 3 jaisa).

---

## 4. API (`/api/v1`)

| Endpoint | Kya |
|---|---|
| `GET /approvals?status=pending` | Workspace ke approvals (default pending, newest first) |
| `GET /approvals/{id}` | Ek approval: payload, decision, kisne |
| `POST /approvals/{id}/decision` | `{action: approve \| reject, plan?, target_column?, columns_to_remove?, comment?}` → workflow resume. Galat edit = 400 with reasons |
| `POST /workflows/{id}/retry` | Failed run checkpoint se |
| `POST /workflows/{id}/cancel` | Awaiting/failed run band |
| `POST /workflows/{id}/resume` | Purana endpoint, rehta hai: current pending approval ko approve karta hai (review ke liye) |

Permission: `workflow:approve` (owner, admin, member). Viewer sirf dekh sakta hai.

---

## 5. Frontend

- **Approvals** page (naya section): pending list + history, detail editor.
- Editors: `ReviewEditor` (Phase 3 ka ReviewCard), `CleaningPlanEditor`, `MethodPlanEditor` (encoding/scaling).
- Impact summary har editor ke upar: kitni cells bharengi, kitni rows hategi, kitne naye columns banenge.
- Pipeline page: naye steps (gates), Retry aur Cancel buttons, cancelled/failed states.
- Sidebar badge: pending count (30 s pe refresh).

---

## 6. Naye/badle files

| File | Kya |
|---|---|
| `app/models/approval.py` + migration | `ApprovalRequest`, `retry_count`, statuses |
| `app/agents/tabular/gates.py` | Approval gate nodes, payload builders, edit validation |
| `app/agents/tabular/graph.py` | Gates + reject route |
| `app/services/approvals.py` | Request sync, decision, expiry |
| `app/services/workflows.py` | Retry, cancel, stale-running check, executor approved plans |
| `app/api/v1/approvals.py` | Approvals API |
| `frontend/src/pages/Approvals.jsx` | Approval Center |
| `frontend/src/components/approvals.jsx` | Shared editors |

Koi nayi dependency nahi.

---

## 7. Windows compatibility risks

| # | Risk | Asar | Bachav |
|---|---|---|---|
| 1 | Kai uvicorn processes (production) | Startup sweeper doosre process ke run ko fail kar de | Startup pe nahi; padhte waqt 15 minute inactivity rule |
| 2 | Approval din baad aaye, beech mein deploy hua | Checkpoint purane graph shape ka | Graph registry (Phase 3). Gates sirf naye nodes jodte hain, state ka shape nahi badalta, isliye Phase 3 ke ruke hue `ml_workflow` runs naye graph se resume hote hain aur aage aane wale gates pe rukte hain (test) |
| 3 | Checkpoint tables badhti hain (har gate = zyada checkpoints) | Disk | Phase 8 cleanup job; abhi size monitor |
| 4 | Retry ke dauraan file lock (Defender) | Rename fail | `replace_with_retry` pehle se hai |
| 5 | Nayi dependency | - | Koi nahi |

---

## 8. Implementation order

1. Models + migration (approval_requests, retry_count, statuses) + downgrade test.
2. Gates in the tabular subgraph + edit validation + reject route. Phase 3 ke chalte `ml_workflow` runs: unke checkpoint mein gate nodes nahi the; LangGraph naye graph se resume karega aur jo gate abhi aayega wahin rukega. Test se pakka karna.
3. Approval service: request sync, decision, expiry; API.
4. Retry, cancel, stale-running.
5. Frontend: Approval Center, editors, Pipeline buttons.
6. Live smoke run (asli Groq) + restart test har gate pe.
7. Docs: README, PROJECT_JOURNEY, interview notes PDF.

---

## 9. Implementation ke dauraan kya alag hua

| # | Design mein | Asal mein | Kyun |
|---|---|---|---|
| 1 | Resume value seedha `Command(resume=value)` | `Command(resume={interrupt_id: value})`, aur har gate khud check karta hai ki decision **usi gate** ke liye hai (`kind` match + explicit `action`) | Retry test ne pakda: subgraph fail hone ke baad `invoke(None)` pe LangGraph **pichli resume value agle gate pe dobara laga deta hai**, yaani scaling plan bina insaan ke approve ho jaata. Chhote experiment se pakka kiya, id-keyed resume se band hua. Ye sabse bada sabak hai. |
| 2 | Stale check: workflow `updated_at` + latest `agent_runs` | Wahi, lekin sirf workflow padhte waqt (detail, list, retry, cancel) | Startup sweep nahi: kai server processes mein doosre process ka zinda run fail ho sakta tha |
| 3 | `GET /approvals?status=` | `status` default `pending`, `all` sab ke liye; galat value 422 | Khaali `status=` FastAPI mein saaf validate nahi hota |
| 4 | Review "edited" = kuch bhi badla | Edited = agent ke suggested removals ya proposed target se alag | Live run mein suggested columns hataana bhi "edited" dikh raha tha, jo galat signal tha |
| 5 | Purane paused runs ka approval row | List kholte hi aur workflow kholte hi apne aap banta hai (`ensure_approval`, interrupt id se idempotent) | Migration checkpointer nahi padh sakti |

Live run ka ek observation (Phase 5 ke liye): encoding agent ne `Sex` ko `keep` diya (string column). Validator ne allow kiya kyunki `keep` valid method hai, lekin model training ke liye ye column number nahi banega. Ab insaan gate pe ise badal sakta hai; Phase 5 mein training se pehle "saare features numeric hain" ka check chahiye.

## 10. Done kab maana jaayega

- Run chaar jagah rukta hai; har gate pe server restart ke baad bhi resume (test).
- Har approval `approval_requests` mein: kisne, kab, kya, edited (test).
- Edit jo target ko chhoota hai ya galat method deta hai: 400 with reasons, pipeline wahin ruki (test).
- Valid edit lagu hota hai: executor ne wahi kiya jo user ne chuna (test: file check).
- Reject = cancelled; pehle bane versions bache (test).
- Failed run retry pe wahin se chalta hai; pehle ke agents dobara nahi chalte (test: agent_runs count).
- 15 minute purana "running" failed (retryable) dikhta hai (test).
- Dusri organization ka approval 404 (test).
- Saare purane tests pass, `npm run build`, `alembic check`.
- Interview notes PDF mein Phase 4 section.

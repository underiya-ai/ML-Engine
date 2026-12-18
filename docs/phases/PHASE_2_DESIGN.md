# Phase 2 Design: Dataset Management

**Status:** ✅ Implemented (18 Dec 2026), 44 tests pass. Faisle: job queue Phase 8 tak ruki; derived versions Parquet mein; har pipeline stage ka alag version.

**Design se alag kya hua (implementation ke dauraan):**
- Refresh endpoint `POST /datasets/{id}/versions/{n}/refresh` hai; EDA/quality/report/insights `?version=` query parameter lete hain (default: latest).
- `profile_extractor` ne apna IQR logic rakha; sirf EDA aur Quality shared `analysis/stats.py` use karte hain.
- Leakage checks tabhi chalte hain jab kam se kam 30 labelled rows hon (chhote data pe false alarm aata tha).
- Encoding: agar guess koi Latin single-byte encoding ho (jaise cp1250) aur file cp1252 mein decode ho jaye, to cp1252 chunte hain.
- ID detection camelCase naam bhi pakadta hai (`PassengerId`, `userID`).
**Pichla phase:** [Phase 1](PHASE_1_DESIGN.md) (foundation, PR #1)

---

## 1. Scope

Master spec Phase 2 mein ye maangta hai: dataset upload, storage, **versioning**, **profiling** aur **data quality reports**. Upload aur storage Phase 1 mein ban chuke hain. Ye phase baaki teen cheezein banata hai:

| # | Kya | Abhi ki problem |
|---|---|---|
| 1 | **Dataset versions** | Pipeline ke cleaned/encoded/scaled output sirf workflow artifacts hain. Ye pata nahi chalta ki kaunsa data kisse bana (lineage), aur unpe EDA ya naya workflow nahi chala sakte. |
| 2 | **Saved profiles** | EDA result sirf process memory (LRU cache) mein hai. Restart pe chala jaata hai, aur 2 API processes ho to dono alag-alag compute karte hain. |
| 3 | **Data Quality report** | Abhi koi alag quality check nahi hai. Problems EDA insights mein bikhri hui hain, aur unki severity, affected rows ya suggested fix nahi hai. |

**Is phase mein nahi:**
- **Background job queue** (aapka faisla: Phase 8 mein). Profiling abhi bhi request ke andar chalegi, lekin har version pe sirf **ek baar**, kyunki result DB mein save hoga. Iska risk section 2.5 mein hai.
- Model training (Phase 5)
- Approval Center UI (Phase 4)
- S3/Azure Blob (abhi local disk, interface wahi rahega)
- Multiple worker pools aur WinSW service (Phase 8)
- Quotas (Phase 9)

---

## 2. Main design decisions

### 2.1 Dataset = naam, DatasetVersion = asli data (immutable)

- **`datasets`:** logical cheez, jaise "Titanic". Naam, project, owner.
- **`dataset_versions`:** har version ek file ka snapshot hai, aur **ek baar banne ke baad kabhi nahi badalta**.
  - Upload se **v1** banta hai.
  - Pipeline ke output (cleaned, encoded, scaled) se v2, v3, v4 bante hain.
  - Har version mein `parent_version_id` aur `created_by_workflow_id` hota hai, jisse lineage banti hai: v4 ← v3 ← v2 ← v1.
- **Workflow** hamesha ek specific version pe chalta hai (`workflows.dataset_version_id`), "latest" pe nahi.

**Kyun:**
- **Reproducibility:** "ye model kis data pe bana?" ka exact jawab chahiye.
- Master spec ka rule: *"Preserve original datasets and create new dataset versions after transformations."*
- Immutable hone se cache aur profile ko version id se jod sakte hain, aur ye kabhi stale nahi honge.

**Single version delete nahi hoga.** Poora dataset delete hota hai, saare versions ke saath, jaise Phase 1 mein. Isse lineage nahi toot-ti.

### 2.2 File format: original jaisa aaya waisa, derived versions Parquet

- **v1 (upload):** user ki file **byte-for-byte** waise hi save hoti hai (CSV). Isse kabhi convert ya rewrite nahi karte.
- **Derived versions (pipeline output): Parquet** (`pyarrow`).
  - Column types (int, float, category, datetime) save rehte hain. CSV mein sab text ban jaata hai aur dobara padhne pe types badal sakte hain.
  - CSV se 3–10x chhota hai aur padhne mein kaafi fast.
- Ek hi function `read_version(version) -> DataFrame` dono formats sambhalta hai. Baaki code ko format pata hona zaroori nahi.
- Download mein user format choose karega: CSV ya Parquet. Parquet version CSV mein bhi convert ho ke download ho sakta hai.

### 2.3 Upload pe hash, encoding aur schema

Upload ke time, file save karte hue hi (stream mein, dobara padhe bina):
1. **SHA-256 hash.** Ye integrity check deta hai, aur same workspace mein same file dobara upload ho to warning ("ye file pehle se `Titanic v1` hai").
2. **Encoding detection.** Excel se Windows pe save ki gayi CSV aksar UTF-8 nahi hoti (cp1252). Abhi aisi file pe `UnicodeDecodeError` aata hai.
   - Order: `utf-8` → `utf-8-sig` → `charset-normalizer` ka guess → `cp1252`.
   - Jo encoding mili woh version mein save hoti hai, aur sab readers wahi use karte hain.
3. **Schema:** column naam aur pandas dtype (sample se), `schema` JSONB mein.
   - Do versions ka **schema diff** dikha sakte hain: kaunse columns aaye, gaye, ya type badla.

### 2.4 Profiles DB mein save (cache memory mein nahi)

Naya table **`dataset_profiles`**. Ek row ka matlab: kisi version ki ek analysis:
- `kind`: `eda`, `quality`, `insights` (LLM) ya `report` (ydata HTML)
- `target_column`: optional; EDA aur quality dono target pe depend karte hain
- `status`: running → completed / failed, saath mein `error`. Phase 8 mein queue aane pe `pending` bhi judega.
- `result`: JSONB. Badi HTML report file storage mein jaati hai, row mein sirf uska key.
- `analyzer_version`: jab EDA ya quality ka code badle to number badhayenge. Purane profiles khud "stale" maane jaayenge aur dobara compute honge.
- Unique `(dataset_version_id, kind, target_column, analyzer_version)`, taaki ek hi cheez do baar compute na ho.

**Kyun:** Version immutable hai, isliye profile bhi ek baar compute karke hamesha ke liye valid hai. Restart ke baad bhi rehta hai, aur saare API processes ek hi result dekhte hain.

### 2.5 Profiling abhi request ke andar, lekin sirf ek baar (job queue Phase 8 mein)

**Faisla:** Background job queue Phase 8 mein banegi (aapka chunaav). Phase 2 mein:
- `GET /datasets/{id}/profile` pehle DB mein dekhta hai. Result mil gaya to turant wapas.
- Nahi mila to `status='running'` wali row daalta hai, EDA chalata hai, result save karta hai (`completed`), aur lautata hai. Har version + target ke liye ye sirf **pehli baar** hota hai.
- **Do log ek saath pehli baar maangein to:** unique constraint ki wajah se ek hi row banti hai. Dusri request ko `409 profile_in_progress` milta hai, aur frontend 2 s baad dobara try karta hai.
- Agar process beech mein mar jaaye to row `running` mein atki reh sakti hai. Isliye `running` row 15 minute se purani ho to use stale maan ke dobara compute karte hain.
- Upload ke time profiling **nahi** chalti, taaki upload fast rahe. Pehli baar EDA/Quality page kholne pe chalti hai.

**Ye risk jaan-boojh ke le rahe hain:**
- Bahut badi file (lakhon rows, 500 MB) pe pehli baar ka request lamba chalega. Sampling (100k rows) isko kam karta hai, lekin CSV padhna khud slow hai.
- Production mein IIS ka timeout iske upar set karna padega.
- Phase 8 mein yahi `dataset_profiles` table queue se bhara jaayega. API aur frontend ka contract same rahega (`running`/`completed`), bas `pending` aur jud jaayega. Isliye abhi ka kaam bekaar nahi jaayega.

### 2.6 Data Quality report: deterministic rules

Naya service `app/services/quality.py`. Koi LLM nahi. Har check ka output ek **finding** hai:

```json
{"rule": "missing_values", "severity": "warning", "column": "Age",
 "affected_rows": 177, "affected_pct": 19.87,
 "message": "Age has 177 missing values (19.9%).",
 "recommendation": "Impute with median (column is skewed) or add a missing-indicator column.",
 "examples": [5, 17, 19]}
```

**Checks (pehla set):**

| Rule | Severity kab |
|---|---|
| Missing values per column | >50% critical, >5% warning, warna info |
| Duplicate rows | >0 warning |
| Constant / near-constant column (ek value ≥ 99%) | warning |
| ID-like column (unique + naam pattern) | info, "feature mat banao" |
| High-cardinality categorical (>50 unique aur >50% rows) | warning |
| Mixed types (numbers ke beech text, jaise `"12"`, `"N/A"`, `"twelve"`) | warning |
| Category spelling/whitespace/case variants (`"Male"`, `"male "`, `"MALE"`) | warning |
| Outliers (IQR × 3) | info/warning, % ke hisaab se |
| Strong skew (\|skew\| > 2) | info |
| Datetime parse failures | warning |
| **Target leakage suspect** (target diya ho to): feature jo target ko lagbhag perfect predict kare (\|corr\| > 0.95, ya har category ka ek hi target) | **critical** |
| Target missing values / class imbalance (minority < 10%) | critical / warning |

**Quality score (0–100):** `100 − Σ penalty`. Penalty: critical 15, warning 5, info 0. Score kabhi 0 se neeche nahi jaata. Ye formula report mein hi likha rahega, taaki score "jaadu ka number" na lage. Har point ek finding se aata hai.

**Reuse:**
- Column kind detection `eda.py` se.
- IQR aur skew wale helpers `profile_extractor` se, ek shared `app/services/analysis/stats.py` mein nikaal ke.
- Duplicate code nahi likhenge.

### 2.7 Pipeline outputs ab versions bante hain

- Workflow ka har completed stage ek naya version register karta hai:

  | Stage | Naya version | Label |
  |---|---|---|
  | cleaning executor | v(n+1) | "cleaned by workflow …" |
  | encoding | v(n+2) | "encoded" |
  | scaling | v(n+3) | "scaled" |

  Har ek ka `parent` pichla version hai, aur `created_by_workflow_id` set hota hai.
- Graph ke nodes khud DB mein nahi likhte. Node file likhta hai; workflow service graph step ke baad version register karti hai. Isse graph DB se independent rehta hai aur test karna aasaan hai.
- Purane Phase 1 workflows ke artifacts waise hi download honge (backward compatible).

### 2.8 Migration (Phase 1 ka data)

Alembic migration:
1. `dataset_versions` aur `dataset_profiles` tables banata hai.
2. **Data migration:** har existing dataset ke liye v1 row banata hai, uske maujooda `storage_key` ke saath. **Disk pe koi file move nahi hoti.**
   - `sha256` ek baar compute hota hai.
   - Encoding `NULL` rehti hai, matlab pehli read pe detect hogi.
3. `workflows.dataset_version_id` add karta hai, aur purane workflows ko unke dataset ke v1 se jodta hai.
4. Downgrade bhi likha jaayega aur test hoga.

---

## 3. Database (naye tables)

```
dataset_versions
  id uuid pk, organization_id fk, dataset_id fk (cascade)
  version int                      -- 1, 2, 3 ... ; unique (dataset_id, version)
  parent_version_id fk null        -- lineage
  created_by_workflow_id fk null, created_by fk null
  source  text  check in ('upload','workflow')
  label   text                     -- 'original', 'cleaned', 'encoded', 'scaled'
  storage_key text, format text check in ('csv','parquet'), encoding text null
  size_bytes bigint, sha256 char(64), rows int null, columns int null
  schema jsonb                     -- [{"name","dtype"}]
  created_at, updated_at
  index (dataset_id, version), index (organization_id), index (sha256)

dataset_profiles
  id, organization_id, dataset_version_id fk (cascade)
  kind text check in ('eda','quality','insights','report')
  target_column text null, analyzer_version int
  status text check in ('running','completed','failed')
  result jsonb null, artifact_key text null, error text null
  computed_at null, created_at, updated_at
  unique (dataset_version_id, kind, coalesce(target_column,''), analyzer_version)
```

`datasets` mein `latest_version` (int) add hoga, taaki list page pe join na karna pade.

---

## 4. API (`/api/v1`)

| Method | Path | Kya |
|---|---|---|
| POST | `/datasets/upload` | v1 banata hai (hash, encoding, schema). Duplicate ho to response mein `duplicate_of`. |
| GET | `/datasets/{id}/versions` | Saare versions + lineage |
| GET | `/datasets/{id}/versions/{n}` | Ek version (schema, hash, rows) |
| GET | `/datasets/{id}/versions/{n}/preview` | Pehli rows |
| GET | `/datasets/{id}/versions/{n}/download?format=csv\|parquet` | Download |
| GET | `/datasets/{id}/versions/compare?a=1&b=3` | Schema diff + row count diff |
| GET | `/datasets/{id}/profile?version=n&target=…` | Saved EDA (spec ka endpoint). Pehli baar compute karke save karta hai. Koi aur compute kar raha ho to `409 profile_in_progress`. |
| GET | `/datasets/{id}/quality?version=n&target=…` | Saved quality report, same rules |
| POST | `/datasets/{id}/versions/{n}/profile/refresh` | `{kind, target}` → saved result hata ke dobara compute |

- Purane `/datasets/{id}/eda` aur `/preview` latest version pe kaam karte rahenge (deprecated), taaki frontend ek saath na toote.
- Workflow start ab `version` le sakta hai (default: latest).

---

## 5. Frontend

- **Datasets page:** naya "Versions" panel. Lineage list (v1 original → v2 cleaned → …), har version ka rows/columns/size, download (CSV/Parquet), aur do versions compare karne ka button.
- **Sidebar:** dataset ke saath **version selector**. EDA, Quality, Insights aur Pipeline isi version pe chalenge.
- **EDA page:** saved profile padhta hai. Pehli baar "Profiling… (pehli baar, badi file pe thoda time lagega)" dikhata hai. `409` aaye to thodi der baad khud dobara try karta hai. Fake progress bar nahi.
- **Naya "Data Quality" section:**
  - Score aur formula
  - Severity ke hisaab se findings (critical → warning → info), har ek ke saath icon aur label, sirf color nahi
  - Column filter, affected rows, examples aur recommendation
- **Pipeline page:** run kis version pe hua, ye dikhega. Result ke downloads naye versions ki taraf link honge.

---

## 6. Naye/badle files (backend)

```
app/models/dataset.py              + DatasetVersion, DatasetProfile
app/services/versions.py           create_version, read_version, schema, diff, hashing/encoding
app/services/analysis/stats.py     shared IQR/skew/kind helpers (eda + quality + extractor)
app/services/quality.py            quality rules + score
app/services/profiles.py           get-or-compute profile, store result, stale-running handling
app/api/v1/datasets.py             versions, profile, quality, refresh routes
app/services/workflows.py          stage output -> version register
alembic/versions/…_phase2_…py      tables + data migration
tests/test_versions.py, test_quality.py, test_profiles.py
```

---

## 7. Windows compatibility risks

| # | Risk | Asar | Bachav |
|---|---|---|---|
| 1 | Khuli file delete nahi hoti (ek request profile padh rahi ho aur user dataset delete kare) | `PermissionError` | Delete retry (Phase 1 mein hai). Fail ho to log karke baad mein cleanup. |
| 2 | Windows Defender nayi file ko kuch ms ke liye lock karta hai | `os.replace` (atomic rename) `PermissionError` de sakta hai | Rename pe chhota retry (5 baar, badhte delay ke saath). |
| 3 | Excel CSV cp1252 encoding mein | `UnicodeDecodeError`, upload fail | Encoding detection (2.3) |
| 4 | 260 character path limit | Gehri UUID path + lambi storage root pe fail | Key ~150 chars. Startup pe check ki `storage_root` + 160 < 260, warna saaf error. README mein short root (`D:\aml-storage`) ki salah. |
| 5 | Badi CSV pe pandas RAM (500 MB CSV ≈ 3–5 GB RAM), aur request ke andar | Do log ek saath badi file kholein to server ki memory khatam ho sakti hai | Ek version ek hi baar compute hota hai (unique row). Profiling 100k-row sample pe. Hashing stream mein. Asli hal Phase 8 ki queue (concurrency limit). |
| 6 | Lamba request (badi file ka pehla profile) | IIS/uvicorn timeout | Dev mein koi limit nahi. Production mein Phase 8 se pehle IIS timeout badhana padega (README mein note). |
| 7 | `pyarrow` wheel | Install fail | Check kiya: pyarrow 26.0.1, Python 3.12 win_amd64 wheel pe chal raha hai. `charset-normalizer` 3.5.3 bhi pehle se installed hai. |

---

## 8. Implementation order (chhote commits)

1. `analysis/stats.py`: shared helpers nikaalna (refactor, behaviour same, tests pass).
2. Models + migration (versions, profiles) + data migration + downgrade test.
3. `versions.py`: upload → v1 (hash, encoding, schema) + `read_version` + duplicate warning.
4. Profiles: saved EDA, ek-baar compute, 409, stale-running, API.
5. `quality.py` rules + score + tests (har rule ka chhota fixture).
6. Workflow outputs → versions (Parquet), aur workflow ek version pe chalta hai.
7. Frontend: version selector, Versions panel, Data Quality page.
8. Docs: README, PROJECT_JOURNEY, interview notes PDF.

---

## 9. Done kab maana jaayega

- Upload se v1 banta hai: hash, encoding aur schema ke saath. cp1252 CSV bhi upload ho jaati hai.
- Same file dobara upload ho to `duplicate_of` aata hai.
- Pipeline chalne pe v2/v3/v4 bante hain, aur lineage sahi hoti hai. Original v1 ka hash nahi badalta.
- EDA aur quality result DB mein save hote hain. Doosri baar (aur server restart ke baad bhi) turant milte hain, dobara compute nahi hote (test).
- Ek saath do pehli requests pe ek hi compute hota hai, doosri ko `409` (test).
- Quality report mein har finding ke saath affected rows aur recommendation hai, aur score formula se match karta hai.
- Tenant isolation: dusri org ka version ya profile 404 deta hai (tests).
- Saare purane 23 tests + naye tests pass. `npm run build` pass.
- Interview notes PDF mein Phase 2 ka section.

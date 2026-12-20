# Phase 7d Design: Graph Lead Agent

> Status: ✅ Approved (20 Dec 2026), implementation chal raha hai. Kaggle GPU runner (section 4) **abhi nahi**: user ne baad ke liye rakha.
> Branch: `phase-7-specialist-agents` (7c commit `872b600` ke upar)
> Phase 7 order: Time-Series ✅ → Anomaly ✅ → NLP ✅ → **Graph** → Vision.

## 1. Goal

Bahut data asal mein **rishton** ka hota hai: kaun kisko paise bhejta hai, kaun kisko follow karta hai, kaunsa paper kisko cite karta hai, kaunsa product kiske saath khareeda gaya. Isse **graph** kehte hain: *nodes* (cheezein) aur *edges* (rishte). Abhi router aisi edge list pehchaan leta hai (`source`/`target` jaise columns), lekin koi specialist nahi hai, isliye run "unsupported" pe khatam hota hai.

Phase 7d ek alag **Graph Lead Agent** (LangGraph subgraph) banata hai jo teen sawaalon ka jawab deta hai:

1. **Node prediction:** kuch nodes ka label pata hai (jaise `is_fraud` account, paper ka `topic`); baaki nodes ka batao.
2. **Link prediction:** kaunse naye rishte bannenge? (recommendations, "people you may know", "ye products saath bikenge").
3. **Insights (bina label):** graph mein kaun se groups (communities) hain, sabse important nodes kaun se hain, kaun se nodes do groups ko jodte hain.

User ke faisle (20 Dec 2026):
1. **Teeno kaam.** Har kaam ka asli test; fake metric nahi.
2. **Upload: edges CSV + optional nodes CSV.** Edges ki CSV normal dataset; review gate pe user chahe to doosra uploaded dataset "node table" ke roop mein jode (id column match karke). Naya file format nahi; dono ke versions alag-alag.
3. **Models: graph features + chhota GNN.** Classic: graph features + LightGBM / Logistic Regression, link ke liye heuristic scores. Plus chhota GCN / GraphSAGE (PyTorch Geometric), leaderboard mein asli score se compare. Bade graph pe GNN warning ke saath.
4. **Kaggle GPU runner: pehle isi phase mein socha, phir user ne kaha "abhi mat karo" (20 Dec 2026).** Design section 4 mein rakha hai, baad mein banega: ek **generic "Remote GPU job"** system, graph ke GNN pehle use karenge; baad mein SetFit (7c) aur Vision (7e) bina naye kaam ke. Har user **apna** Kaggle account jodta hai.
5. **(baad ke liye) Kab:** default CPU. Training gate pe har GNN ke saath "CPU" ya "Kaggle GPU" ka option, time estimate ke saath; bade graph pe agent Kaggle suggest kare. Data bahar jaane se pehle saaf consent.
6. **(baad ke liye) Live test:** user ka phone-verified Kaggle account; token user khud UI mein daalega (chat mein kabhi nahi).

## 2. Flow (subgraph)

```
modality_router ── graph ──► graph_lead
  START → graph_profiler          (rules: source/target columns, direction guess, weights, timestamps,
                                   node/edge counts, self-loops, duplicates, components, degree spread,
                                   candidate node tables in the workspace and their id overlap, label candidates)
        → graph_problem           (LLM + fallback: task, columns, node table, label, direction)
        → approve_graph_review ⏸  (user: task, source/target/weight/time columns, directed?,
                                   node table + its id column, label column, node features)
        → graph_preparation       (LLM + fallback: self-loops, duplicate edges, missing ends, isolated nodes,
                                   largest component only?, weight rule)
        → approve_graph_prep ⏸
        → graph_prep_executor     (new version "graph_prepared" of the edges; graph stats; node-table join report)
        ├─ task = insights → graph_insights (communities at several resolutions + modularity, centrality, bridges)
        │                  → approve_graph_communities ⏸ (user: resolution / community count, AI-suggested names)
        │                  → graph_insight_output (new version "graph_nodes": every node + metrics + community)
        ├─ task = node_prediction / link_prediction
        │      → graph_model_selection (rules shortlist by size + LLM choice)
        │      → approve_graph_training ⏸ (user: models, metric, budget)
        │      → graph_training     (feature models through the shared Trainer; GNNs with their own loop, same budget)
        │      → graph_evaluation   (holdout, mistakes, important features; every node scored → "graph_nodes",
        │                            or top-k new links per node → "graph_links")
        → recommendation          (Phase 5 wala agent: number check ke saath)
  → final_report
```

## 3. Architecture faisle

| # | Faisla | Kyun |
|---|---|---|
| 1 | **Router:** edge-list column pair (`source/target`, `from/to`, `src/dst`, `node1/node2`, `u/v`, aur `*_id` jodi jaise `sender_id/receiver_id`, `follower/followee`) mile **aur** dono columns ki values zyada-tar ek hi set se aayein (id overlap ≥ 30%) to `graph`. Warna sirf suggestion (transactions table jaisa data tabular bhi ho sakta hai). User "Data type → Graph" se chun sakta hai. | `from/to` wale columns cities ya dates bhi ho sakte hain; overlap check galat routing rokta hai. Anomaly jaisa: shak ho to suggestion, zabardasti nahi. |
| 2 | **Alag subgraph, shared services.** Agent contract, `step_run`, approvals, job queue, events, `model_candidates`, recommendation, registry, MLflow: sab reuse. **Feature-based models Phase 5 ke shared `Trainer` se** (graph sirf apna feature builder + registry deta hai, 7c jaisa subclass hook). GNNs ka apna chhota training loop, lekin wahi budget, events aur Stop. | Master spec rule 20 (reusable services). |
| 3 | **Node table = doosra dataset, saath jodna (join) review gate pe.** Profiler workspace ke datasets mein se woh dhoondhta hai jinka koi column edge ids se ≥ 50% match kare, aur overlap dikhata hai. User chune to uska *latest version* (ya chuna hua) id column se joda jaata hai. Join report: kitne graph nodes ko table row mili, kitni table rows graph mein nahi. Dono datasets ke versions bachte hain; run dono version ids record karta hai (lineage). | User ka faisla #2; naya upload format nahi. Tenant guard: sirf usi workspace ke datasets. |
| 4 | **Graph library: networkx** (pure Python, pehle se installed) + **scipy sparse** jahan speed chahiye (PageRank, spectral embedding). Communities: networkx **Louvain** (seed fixed), resolution 0.5-2.0 ka scan, har resolution ki **modularity** maapi jaati hai. | Windows pe koi compiler nahi; igraph/leiden ek extra dependency hogi, pehle networkx ki asli speed maapenge (step 1). |
| 5 | **Node features (unsupervised, label kabhi nahi dekhte):** degree (in/out/weighted), PageRank, clustering coefficient, core number, approximate betweenness (k-sample), community id + community size, neighbours ke numeric attributes ka mean, **spectral embedding** (normalized Laplacian, 16 dims). Saath mein node table ke columns (numeric / categorical, shared builder). | Structure se aksar label ka pata chalta hai (fraud accounts ek doosre se jude hote hain). Ye features labels se nahi bante, isliye poore graph pe banana leakage nahi. |
| 6 | **Node prediction models:** *Label propagation* (baseline: sirf training labels padosiyon tak failte hain, koi training nahi), Logistic Regression, LightGBM, Random Forest (features pe, shared Trainer: CV + Optuna); **GCN** aur **GraphSAGE** (PyTorch Geometric, full-batch CPU, 2 layer, early stopping). Regression bhi (Ridge / LightGBM / GNN). Split: nodes ka 20% holdout (stratified); GNN training mein holdout nodes ka label kabhi loss mein nahi (mask). Label propagation bhi sirf training labels se. | Simple baseline se compare karke dikhta hai ki model sach mein kuch seekh raha hai ya nahi. |
| 7 | **Link prediction ka imaandar split (sabse zaroori rule):** test edges (10%, timestamp ho to **sabse naye** 10%) graph se **pehle hata diye jaate hain**, phir saare features / embeddings / GNN message passing sirf bache hue graph pe. Negatives: utne hi node pairs jo graph mein kabhi jude nahi (train aur test dono ke liye alag, kisi asli edge se kabhi nahi). Validation ke liye train edges se ek aur 10% alag. | Agar test edge graph mein reh gayi to "common neighbours" jaise features jawab bata dete hain: score jhootha 0.99. Ye link prediction ki sabse common galti hai. |
| 8 | **Link prediction models:** heuristics bina training (Common neighbours, Jaccard, **Adamic-Adar**, Resource allocation, Preferential attachment): baselines, asli score ke saath leaderboard mein. Pair features (heuristics + dono nodes ke features) pe Logistic Regression / LightGBM (shared Trainer). **GraphSAGE encoder + dot product** (PyTorch Geometric). | Heuristics aksar bahut strong hote hain; model tabhi jeete jab sach mein behtar ho. |
| 9 | **Metrics:** node classification: macro F1 (default), accuracy, balanced accuracy, ROC-AUC; regression: RMSE / MAE / R². Link: **average precision** (default), ROC-AUC, **Hits@20 / precision@k**. Insights: modularity (communities kitne saaf), coverage. Shared `metrics.py` reuse. | Link data bahut imbalanced hota hai (jude pairs bahut kam); AP isko imaandari se dikhata hai. |
| 10 | **Communities gate (insights):** resolution scan (0.5 → 2.0) ka chart: har resolution pe community ki ginti aur modularity. Agent kareeb-best modularity wala, kam communities wala option suggest karta hai; user chunta hai. Naam: node table ki sabse khaas values se rules (jaise "city = Pune, role = seller"); LLM sirf in aggregates se naam suggest karta hai (setting `llm_data_sharing` on ho to bhi node ids kabhi nahi). | Silhouette jaisa 7c ka tareeka; numbers maape hue, naam explanation. |
| 11 | **Graph picture (UI):** server ek chhota sample (≤ 300 nodes: top PageRank + unke padosi) ka layout (networkx spring layout, seed fixed) nikalta hai; UI SVG mein banata hai, community ke rang, important nodes bade. Hover pe node id + metrics. Validated categorical palette, 8 se zyada community "Other" mein. | Graph ko dekh ke samajhna sabse aasaan; layout server pe ek baar, browser halka. |
| 12 | **Preparation plan (gate ke saath):** self-loops hatao; duplicate edges merge (count / weight jodo); missing source/target wali edges hatao; direction (directed / undirected); isolated nodes (node table mein hain, edge nahi) rakho ya hatao; sirf sabse bada connected component (optional, ginti ke saath). Output naya version `graph_prepared` (edges). | Har plan pe approval (Phase 4 rule). Original kabhi nahi badalta. |
| 13 | **Outputs:** `graph_nodes` (har node: metrics, community, aur node prediction ho to `predicted_label`, `confidence`, `label_source` = `known` / `model`); `graph_links` (har node ke top-k naye links, score ke saath; top 1,000 active nodes tak). | Spec: transformation ke baad naye versions. |
| 14 | **Registry / inference:** problem types `graph_node_classification`, `graph_node_regression`, `graph_link_prediction`. Bundle = graph (edge list), node features, pipeline / GNN weights. `/predict` mein: `{"node": id}` → label / score; link model pe `{"source": id, "k": 10}` → top-k naye links, ya `{"source", "target"}` → score. **Graph mein na ho aisa naya node:** abhi `400 unknown_node` saaf message ke saath (naye nodes ke liye retrain; inductive GraphSAGE se baad mein). | Naya endpoint nahi; graph model transductive hote hain, ye imaandaari se bataya jaata hai. |
| 15 | **LLM sirf choice aur explanation mein** (task / columns, prep plan, model choice, community naam, recommendation), validator ke peeche. Profiler, features, splits, metrics, modularity: rules. Node ids LLM ko kabhi nahi (ye emails / usernames ho sakte hain). | Numbers kabhi LLM se nahi; privacy. |
| 16 | **Size limits (settings):** `GRAPH_MAX_EDGES` (default 2M, upload ke baad check), GNN ≤ 200k edges, betweenness k-sample, spectral embedding ≤ 200k nodes, link candidates top 1,000 nodes. Inse upar wale models rules se bahar, user warning ke saath chun sakta hai (Phase 5 jaisa). Asli timings step 1 mein maapenge. | CPU, ek machine; user ko pehle se time ka andaaza. |

## 4. Kaggle GPU runner (generic remote GPU job) — ⏸ baad mein, 7d mein nahi banega

> 20 Dec 2026: user ne kaha "GPU wala abhi mat karo". Ye section aage ke liye design hai; 7d mein GNN sirf CPU pe chalenge.

Seedhi baat: is phase ke chhote GNN CPU pe bhi kuch minute mein train ho jaate hain. GPU tab chahiye jab graph bada ho ya model gehre hon. Runner abhi isliye ban raha hai kyunki ye pehla PyTorch-training wala use case hai, aur aage SetFit / Vision isi ko use karenge.

Research (20 Dec 2026): `kaggle kernels push` code + metadata upload karke run shuru karta hai, `--accelerator` se GPU (jaise `NvidiaTeslaT4`); `kernels status` / `kernels output` se haal aur files. Naye API tokens `KGAT_...` hote hain (`KAGGLE_API_TOKEN`); `kaggle.json` (username + key) legacy hai. Kaggle Terms: service personal use ke liye, kisi third party ki taraf se nahi, isliye **har user apna account**, platform ka koi shared account nahi.

| # | Faisla | Kyun |
|---|---|---|
| K1 | **Teen taale (teeno chahiye):** (a) workspace admin ne setting **"Remote GPU (Kaggle)"** on ki (`workspaces.remote_compute`, default off, audit), (b) user ne **apna** Kaggle account joda, (c) training gate pe **is run ke liye consent** tick kiya. | Data company ke bahar (Google/Kaggle) jaata hai: admin, user aur har run teeno ki marzi. |
| K2 | **Connection per user, workspace nahi:** naya table `compute_connections` (user_id, provider `kaggle`, Kaggle username, encrypted token, verified_at, last_error). Run usi user ke account pe chalta hai jisne training approve kiya. Doosre member ka token kabhi use nahi. | Kaggle quota aur terms user ke hain. |
| K3 | **Token ki hifazat:** Windows **DPAPI** (`CryptProtectData`, ctypes se, koi extra library nahi) se encrypt; DB mein sirf encrypted bytes; API kabhi token wapas nahi deta (sirf "connected as <username>"); logs / errors / events mein redaction. Connect pe ek asli Kaggle call se verify. Disconnect = row delete. Legacy `kaggle.json` bhi accept (username + key). | Spec: secrets source / logs mein nahi, Windows permissions. Note: DPAPI server ke Windows account se bandha hai; server badla to users ko dobara connect karna hoga (README mein). |
| K4 | **Kaggle CLI subprocess mein, har job ka alag env:** `kaggle` package (pure Python) worker ek **alag process** mein chalata hai, token sirf us process ke env mein (`KAGGLE_API_TOKEN`), apna temp config folder. Ek worker process mein kabhi global login nahi. | Do tenants ke jobs ek worker mein hon to token mix na ho. |
| K5 | **Sirf zaroori, anjaan data jaata hai:** node ids pehle se integers (asli ids server pe hi); node features sirf numbers (categories encode ho chuke); **holdout labels kabhi upload nahi** (node prediction mein sirf training nodes ke labels; link prediction mein sirf training graph + training pairs, test edges kabhi nahi). Kaggle pe **private dataset**. | Privacy, aur Kaggle pe chala code holdout dekh hi nahi sakta. |
| K6 | **Code hamara, fixed template:** Kaggle pe chalne wala script repo mein ek template hai (GCN / GraphSAGE training, pinned `torch_geometric` version, seed). LLM koi code nahi likhta; sirf approved hyperparameters JSON mein jaate hain. | Spec: "Never let LLMs directly execute arbitrary Python". |
| K7 | **Platform khud dobara score karta hai:** Kaggle se sirf model weights (+ training log) wapas aate hain. Server unhe CPU pe usi model class mein load karke **apne holdout pe khud** score karta hai; Kaggle ka bataya koi number leaderboard mein nahi. Weights ka sha256 record. | Spec: "never invent metrics"; bahar ke number pe bharosa nahi. |
| K8 | **Job flow:** training step remote candidate ke liye `kaggle datasets create` (private) → `kernels push --accelerator NvidiaTeslaT4` (internet on, sirf pip ke liye) → worker har 15 s `kernels status` → live log mein "queued / running / complete" → `kernels output` → re-score. Max wait = budget + 20 min, phir "timed out". Quota / auth / phone-verification errors saaf message ke saath. Retry from checkpoint pe pura remote job dobara nahi agar weights aa chuke. | Phase 5 job queue, events aur retry reuse. |
| K9 | **Stop:** platform turant run "stopped" maanta hai aur output ignore karta hai. Kaggle API se chalti kernel rokne ka bharose wala tareeka nahi mila, isliye UI saaf bolta hai ki Kaggle pe run apne aap khatam hoga (quota lag sakta hai). | Imaandaar message. |
| K10 | **Safai:** run ke baad private dataset / kernel delete karne ki koshish (agar CLI allow kare); na ho sake to UI pe naam dikhate hain taaki user khud hata sake. | User ke account mein kachra na rahe. |
| K11 | **Generic:** `app/services/remote_gpu/` mein provider interface (`submit`, `status`, `fetch`, `cleanup`) + Kaggle provider + job "package" banane ka interface. Graph GNN pehla package; SetFit / Vision baad mein apna package denge. Tests ek **fake provider** se (koi network nahi). | Reusable; tests offline aur free. |

**UI:** profile menu → "Connected accounts → Kaggle" (token field, Verify, Disconnect, "connected as <username>"); sidebar mein workspace ke neeche "Remote GPU: on/off" (admin, AI data sharing jaisa); training gate pe GNN row mein "Where: CPU / Kaggle GPU" + consent checkbox + time estimate; live log mein Kaggle status; results mein "trained on Kaggle T4, re-scored here".

## 5. Leakage aur imaandaari ke rules (har ek ka test)

1. **Link prediction:** test edges features / embeddings / GNN graph mein kabhi nahi (test: ek test edge ka common-neighbours feature training graph se hi banta hai).
2. **Negatives** kabhi asli edge nahi, train aur test negatives alag.
3. **Node prediction:** holdout nodes ke label loss mein nahi (GNN mask), label propagation mein nahi, aur koi "neighbour label" feature training labels ke alawa kisi se nahi.
4. **Label column kabhi feature nahi** (node table ka target, ya edge table mein usi se bana column) — validator.
5. **Timestamp ho to time split:** link test = sabse naye edges; koi future edge training mein nahi.
6. **Duplicate edges merge** pehle, taaki wahi rishta train aur test dono mein na ho.
7. Bina label ke (insights) koi accuracy nahi; sirf modularity, aur UI pe saaf likha ki ye accuracy nahi.

## 6. Approval kinds aur DB

- `approval_requests.kind` mein 4 naye: `graph_review`, `graph_prep_plan`, `graph_training_plan`, `graph_communities` (migration check constraint badalta hai).
- Naya table nahi. `model_candidates` (keys `graph_lightgbm`, `graph_gcn`, `graph_sage`, `graph_adamic_adar`, ...) aur `dataset_versions` (labels `graph_prepared`, `graph_nodes`, `graph_links`) reuse.
- Workflow state mein node table ka dataset id + version (lineage); naya column nahi chahiye (state JSON mein, run record mein dikhta hai).
- Settings: `GRAPH_MAX_EDGES`, `GRAPH_GNN_MAX_EDGES`, `GRAPH_LINK_TOP_NODES`.

## 7. API

- Naya route nahi. `POST /workflows` mein `modality: "graph"`. Review gate ka plan `node_table: {dataset_id, version, id_column}` le sakta hai (validator: usi workspace ka dataset, column maujood, overlap > 0).
- `GET /workflows/{id}/artifacts/{graph_prepared|graph_nodes|graph_links}`.
- `/models/{id}/predict` graph models ke liye `{"records": [{"node": ...}]}` ya `{"records": [{"source": ..., "k": 10}]}`.

## 8. Windows risks

| Risk | Hal |
|---|---|
| PyTorch Geometric | **(step 1: import fail, plain PyTorch se hal; neeche dekho)** 2.8.1 ka pure-Python wheel (checked: dependencies sirf aiohttp, fsspec, jinja2, numpy, psutil, pyparsing, requests, tqdm, xxhash). `torch-scatter` / `torch-sparse` jaise C++ extensions **nahi** chahiye. Hamara torch 2.16 CPU hai: step 1 mein GCN + GraphSAGE ka smoke test, aur boosting libraries ke saath ek process mein OpenMP clash check (7c jaisa). Na chale to GNN candidates "unavailable", baaki sab chalta hai. |
| networkx ki speed | Pure Python: bade graph pe betweenness / Louvain slow. Step 1 mein 100k / 1M edges pe asli time maapenge; betweenness k-sample; zaroorat ho to limits kam ya igraph (Windows wheels hain) baad mein. |
| Memory | Edge list int32 ids mein (string ids ek baar map), sparse matrices. 2M edges ~ kuch sau MB. |
| Long paths / file locks | Naya kuch nahi; wahi storage aur Parquet. |

### Step 1 ke asli nateeje (20 Dec 2026)

- **PyTorch Geometric 2.8.1 hamare torch 2.16 pe import hi nahi hota** (`torch.jit.script` naye torch se hat gaya; PyG ka koi naya version nahi). Torch purana karna 7c ke text models tod sakta tha. **Faisla:** GCN aur GraphSAGE **plain PyTorch** mein (sparse matrix multiply, ~80 lines). Nayi library nahi, version ka jhagda nahi. PyG uninstall kar diya.
- Smoke test (4,000 nodes, 40k edges, features random noise): GCN 74%, GraphSAGE 82% holdout accuracy sirf structure se (andaaza 25%); 200 epochs ~7-10 s. LightGBM / XGBoost / CatBoost ke saath dono import orders mein koi OpenMP clash nahi.
- networkx timings (CPU):

| Graph | PageRank | Clustering | Core | Betweenness (k=100) | Louvain | Spectral (16) | GNN layer pass |
|---|---|---|---|---|---|---|---|
| 50k nodes, 143k edges | 0.2 s | 0.7 s | 0.2 s | 26 s | 4.2 s | 0.9 s | 64 ms |
| 200k nodes, 672k edges | 1.2 s | 2.3 s | 1.2 s | **134 s** | 32 s | 7.3 s | 370 ms |

- **Limits isi se:** betweenness sirf ≤ 300k edges, k = 32 sample (usse upar sirf PageRank); Louvain scan ≤ 300k edges pe 6 resolutions, usse upar 3; GNN default ≤ 500k edges (usse upar warning ke saath); `GRAPH_MAX_EDGES` 2M.



- Heterogeneous / knowledge graphs (kai tarah ke nodes aur edges), graph-level classification (molecules), bade GNN (GAT, deep).
- **Kaggle GPU runner (section 4)** aur doosre GPU providers: baad mein. 7d ke GNN sirf CPU pe.
- Graph mein naye node ka prediction (inductive): abhi `400 unknown_node`.
- Interactive bada graph explorer (zoom, search): abhi ≤ 300 nodes ka sample picture.
- Streaming / real-time graph updates.

## 10. Implementation order

1. Smoke test: PyG install + GCN / GraphSAGE CPU pe; boosting ke saath OpenMP; networkx timings (100k, 1M edges); limits tay.
2. Router (overlap check, naye column pairs) + tests.
3. `app/ml/graph/`: graph build (id map, direction, weights), stats, features, spectral embedding, communities + modularity scan, splits (node, link, time), negatives, heuristics, metrics.
4. Models: feature models via shared Trainer (registry hook), GCN / GraphSAGE loop (budget, Stop, events), link models.
5. Agents: profiler (node table candidates), problem, preparation, model selection; gates + validators (node table join, leakage rules).
6. Executor, training, evaluation, insights, outputs (`graph_prepared`, `graph_nodes`, `graph_links`); bundle + registry + `/predict`.
7. Migration (4 kinds) + `alembic check`.
8. Tests (unit + end-to-end, har leakage rule ka test).
9. Frontend: "Graph" data type, steps, 4 approval forms (node table picker with overlap, communities chart), graph picture, results cards, Models "Try it" (node id / top-k links).
10. Live run (asli Groq, asli worker, browser screenshots), docs, interview notes + PDF.

## 11. Done kab

- Edge list apne aap graph agent ko jaati hai; cities/dates wale `from/to` table tabular hi rehte hain (test).
- Node table doosre dataset se judti hai, join report sahi; doosre workspace ka dataset kabhi nahi (test).
- Link prediction mein test edges kabhi features mein nahi (test); heuristics baselines leaderboard mein asli score ke saath.
- Node prediction mein label propagation baseline aur GNN mask (test).
- Insights: modularity scan, user community count chunta hai, `graph_nodes` version.
- Registered node model `/predict` pe label deta hai; link model top-k links; anjaan node pe `400 unknown_node`.
- GNN na chale (PyG missing) to baaki sab chale (test).
- Saare purane tests pass; naye graph tests pass; `npm run build` pass; `alembic check` clean.

## 12. Implementation ke baad (20 Dec 2026)

- **Design se badlaav: GNN plain PyTorch mein.** PyTorch Geometric torch 2.16 pe import nahi hota tha (wheels purane torch ke liye bane hain). GCN aur GraphSAGE ab ~150 lines ke apne code mein hain (`app/ml/graph/gnn.py`, `torch.sparse.mm`), koi naya package nahi. Sirf CPU. Kaggle GPU runner (section 4) user ke kehne pe roka gaya.
- **Tests:** 12 naye (`tests/test_graph.py`, har leakage rule aur live check ke har bug ka test). Poora backend suite pass (163). Migration `9c5f3b7d2e81` upgrade theek, `alembic check` saaf. `npm run build` pass.
- **Live check (asli API + alag worker + asli Groq LLM `openai/gpt-oss-120b`):**
  - **A. Fraud ring (36,000 payments + 4,000 accounts, 40% labels gayab, 160 accounts ka ring):** auto routing **graph** ("an edge list: each row links two nodes"). LLM ne khud `accounts.csv` ko node table, `is_fraud` ko label, `city/age/account_type` ko features chuna. Holdout F1: LightGBM / Logistic Regression 0.985, GCN 0.95, label propagation baseline 0.49. Feature importance mein `spectral_10` sabse upar: ring graph ke "shape" se pakda gaya, kisi column se nahi. 1,622 bina label wale accounts ko prediction mila (`label_source = model`). Register → `/predict` ~36 ms; anjaan node pe `400 unknown_node`.
  - **B. Kaun kisko pay karega (link prediction, time split):** sabse naye 3,582 payments test, graph se pehle hataye. Test AP: GraphSAGE 0.77, LightGBM (pair features) 0.76, Adamic-Adar 0.53. Top-k links `/predict` ~34 ms.
  - **C. Asli Zachary karate club (34 members, 78 dostiyan, `club` table):** 3 communities, modularity 0.40. Communities asli club split se milti hain (94%, 92%, 100%). Sabse important node 33 (officer) aur sabse bada bridge node 0 (Mr. Hi): asli kahani yahi hai. LLM ne naam diye "Officer club", "Mr. Hi club".
- **Live check ne pakde bugs (sab fix + test):**
  - **Galat node table:** karate ke ids 0-33 doosri table ke `in_degree` column (chhote numbers) se "match" ho gaye. Ab node table ka id column lagbhag unique hona chahiye (≥ 95%) aur fractions nahi; gate bhi aisa column reject karta hai.
  - **Doosra run result table pe:** "Latest" version pichhle run ka `graph_nodes` (har node ki ek row) tha, edge list nahi: 27 ek-member communities ban gayi. Ab bina version ke run sabse kareebi input version pe chalta hai (graph result versions skip), UI bhi wahi dikhata hai, aur result version pe "Graph" chunne par saaf 400 `result_version` ("start on version N instead").
  - **`member_a / member_b` pe graph ka suggestion nahi aaya:** integer ids "numeric" the. Ab ek stem + jodi wale ending (`_a/_b`, `_1/_2`, `_from/_to`, ...) aur shared id-jaisi values = graph ka **suggestion** (0.7, kabhi zabardasti nahi). `rating_1/rating_2` (1-5) ya prices kabhi graph nahi (test).
  - **Do communities ka ek naam** ("Mr. Hi club" do baar): ab doosri community ko rule wala naam milta hai, naam kabhi repeat nahi.
  - UI: importance chart mein 0 wale ~20 bars hataye; ek line batati hai kaunse columns ka asar nahi tha.
- **Seekh / observations:**
  - Laptop 1 ghanta Modern Standby mein gaya, training clock chalti rahi: run ne imaandari se "62 min" dikhaya aur GraphSAGE ko "time budget used up" se roka. Server pe sleep nahi hoti; ye bug nahi.
  - Karate pe LLM ne `directed = true` propose kiya jabki rules ka guess undirected tha; review gate pe user badal sakta hai.
  - Synthetic fraud data aasaan tha (F1 ~0.98); asli data pe score kam hoga.

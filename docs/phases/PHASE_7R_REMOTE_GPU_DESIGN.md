# Phase 7R: Remote GPU (Kaggle) — Design

Status: design, approval baaki (20 Dec 2026). 7e (Vision) se pehle banega.
User ke faisle: GPU training **Kaggle** pe hogi (free GPU providers compare karne ke baad); runner **abhi**, 7e se pehle; **har user apna Kaggle account / token** deta hai.
Pehle ka khaka: [PHASE_7D_GRAPH_DESIGN.md](PHASE_7D_GRAPH_DESIGN.md) section 4 (K1-K11). Ye doc us khake ko research ke baad pakka karta hai.

## 1. Goal

Student ya chhoti team ke paas GPU nahi hota. Platform unke **apne free Kaggle account** (~30 GPU-ghante/hafta, T4 ×2) pe training chalaye, bina notebook khole:

- Training gate pe kisi model ke saath **"Kahan chalega: CPU / Kaggle GPU"** chuno.
- Platform data ka anjaan, zaroori hissa private Kaggle dataset mein bhejta hai, apna fixed training script Kaggle pe chalata hai, live status dikhata hai, model weights wapas laata hai.
- **Platform model ko apne hidden test data pe khud dobara score karta hai.** Kaggle ka bataya koi number leaderboard mein nahi jaata.

Is phase mein remote chal sakne wale models: graph **GCN / GraphSAGE** (node + link) aur NLP **fine-tuned MiniLM (SetFit-style)**. 7e Vision isi runner pe apna "package" jodega.

**Is phase mein nahi:** Colab (koi job API nahi), doosre paid clouds, multi-GPU training, Kaggle pe hyperparameter tuning (tuning CPU pe; Kaggle pe sirf final fit).

## 2. Research (20 Dec 2026, Kaggle CLI 2.2.5 khud install karke dekha)

| Baat | Design pe asar |
|---|---|
| `kaggle kernels push -p FOLDER --accelerator NvidiaTeslaT4 --timeout SECONDS`: code + `kernel-metadata.json` upload karke run shuru. `--timeout` Kaggle pe run ki asli limit. P100 retire ho chuka (warning). | Budget Kaggle pe bhi lagta hai; chalta run apne aap ruk jaata hai (Stop ka aadha hal). Default accelerator `NvidiaTeslaT4`. |
| `kernels status`, `kernels logs`, `kernels output -p DIR`, `kernels delete`; `datasets create / status / delete`. | Live status + Kaggle ka log hamare live log mein; safai mumkin. |
| Push sirf code file bhejta hai; data `dataset_sources` (private dataset) se. Naya dataset pehle "processing" mein hota hai. | Flow: dataset create → `datasets status` ready hone tak ruko → push. |
| Metadata: `is_private`, `enable_gpu`, `enable_internet`, `dataset_sources`, `machine_shape`. | `is_private: true`, **`enable_internet: false`** (torch Kaggle image mein pehle se hai; hamare GNN plain PyTorch mein hain). |
| Auth order: env `KAGGLE_API_TOKEN` (naya `KGAT_...` token) → legacy username + key (`KAGGLE_USERNAME` / `KAGGLE_KEY` ya `kaggle.json`) → **`~/.kaggle/access_token` file**. | Token sirf job ke subprocess ke env mein; HOME / USERPROFILE / KAGGLE_CONFIG_DIR ek khaali temp folder pe, taaki worker ke Windows account ki koi purani file kabhi use na ho. |
| `kaggle 2.2.5` ki dependency `six` uski requirements mein nahi hai (install ke baad import fail). | `requirements.txt` mein `six` alag se, test jo import check kare. |
| Kaggle Terms: personal use, kisi third party ki taraf se nahi. | Har user apna account; platform ka koi shared account kabhi nahi. Launch se pehle Kaggle se likhit confirm (README mein note). |

## 3. Flow

```
training gate (user: model X -> "Kaggle GPU", consent tick)
  -> graph/nlp training step: CPU models normal (shared Trainer)
  -> remote model X:
       package.build()      anjaan data + config.json + fixed train script (repo ka template)
       provider.upload()    private dataset "mle-<run>-<model>" (status ready tak)
       provider.submit()    kernel push --accelerator NvidiaTeslaT4 --timeout <budget>
       provider.poll()      har 15 s status (+ naye log lines) -> live log; Stop / timeout check
       provider.fetch()     kernels output -> weights + train_log.json (size limit, sha256)
       package.rescore()    server CPU pe weights load -> apna holdout -> asli metrics
       provider.cleanup()   kernel + dataset delete (na ho sake to UI pe naam)
  -> evaluation / recommendation / registry: bilkul waise hi (model "trained on Kaggle T4")
```

## 4. Architecture faisle

| # | Faisla | Kyun |
|---|---|---|
| R1 | **Teen taale, teeno chahiye:** (a) workspace admin ki setting **"Remote GPU (Kaggle)"** (`workspaces.remote_compute`, default off, sirf admin, audit log); (b) user ne **apna** Kaggle account joda; (c) training gate pe **is run ke liye consent** tick. Ek bhi na ho to "Kaggle GPU" option disabled, wajah ke saath. | Data company ke bahar (Kaggle / Google) jaata hai: admin, user aur har run, teeno ki marzi. |
| R2 | **Connection per user:** naya table `compute_connections` (organization_id, user_id, provider `kaggle`, kaggle_username, token_encrypted, token_kind `api_token` / `legacy_key`, verified_at, last_error). Run usi user ke account pe chalta hai jisne training approve ki. | Quota aur terms user ke hain; doosre member ka token kabhi nahi. |
| R3 | **Token ki hifazat:** Windows **DPAPI** (`CryptProtectData`, ctypes, extra library nahi) + app ka entropy value. DB mein sirf encrypted bytes. API token kabhi wapas nahi deta (sirf "connected as <username>"). Logs, errors, events, audit mein redaction (`KGAT_` aur key pattern). Connect pe ek asli Kaggle call (`kernels list --mine`, 1 result) se verify. Disconnect = row delete. | Spec: secrets na source mein na logs mein; Windows permissions. DPAPI server ke Windows account se bandha hai: server / service account badla to users dobara connect karein (README). |
| R4 | **Kaggle CLI hamesha alag subprocess mein:** `python -m kaggle ...` with `env = {KAGGLE_API_TOKEN, HOME, USERPROFILE, KAGGLE_CONFIG_DIR -> job ka temp folder, PATH, SYSTEMROOT}` aur kuch nahi. Har call ka timeout. Output parse karke sirf zaroori fields. Ek worker process mein kabhi global login nahi. | Do tenants ke jobs ek worker mein hon to token kabhi mix na ho; worker ke account ki `~/.kaggle` file kabhi use na ho. |
| R5 | **Sirf zaroori, anjaan data jaata hai (package ki zimmedari):** graph: node ids integers, features sirf numbers, **holdout labels kabhi upload nahi** (node: sirf training nodes ke labels; link: sirf training graph + training pairs; test edges kabhi nahi). NLP: sirf training rows ka **masked** text + label; holdout rows kabhi nahi. Dataset hamesha private. | Privacy; aur Kaggle pe chalne wala code holdout dekh hi nahi sakta, isliye wahan se aaya score "test" ho hi nahi sakta. |
| R6 | **Code hamara, fixed template:** Kaggle pe chalne wala script repo mein (`app/services/remote_gpu/templates/*.py`), wahi model class jo server pe hai (single file bana ke bhejte hain). LLM koi code nahi likhta; sirf approved hyperparameters `config.json` mein. Script ka sha256 run record mein. | Spec: "Never let LLMs directly execute arbitrary Python". |
| R7 | **Platform khud dobara score karta hai:** Kaggle se sirf `weights.npz` (+ `train_log.json`: epochs, loss). Server unhe `np.load(allow_pickle=False)` se padhta hai (pickle bilkul nahi), har array ka naam, shape aur NaN/inf check karta hai, phir usi class mein CPU pe load karke apne holdout pe score. Kaggle ka log sirf "training curve" ke roop mein dikhta hai, leaderboard mein kabhi nahi. Weights ka sha256 + size limit (200 MB). | Spec: "never invent metrics"; bahar ke number pe bharosa nahi; weights file se code chalne ka risk nahi. |
| R8 | **Job flow, Phase 5 queue ke andar:** remote model usi training job ka hissa; worker poll karta hai (15 s), heartbeat chalta rehta hai. Statuses live log mein: uploading → waiting for Kaggle → running on T4 → downloading → re-scoring. Max wait = budget + 20 min (Kaggle queue), phir "timed out". Saaf errors: token galat / expire, phone verification nahi, GPU quota khatam, dataset processing fail. | Wahi events, Stop, retry; naya infra nahi. |
| R9 | **Retry / restart:** remote state (`kernel_slug`, `dataset_slug`, `version`, `weights_sha256`) `model_candidates.details.remote` mein. Retry pe: weights aa chuke to dobara nahi bhejte; Kaggle pe chal raha ho to wahi poll karte hain; warna naya push. | Worker crash ke baad user ka quota dobara barbaad na ho. |
| R10 | **Stop:** platform turant "stopped" maanta hai, output ignore, aur `kernels delete` ki koshish (Kaggle ka asli cancel call session id maangta hai jo push nahi deta, isliye delete + `--timeout` hi rasta hai). Na ho sake to `--timeout` run ko khatam karega; UI saaf bolta hai "Kaggle pe run zyada se zyada N min mein apne aap rukega". | Imaandaar message; quota ka nuksaan seemit. |
| R11 | **Safai:** run khatam (pass / fail / stop) → kernel + dataset delete. Na ho sake to run ke "Downloads" tab mein naam + link, taaki user khud hata sake. NLP ka MiniLM model ek baar ka private dataset `mle-minilm-<revision>` user ke account mein (hash se pehchana, har run upload nahi). | User ke account mein kachra na rahe; 90 MB har baar na bhejna pade. |
| R12 | **Generic code:** `app/services/remote_gpu/`: `provider.py` (interface: verify, upload, submit, status, logs, fetch, cleanup), `kaggle.py` (CLI subprocess), `fake.py` (tests ke liye, koi network nahi), `secrets.py` (DPAPI), `runner.py` (poll loop, events, timeouts). Packages: `app/ml/graph/remote.py`, `app/ml/nlp/remote.py`. 7e Vision apna package jodega. | Reusable; tests offline aur free. |
| R13 | **Kab suggest karein:** default CPU. Agent / rules "Kaggle GPU" suggest karte hain jab CPU estimate > 5 min (bada graph, SetFit > 5k rows) aur teeno taale khule hon. Estimate mein Kaggle ka startup (~2-4 min) shaamil, taaki chhote kaam pe CPU hi tez dikhe. | User ka faisla: user chune, agent suggest kare. |

## 5. UI

- **Profile menu → "Connected accounts":** Kaggle card: token field (password type), "Verify & connect", "Connected as <username>", last error, Disconnect. Help text: Kaggle → Settings → API → "Create New Token"; GPU ke liye phone verification.
- **Sidebar (workspace ke neeche):** "Remote GPU (Kaggle): off · Turn on" (admin only, confirm dialog, AI data sharing jaisa).
- **Training gate:** remote-capable model ki row mein "Where: CPU / Kaggle GPU" + time estimate dono ka; Kaggle chuna to consent box: "Training rows (masked / anonymised) will be uploaded to a private dataset in your Kaggle account. Test data never leaves this server."
- **Live log:** Kaggle status lines + Kaggle ke log ki aakhri lines.
- **Results:** model row pe badge "Kaggle T4 · re-scored here"; training curve (Kaggle log se, label "reported by Kaggle"); cleanup na hua ho to naam.

## 6. DB aur API

- Migration: `compute_connections` table; `workspaces.remote_compute` boolean (default false).
- API:
  - `GET /me/connections`, `PUT /me/connections/kaggle` (`{"token": "..."}` ya `{"username", "key"}`; verify karke save), `DELETE /me/connections/kaggle`.
  - `PATCH /workspaces/{id}` mein `remote_compute` (admin, audit).
  - Training gate payload: har model ke saath `where_options` + `remote_available` + wajah; plan mein `where: {"graph_gcn": "kaggle"}` + `remote_consent: true`.

## 7. Windows risks

| Risk | Upaay |
|---|---|
| DPAPI user-scope: encrypt aur decrypt ek hi Windows account se. API (encrypt) aur worker (decrypt) alag service accounts pe chale to decrypt fail. | Dono ek hi service account se chalein (Phase 8 WinSW config mein likha jaayega); `CRYPTPROTECT_LOCAL_MACHINE` option nahi (machine ke har user ko khol deta). Decrypt fail = "please reconnect Kaggle", crash nahi. |
| Subprocess ko khaali env dene pe Windows ko `SYSTEMROOT` chahiye (warna Python / SSL fail). | Env mein `SYSTEMROOT`, `PATH`, `TEMP` / `TMP` (job folder) rakhte hain; test isko check karta hai. |
| Long path / temp folder cleanup: Kaggle output folder delete fail (file lock). | Job folder `STORAGE_ROOT` ke andar; cleanup best effort, startup pe purane folders saaf. |
| Laptop sleep (7d mein dekha): poll ruk jaata hai, Kaggle pe run chalta rehta hai. | Jaagne pe poll wahi se; Kaggle pe run `--timeout` se khud rukta hai; max wait ke baad saaf "timed out". |
| `kaggle` package ki missing dependency (`six`). | requirements mein pin; import test. |

## 8. Tests (sab fake provider se, network nahi)

1. DPAPI round trip; galat entropy pe fail; token kabhi API response / log / event / audit mein nahi.
2. Teeno taale: setting off / connection nahi / consent nahi → plan reject (400, saaf column).
3. Graph package: upload folder mein holdout labels / test edges **nahi** hain (files khol ke check).
4. NLP package: holdout rows ka text upload mein nahi; text masked hai.
5. Kaggle subprocess env: sirf allowed keys; HOME / USERPROFILE job folder pe.
6. Poll: queued → running → complete; error (quota / auth) → model "failed" saaf message, baaki models normal.
7. Re-score: fake provider "jhoothe" metrics bheje to bhi leaderboard mein server ka score; weights tensors-only load; badi / tampered file reject.
8. Stop beech mein → stopped, delete call hui, output ignore.
9. Retry: weights pehle aa chuke → dobara push nahi.
10. Timeout → "timed out", cleanup.
11. Doosre user ka connection kabhi use nahi (do users, ek workspace).

## 9. Implementation order

1. `secrets.py` (DPAPI) + `compute_connections` + `remote_compute` migration + connection API + tests.
2. `provider.py` interface, `fake.py`, `kaggle.py` (subprocess, env isolation, parsing), `runner.py` (poll, events, timeout, stop).
3. Graph package (`app/ml/graph/remote.py` + template) + training gate `where` + re-score + tests.
4. NLP package (SetFit template, MiniLM dataset ek baar) + tests.
5. Frontend: Connected accounts, sidebar toggle, training gate column + consent, live log, badges.
6. Live: user UI mein apna token daale (chat mein kabhi nahi) → asli T4 pe GraphSAGE + SetFit run → re-score → screenshots. Docs, interview notes + PDF.

## 10. Done kab

- User UI se Kaggle jod / hata sakta hai; token kahin dikhta nahi (test).
- Teeno taale ke bina Kaggle option kabhi nahi chalta (test).
- Holdout / test data kabhi upload nahi hota (test, files khol ke).
- Asli T4 run user ke account pe: graph GNN aur SetFit, server ka re-score leaderboard mein, Kaggle pe kernel + dataset saaf.
- Kaggle fail / quota khatam / Stop / timeout pe saaf message, baaki models normal.
- Saare purane tests pass; naye tests pass; `alembic check` clean; `npm run build` pass.

## 11. Implementation ke baad (20 Dec 2026)

Design se jo badla, aur kyun:

| Kya | Pehle socha | Bana | Kyun |
|---|---|---|---|
| Weights format | `weights.pt` | `weights.npz` | `.pt` pickle hai; npz `allow_pickle=False` ke saath sirf numbers. |
| Folder names | `remote/<model>/upload`, `upload_code` | `gpu/<model bina graph_>/u`, `c`, `o` | Windows 260 character path limit: test mein link model ki path 268 ho gayi thi (`FileNotFoundError`). |
| Leaderboard API | poora `details` | `details.remote` mein sirf `result` | Job ke refs (approver ka Kaggle username, dataset naam) server pe hi rehte hain. |
| Remote model fail | retry se continue | model "failed" + reason + advice; baaki models chalte rehte hain | Local model jaisa hi. Worker crash (status "training") pe retry wahi Kaggle run poll karta hai. |
| NLP SetFit on Kaggle | 7R mein | agla chhota step | Fine-tuning labels se seekhta hai, isliye honest CV ke liye har fold ka fine-tune GPU pe alag chahiye; ye graph se bada kaam hai. |

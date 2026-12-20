# Phase 7c Design: NLP (Text) Lead Agent

> Status: ✅ Implemented (20 Dec 2026), commit ka intezaar
> Branch: `phase-7-specialist-agents` (7b commit `d5954a7` ke upar)
> Phase 7 order: Time-Series ✅ → Anomaly ✅ → **NLP** → Graph → Vision.

## 1. Goal

Bahut sa business data asal mein **text** hota hai: product reviews, support tickets, emails, complaints, survey answers. Abhi router aise column ko pehchaan leta hai ("free text"), lekin koi specialist nahi hai, isliye workflow "unsupported" pe khatam hota hai. Tabular pipeline text columns ko training se bahar kar deti hai.

Phase 7c ek alag **NLP Lead Agent** (LangGraph subgraph) banata hai jo teen sawaalon ka jawab deta hai:

1. **Label ho** (jaise `sentiment`, `category`, `priority`, `rating`): "naye text ka label kya hoga?" → text classification / regression.
2. **Label na ho, classes pata hon** (jaise "refund, delivery, quality"): LLM kuch rows ke label *suggest* karta hai, user unhe dekh ke sahi karta hai, model sirf approved labels pe seekhta hai → **LLM-assisted labelling**.
3. **Label na ho, classes bhi na pata hon**: "in texts mein kaun kaun se topics hain?" → topic discovery (groups, top words, asli example sentences).

User ke faisle (19-20 Dec 2026):
1. **Label + bina label dono.** Bina label wale data pe koi accuracy nahi dikhegi, sirf maapi hui quality (silhouette).
2. **Bhasha: English default + multilingual option.** Agent non-English text dekhe to multilingual model suggest kare; user review gate pe chune.
3. **Pretrained models: setup script, phir offline.** Server training ke beech internet pe nirbhar nahi rahega.
4. **Text + baaki columns saath.** Review text ke saath price, category jaise columns bhi model mein (user review gate pe chunega).
5. **Fine-tuning 7c mein:** chhote MiniLM ka SetFit-style fine-tuning (CPU pe minute).
6. **NER (spaCy): privacy + insight.** Logon ke naam bhi mask, aur results mein "top mentioned companies/places".
7. **Summary: extractive hamesha, LLM summary sirf opt-in.**
8. **LLM labelling: opt-in ke saath.** Workspace setting "Data samples LLM ko bhejne do", default **band**.

## 2. Flow (subgraph)

```
modality_router ── text ──► nlp_lead
  START → nlp_profiler            (rules: text columns, length, language guess, duplicates, label candidates)
        → nlp_problem             (LLM + fallback: task, text columns, target, extra columns, embedding model)
        → approve_nlp_review ⏸    (user: task, text columns, target / class names, extra columns, language model)
        → nlp_preparation         (LLM + fallback: cleaning steps, masking incl. names, duplicates, min length)
        → approve_nlp_prep ⏸      (approve / edit / reject)
        → nlp_prep_executor       (new dataset version "text_prepared"; NER entity counts)
        ├─ task = llm_labeling → nlp_labeling (LLM suggests labels for a sample, masked text)
        │                       → approve_nlp_labeling ⏸ (user corrects; agreement measured)
        │                       → (continues as classification on the approved rows only)
        → nlp_model_selection     (rules shortlist by size/language/model availability + LLM choice)
        → approve_nlp_training ⏸  (user: models, metric, budget)
        ├─ label hai → nlp_training (shared Trainer: CV + Optuna) → nlp_evaluation
        │              (holdout, top words, mistakes, per-class summary; llm_labeling: label all rows → "text_labeled")
        └─ topics    → nlp_topics (k = 3..15, har k ka silhouette maapo)
                     → approve_nlp_topics ⏸ (user: topics ki ginti, AI-suggested naam edit)
                     → nlp_topic_output (new version "text_topics", topic model bundle)
        → recommendation          (Phase 5 wala agent: number check ke saath)
  → final_report
```

## 3. Architecture faisle

| # | Faisla | Kyun |
|---|---|---|
| 1 | **Router:** free-text column (average ≥ 50 characters, mostly unique) mile to `text` modality (router mein ye detection pehle se hai). User Pipeline page pe "Data type → Text" se khud bhi chun sakta hai, ya badal sakta hai. | Text column saaf pehchaan mein aata hai; anomaly jaisa "goal" wala confusion nahi hai. |
| 2 | **Alag subgraph, shared services.** Agent contract, `step_run`, approvals, job queue, events, `model_candidates`, recommendation, registry, MLflow: sab reuse. **Phase 5 ka shared `Trainer` (CV, Optuna successive halving, time budget, stop) bina copy ke reuse**; NLP sirf apna pipeline builder (text featurizer + model) deta hai. | Master spec rule 20 (reusable services); training logic do jagah nahi. |
| 3 | **Teen text representations:** (a) **TF-IDF** (word 1-2 grams + optional char 3-5 grams): fast, har bhasha pe, top words se samjhaya ja sakta hai. (b) **Frozen sentence embeddings** (pretrained MiniLM, CPU): meaning samajhti hain ("bekaar" aur "worst" paas paas). (c) **Fine-tuned MiniLM (SetFit-style)**: classes ke hisaab se thoda sa fine-tune. Har model candidate = representation + model. | Chhota data / specific words → TF-IDF aksar jeetta hai; synonyms / chhote texts → embeddings; kam labels pe fine-tuning. Teeno try karke asli score se faisla. |
| 4 | **Models (registry):** classification: TF-IDF + Logistic Regression, TF-IDF + Linear SVM, TF-IDF + Complement Naive Bayes, Embeddings + Logistic Regression, Embeddings + LightGBM, Fine-tuned MiniLM (SetFit). Regression: TF-IDF + Ridge, Embeddings + Ridge, Embeddings + LightGBM. Optuna spaces code mein fixed (TF-IDF n-grams, min_df, max_features, C, alpha ...). | Text pe yahi models CPU pe fast aur strong hain; LLM hyperparameter nahi likhta. |
| 5 | **SetFit-style fine-tuning bina `setfit` library ke.** `setfit` 1.2.0 (2024) ke baad update nahi hui; wahi tareeka `sentence-transformers` ki apni training (contrastive pairs, `CosineSimilarityLoss`, 1 epoch, pairs ki ginti capped) + Logistic Regression head se. Rules ise sirf ≤ 20k rows pe suggest karte hain; time estimate dikhta hai; Optuna nahi (fixed recipe), sirf head ka `C`. Fit train rows pe hi, CV folds ke andar bhi. | Har class ke 8-64 examples se achha result; ek kam dependency; leakage nahi kyunki fine-tuning har fold ke train hisse pe hoti hai. |
| 6 | **Embedding models:** English `sentence-transformers/all-MiniLM-L6-v2` (384 dim, ~90 MB). Multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (~470 MB, Hindi bhi). Dono Apache-2.0. Text 256 tokens pe truncate. | Chhote, CPU pe chal jaate hain, commercial use allowed. |
| 7 | **Language guess (rules, koi extra library nahi):** Devanagari/Arabic/other script ka share, aur English stopwords ka share. Non-English lage to agent multilingual model suggest karta hai; user review gate pe chunta hai. | Hinglish (roman script) bhi pakda jaata hai, kyunki usmein English stopwords kam hote hain. |
| 8 | **Offline models, bina HF cache ke:** `scripts/download_models.py` har model ko `snapshot_download(repo, revision=<pinned commit>, local_dir=storage/model_cache/<name>)` se ek saadhe folder mein laata hai (asli files, symlinks nahi), aur spaCy model ka pinned wheel (sha256 check) usi folder mein extract karta hai. Runtime pe `HF_HUB_OFFLINE=1`; models **folder path** se load (`SentenceTransformer(path)`, `spacy.load(path)`). Script `manifest.json` likhti hai (repo, revision, license, file hashes). Model na mile to us model ke candidates "unavailable: run scripts/download_models.py"; TF-IDF phir bhi chalta hai, NER na ho to sirf regex masking. | Production server training ke beech internet pe nirbhar nahi; silent download ya silent model change nahi. |
| 9 | **Embeddings ek hi baar banti hain.** Frozen embedding row-wise hai (labels nahi dekhti), isliye saare rows ki embeddings ek baar banake run folder mein `.npy` cache. CV folds, Optuna trials aur retry sab cache use karte hain. (Fine-tuned model ki embeddings har fold mein alag banti hain; woh cache nahi.) | CPU pe embedding sabse mehenga step hai; frozen model mein kuch "fit" nahi hota, isliye leakage nahi. |
| 10 | **Text + baaki columns:** ColumnTransformer: text column(s) → TF-IDF/embeddings, numeric → median + scale, categorical → one-hot / frequency (shared builder). Target aur ID columns kabhi feature nahi (validator). | User ka faisla #4; leakage guard wahi jo tabular mein. |
| 11 | **Preparation plan (gate ke saath, Phase 4 rule "har plan pe"):** HTML hatana; URLs/emails/phone numbers regex se `<url>`/`<email>`/`<phone>`; **logon ke naam spaCy NER se `<person>`**; whitespace normalise; lowercase (TF-IDF ke liye); khaali/bahut chhote texts hatana; **exact duplicate texts hatana**. Output naya dataset version `text_prepared` (Parquet), original waisa hi. Executor har entity type ki ginti aur top companies/places (ORG/GPE/LOC) bhi nikalta hai (insight card). | Masking privacy ke liye (model aur LLM personal data na dekhe). Duplicates hataye bina wahi text train aur test dono mein aa jaata hai aur score jhootha bada dikhta hai. |
| 12 | **Workspace setting `llm_data_sharing` (default band, sirf admin badal sakta hai, audit log).** Band ho to LLM ko sirf aggregate jaankari jaati hai (column naam, stats, top words); **koi raw text row nahi**. On ho to LLM ko masked text ke samples (cap: labelling 200 rows, summary 20 per topic, 300 characters per text). | SaaS mein customer ka data bina ijaazat ke bahar (Groq/Gemini) nahi jaana chahiye. |
| 13 | **LLM-assisted labelling (sirf setting on ho tab):** user review gate pe class names deta hai (2-20). LLM ~200 rows (stratified nahi ho sakta, isliye diverse sample: embeddings pe KMeans se har cluster se rows) ke label suggest karta hai, har label ke saath "unsure" option. Gate `nlp_labeling` pe user table mein sahi karta hai. **Agreement** (LLM vs user, kitne label bina badle rahe) asli maapa jaata hai aur dikhta hai. Model sirf user-approved labels pe train; holdout bhi unhi mein se. Phir model baaki saari rows ko label karta hai → naya version `text_labeled` (`predicted_label`, `confidence`, `label_source` = `human` / `model`). | LLM label bina review ke kabhi training mein nahi jaata; numbers maape hue; har row pe saaf ki label insaan ka hai ya model ka. |
| 14 | **Metrics:** classification default **macro F1** (text classes aksar imbalanced), saath mein accuracy, balanced accuracy; regression RMSE / MAE / R². Holdout 20%, stratified; CV training split pe hi. Labelling mein holdout chhota hota hai, isliye UI holdout rows ki ginti saath dikhata hai. | Shared `metrics.py` reuse; honest metric. |
| 15 | **Topics (label nahi, classes nahi):** embeddings (ya TF-IDF + SVD agar model nahi) pe KMeans, k = 3..15; har k ka **cosine silhouette** asli maapa jaata hai. Har topic ke top words class-based TF-IDF se, 5 example texts. LLM **topic ka naam suggest** karta hai (setting band: sirf top words se; on: examples bhi); UI pe "AI-suggested name", editable. | Naam explanation hai, number nahi; silhouette maapa hua hai. Spec: "Never invent model scores". |
| 16 | **Summary:** har topic / class ke liye **extractive summary** hamesha: centroid ke sabse paas ke 3 asli sentences (embeddings se; model na ho to TF-IDF se). Setting on ho to saath mein LLM ka 2-3 line "AI summary", saaf label ke saath. | Extractive summary koi naya text nahi banati, isliye galat baat gadh nahi sakti; LLM summary sirf ijaazat se. |
| 17 | **Explain:** TF-IDF linear models ke liye har class ke top words (coefficients se), aur `/predict` pe "kaun se words ne ye label diya". Har model ke liye holdout ke kuch galat predictions (mistakes). Embedding / fine-tuned models ke liye sirf mistakes. | Wajah rules se nikalti hai, LLM se nahi. |
| 18 | **Registry:** problem_type `text_classification` / `text_regression` / `text_topics`. Bundle = preparation steps + pipeline (featurizer + model) + model folder naam aur pinned revision. Fine-tuned MiniLM ka weights folder bundle ke saath save hota hai. `/predict` aur batch CSV wahi; output label/probability (ya topic + naam), aur linear models ke liye top words. | Naya endpoint nahi chahiye; text bhi ek column hi hai. |
| 19 | **LLM sirf choice aur explanation mein** (task/columns, prep plan, model choice, label suggestions jo insaan approve kare, topic naam, summary, recommendation), validator ke peeche. Profiler, masking, metrics, top words, silhouette, agreement: rules. | Numbers kabhi LLM se nahi. |

## 4. Approval kinds aur DB

- `approval_requests.kind` mein 5 naye: `nlp_review`, `nlp_prep_plan`, `nlp_labeling`, `nlp_training_plan`, `nlp_topics` (migration check constraint badalta hai, 7a/7b jaisa).
- `workspaces` mein naya column `llm_data_sharing BOOLEAN NOT NULL DEFAULT false` (isi migration mein).
- Naya table nahi. `model_candidates` (keys `nlp_tfidf_logreg`, `nlp_embed_lightgbm`, `nlp_setfit_minilm`, ...) aur `dataset_versions` (labels `text_prepared`, `text_labeled`, `text_topics`) reuse.
- Settings: `NLP_MODEL_DIR` (default `storage/model_cache`), `NLP_EMBED_MAX_ROWS` (default 50k; CPU pe ~100-180 texts/second maapa gaya), `NLP_SETFIT_MAX_ROWS` (default 20k). Inse upar wale models rules se bahar, user warning ke saath chun sakta hai.

## 5. API

- Naya route nahi: maujooda `PATCH /workspaces/{id}` mein `llm_data_sharing` field; sirf admin role badal sakta hai; audit log entry.
- `/models/{id}/predict` aur `/predict-file` text models ke liye `label`, `probability` (ya `topic`, `topic_name`) aur linear models ke liye `top_words` lautate hain.
- UI: Settings mein workspace ka toggle (saaf likha: kya bahar jaata hai, kya nahi); Models page "Try it" mein text box.

## 6. Windows risks

| Risk | Kya karenge |
|---|---|
| **PyTorch install bada** (~250 MB CPU wheel). | Windows pe pip default torch CPU build hai; `torch` aur `sentence-transformers` requirements mein. Vision (7e) aur Graph (7d) bhi isi torch ko reuse karenge. Install ke baad smoke test. |
| **OpenMP clash:** torch (Intel `libiomp5md.dll`) aur LightGBM/XGBoost ek hi process mein, Windows pe "OMP Error #15" de sakte hain. | Implementation ke pehle step mein smoke test: ek process mein torch embeddings + fine-tune step + spaCy + LightGBM + XGBoost + CatBoost. Clash aaye to embedding/fine-tuning ek alag subprocess mein (worker same rahega). `KMP_DUPLICATE_LIB_OK` jaisa hack use nahi karenge. |
| **Hugging Face cache symlinks** Windows pe bina Developer Mode ke nahi bante. | **HF cache use hi nahi karenge** (faisla #8). **Verified (20 Dec 2026, is machine pe):** `snapshot_download(..., local_dir=...)` se all-MiniLM-L6-v2 ki 10 files aayi, **0 symlinks**, aur `HF_HUB_OFFLINE=1` pe dobara padhna chala. Revision pin: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, license apache-2.0. |
| **spaCy model pip package hai** (GitHub release se). | Runtime pe pip install nahi: script pinned wheel (spaCy 3.8 ke saath compatible `en_core_web_sm` / `xx_ent_wiki_sm` 3.8.0) download karke sha256 check karti hai aur model folder extract karti hai; `spacy.load(folder)`. spaCy 3.8.21 ka Windows cp312 wheel maujood hai (checked). |
| **Torch threads aur worker CPUs.** | `torch.set_num_threads(AML_WORKER_CPUS)`, taaki ek worker poori machine na le. |
| **Lambi file path** (model folders gehre hote hain). | Cache root chhota (`storage/model_cache/<short name>`); script path length check karti hai. |
| **Bade text files (memory).** | Embedding batch mein (64 rows), float32; TF-IDF sparse matrix; text 256 tokens pe truncate; NER batch (`nlp.pipe`) aur sirf zaroori pipes (parser off). |

## 7. Kya nahi (baad mein)

- Bade models (BERT-base, ~110M parameters) ka **poora fine-tuning** aur GPU training: deep learning wale kaam ke saath "GPU via Kaggle" system (neeche section 10).
- Local models se abstractive summary (BART jaise, CPU pe slow); abhi extractive + opt-in LLM.
- Translation, question answering, multi-label (ek text ke kai labels).
- Active learning loop (model khud poochhe kaun si rows label karni hain): labelling ke baad agla qadam.

## 8. Implementation order

1. Libraries install (torch CPU, sentence-transformers, spaCy) + **Windows smoke test** (embedding, chhota fine-tune, spaCy NER, boosting libs ek process mein; offline load).
2. `scripts/download_models.py` (pinned revisions, manifest, hashes) + settings (`NLP_MODEL_DIR`, offline flags).
3. `app/ml/nlp/`: `text.py` (cleaning, regex + NER masking, language guess), `featurize.py` (TF-IDF, cached embeddings, SetFit), `models.py` (registry + Optuna spaces), `topics.py`, `summary.py`, `labeling.py`, `explain.py`, `bundle.py`.
4. Shared `Trainer` mein chhota hook: pipeline builder bahar se diya ja sake (tabular ka behaviour same rahe, tests se check).
5. Workspace setting `llm_data_sharing` (model, migration, `PATCH /workspaces/{id}` field, admin check, audit) aur ek shared helper jo LLM prompt mein raw text tabhi daale jab setting on ho.
6. Schemas + `app/agents/nlp/`: context, profiler, problem, preparation, prep executor, labeling, model selection, gates, training, evaluation, topics, graph.
7. Orchestrator + router (`text` → `nlp_lead`), approval kinds migration.
8. Inference, registry, `/predict` text output.
9. UI: review/prep/labeling/training/topics editors, text results (top words, mistakes, summaries, entities, topic cards), workspace setting toggle, Models "Try it" text box.
10. Tests (synthetic reviews: labelled + unlabelled; English + Hinglish; setting band pe koi raw text LLM ko nahi), docs, interview notes.
11. Live run: asli Groq ke saath reviews dataset, labelling ke saath bhi, register, `/predict`.

## 9. Done kab

- Labelled text pe classification aur regression chalte hain; holdout score maapa hua, top words aur mistakes dikhte hain.
- SetFit-style fine-tuned model train hota hai aur leaderboard mein baaki models ke saath asli score se compare hota hai.
- LLM labelling: setting band ho to option disabled (saaf wajah ke saath); on ho to suggestions aate hain, user ke sahi kiye labels hi training mein jaate hain, agreement maapa hua; `text_labeled` mein har row ka `label_source`.
- Bina label topics milte hain; har k ka silhouette asli hai; topic naam "AI-suggested" likh ke editable; extractive summary asli sentences.
- Naam masking: `<person>` aata hai; top companies/places card dikhta hai.
- Setting band pe kisi bhi LLM prompt mein raw text row nahi jaati (test).
- Models offline load hote hain; model na ho to TF-IDF models phir bhi chalte hain.
- Duplicate texts train/test dono mein nahi jaate (test). Target kabhi feature nahi bante (test).
- Registered text model `/predict` pe label + top words deta hai.
- Saare purane tests pass; naye NLP tests pass; `npm run build` pass; `alembic check` clean.

## 10. Aage ke liye: GPU via Kaggle (abhi nahi banega)

> Update (20 Dec 2026): generic Kaggle GPU runner ka design [PHASE_7D_GRAPH_DESIGN.md](PHASE_7D_GRAPH_DESIGN.md) section 4 mein likha gaya, lekin user ne use abhi rok diya; baad mein banega.

User ka faisla (20 Dec 2026): **students ke paas GPU nahi hota, isliye platform se hi Kaggle ke free GPU pe model train/fine-tune ho sake.** Ye system tab banega jab deep learning (bade fine-tuning, Vision 7e, Graph 7d ke PyTorch models) aayega. 7c mein sab CPU pe chalta hai, isliye 7c ko iski zaroorat nahi.

Research (20 Dec 2026) se jo pata chala, aur jo design ka aadhaar banega:

| Baat | Matlab |
|---|---|
| Kaggle free GPU: 2× T4, ~30 ghante/hafta, session 12 ghante tak. | Aaj ka sabse bharose wala recurring free GPU. |
| Kaggle API: `kernels push` (code + metadata, GPU on, run start), `kernels status`, `kernels output`. | Platform se notebook bhejna aur result wapas lena technically mumkin hai. |
| Kaggle Terms: service "personal, non-commercial use" ke liye, "kisi third party ki taraf se nahi". | **Platform apne account se users ke jobs nahi chala sakta.** Har user apna Kaggle account aur apna API token jode (BYO account); job user ke account pe, user ke quota se chale. Launch se pehle Kaggle se likhit confirm lena hoga ki ye allowed hai. |
| Colab free: limits badalti rehti hain, koi official job API nahi. | Sirf "notebook export" option, automatic nahi. |

Design ka khaka (baad mein poora design banega):
1. **Workspace → Connect Kaggle:** user apna `kaggle.json` token deta hai; token encrypted (Windows DPAPI / secret store) rakha jaata hai, logs mein kabhi nahi; user kabhi bhi disconnect kar sake.
2. **Training gate pe naya option "Run on Kaggle GPU (your account)":** platform approved plan + masked data ko user ke account pe *private* Kaggle dataset aur notebook banake `kernels push` karta hai (GPU on, internet sirf pinned model download ke liye).
3. Naya job type `remote_kaggle`: worker `kernels status` poll karta hai, logs events mein dikhaata hai, quota/timeout ka saaf message.
4. **Result wapas:** `kernels output` se model file. Platform model ko **apne holdout pe khud dobara score karta hai**; Kaggle se aaye numbers pe bharosa nahi (spec: "never invent metrics"). Pass hone pe hi registry.
5. **Fallback "Export notebook":** agar user token na jodna chahe ya Kaggle allow na kare: notebook + data zip download, user khud Kaggle/Colab pe chalaye, phir "Import model" (wahi holdout re-score).
6. Privacy: data Kaggle (Google) pe jaata hai, isliye har run se pehle saaf consent; sirf masked data; dataset private.

## 11. Implementation ke baad (20 Dec 2026)

- **Tests:** 13 naye (`tests/test_nlp.py`). Kul **151 pass**. Migration upgrade → downgrade → upgrade theek, `alembic check` saaf. `npm run build` pass.
- **Live check (asli API + alag worker + asli Groq LLM `openai/gpt-oss-120b`, 1,460 support tickets, 4 categories):**
  - Auto routing **text** ("free text is the main content of the data"). LLM ne task classification, target `category`, extra columns `channel`, `order_value` chune; `ticket_id` rules ne bahar kiya ("an id").
  - Sharing band tha, isliye "Label with AI help" disabled dikha, wajah ke saath.
  - Cleaning: 142 HTML, 102 link, 177 email, 120 phone wali rows; 883 duplicates hate (1,460 → 577). Masked: 67 `<url>`, 92 `<email>`, 68 `<phone>`, 135 `<person>`.
  - LLM ne 4 models chune (SetFit bhi); training ~290 s; SetFit ~110 s (estimate 112 s ke kareeb). Synthetic data aasaan tha: sab models holdout F1 1.0 ke aas-paas (asli data pe ye nahi hoga).
  - Register → production → `/predict`: label + probabilities + words. Pehli call **5.5 s** (spaCy name model ek baar load hota hai), uske baad **~37 ms**.
  - **AI labelling (sharing on):** LLM ne 200 texts label kiye, "human" ne 5 sahi kiye → agreement 97.5%; model ne baaki 377 rows label ki; `text_labeled` mein `label_source`.
  - **Topics:** 3-15 ka scan, silhouette 0.22 → 0.46; LLM ne naam aur chhoti summaries diye (sirf sharing on pe). k = 8 chuna to word-based naam aaye (AI naam sirf suggested k ke liye).
- **Live check ne pakde bugs (sab fix + test):**
  - **Topic count badla, naam nahi bheje → 400.** API purane k ke naam laga deti thi. Ab doosra k aur naam nahi = us k ke word-based naam. Test fix ke bina fail hota hai (check kiya).
  - **Saaf version pe dobara cleaning se mask tags gayab.** "Remove HTML" ne `<email>` / `<person>` ko HTML tag samajh liya. Ab apne 4 tags kabhi nahi hatte (test: do baar clean = ek baar clean).
  - **Explanation mein "the", "of", "tra".** Model character tukde aur filler words bhi use karta hai (ye theek hai), lekin insaan ko sirf poore, matlab wale words dikhte hain. Model nahi badla, sirf dikhana (test).
  - **Best model embeddings ho to "words" card gayab.** Ab sabse upar wala word-based model ke words dikhte hain, naam aur rank ke saath.
  - UI: stepper branch wale steps (labelling / topics / training) pe atak jaata tha; topics ke "Models" card pe "20% holdout" likha tha jabki topics ka test split hota hi nahi; sharing message mein "Settings → Workspace" tha jo page hai hi nahi.
- **Design se badlaav / seekh:**
  - Account tickets bahut kam bache (32), kyunki unke templates mein order number nahi tha, isliye zyada duplicates the. Ye bug nahi, data ki sachchai hai; isi liye result page pe "rows per label" dikhate hain.
  - spaCy ka chhota model har naam nahi pakadta (ek jagah "Priya Sharma" NORP bana). UI aur report dono "best effort" bolte hain.
  - Run "Latest" version pe chalta hai; pichhle run ka saaf version bhi latest ho sakta hai. Pichhle runs ke output columns (`predicted_label`, `topic`, ...) features nahi bante.


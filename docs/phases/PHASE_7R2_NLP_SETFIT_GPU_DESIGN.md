# Phase 7R2: NLP fine-tuning (SetFit) on Kaggle GPU — Design

Status: design, approval baaki (20 Dec 2026).
Pichhle phases: [PHASE_7C_NLP_DESIGN.md](PHASE_7C_NLP_DESIGN.md) (SetFit CPU pe), [PHASE_7R_REMOTE_GPU_DESIGN.md](PHASE_7R_REMOTE_GPU_DESIGN.md) (Kaggle runner, graph GNN).

User ke faisle (20 Dec 2026):
- Score imaandaar: **har fold Kaggle pe** fine-tune hoga, classifier aur saare score server pe banenge.
- MiniLM **Kaggle pe Hugging Face se download** hoga (pinned commit), hamare server se upload nahi.
- Kaggle option **hamesha** milega (consent ke saath). CPU pe lamba lage to agent Kaggle suggest karega. Kaggle pe limit **100k rows** (CPU pe 20k hi).

## 1. Goal

"Fine-tuned MiniLM (SetFit)" CPU pe dheema hai: 3k rows pe kuch minute, 20k pe bahut lamba. Kaggle ka T4 GPU yahi kaam ~10-20 guna tez karta hai. User training approval pe SetFit ke saath **CPU / Kaggle GPU** chunega. Baaki sab waisa hi rahega jaisa CPU pe hai: wahi folds, wahi leaderboard, wahi holdout score, wahi saved model, wahi `/predict`.

**Is phase mein nahi:** Kaggle pe doosre NLP models (TF-IDF aur embeddings CPU pe hi tez hain), regression ke liye SetFit (SetFit sirf classification hai), Kaggle pe hyperparameter tuning, aur Vision (7e).

## 2. Flow

```
training approval: nlp_setfit -> where = kaggle, consent tick
        |
server: training split (masked texts) + integer labels + 3 folds + pairs per fold
        |  (holdout ke texts aur labels kabhi upload nahi hote)
        v
Kaggle run (ek hi run, T4):
   MiniLM download (pinned commit)
   fold 1..3: copy -> fine-tune on that fold's pairs -> saare training texts encode -> emb_k.npy
   final: poore training split pe fine-tune -> model.safetensors
        |
server: download -> check (names, shapes, sizes; no pickle)
   CV: har fold pe classifier yahan train, fold-val pe score  -> leaderboard CV score
   final: local MiniLM copy + downloaded weights -> holdout pe yahan score -> saved model
```

## 3. Faisle

| # | Faisla | Kyun |
|---|---|---|
| N1 | **Pairs server banata hai**, Kaggle sirf unhe use karta hai. | Contrastive pairs ka random selection server ke code se hota hai, to CPU aur Kaggle pe bilkul same pairs. Kaggle script mein hamari koi logic copy nahi hoti. |
| N2 | **Folds server banata hai** (wahi `StratifiedKFold` jo baaki models use karte hain). | Leaderboard mein saare models ka CV score same folds pe, seedha mukabla. |
| N3 | Kaggle se har fold ke **embeddings** (float16, `.npy`) aate hain, model nahi. | Fold models ki zaroorat sirf score ke liye hai. Classifier (LogReg + extra columns) server pe train hota hai, isliye extra numeric/category columns kabhi Kaggle nahi jaate. |
| N4 | Final model ke **sirf weights** (`model.safetensors`) aate hain. Server unhe apni pinned local MiniLM copy mein load karta hai (strict: har naam aur shape match). | Bina pickle ke load (safetensors). Architecture hamari copy ka hota hai, Kaggle ka nahi. Holdout texts server pe hi encode hote hain. |
| N5 | Kaggle notebook `enable_internet=True` (sirf is run ke liye), aur `from_pretrained(repo, revision=<pinned commit>)`. | User ka faisla. Pinned commit se wahi weights jo server pe hain. Graph runs mein internet band hi rahega. |
| N6 | Kaggle ko upload: masked, joined training texts, integer labels (class ke naam nahi), folds, pairs, settings. Nahi: holdout, class names, extra columns, dataset/column names. | Kam se kam data bahar. Texts preparation mein pehle hi mask hain (email, phone, link, naam). |
| N7 | Graph ka `where` / `remote_consent` validation ek shared jagah (`agents/remote_plan.py`) mein, aur NLP gate bhi wahi use kare. | Ek hi rule, do jagah copy nahi. Kaggle sirf `nlp_setfit` ke liye allowed. |
| N8 | Suggestion: Kaggle connected + workspace Remote GPU on + CPU ka andaza 180 s se zyada ho to agent Kaggle suggest kare. Kaggle chuna ho to row limit 100k. | User ka faisla. |
| N9 | Output limit `remote_max_output_mb` 200 se 512. | 100k rows × 384 × 2 byte × 3 folds ≈ 230 MB + weights 90 MB. |
| N10 | Live status, Stop, crash ke baad resume, cleanup aur "Kaggle said" errors: sab 7R ke runner se, bina badlaav ke. | Runner generic hai. |

## 4. Code

- `services/remote_gpu/templates/nlp_setfit.py`: fixed script, never generated. Sirf `torch` + `transformers` (Kaggle pe pehle se hain). Mean pooling + cosine MSE loss, CPU wale `SetFitText` jaisa hi. Time limit ka dhyan: har fold ke baad check, aur time khatam ho to jitna hua utna likhe, log mein bataye.
- `ml/nlp/remote.py`: package banana (texts, labels, folds, pairs, config), weights/embeddings check karna, fold CV server pe, final model banana.
- `agents/nlp/training.py`: `where` = kaggle ho to SetFit remote se, baaki models pehle ki tarah CPU pe.
- `agents/nlp/training.py` (evaluation): remote SetFit ka final model downloaded weights se banta hai, dobara fine-tune nahi hota (graph ke `trained_gnn` jaisa).
- `agents/nlp/gates.py` + `model_selection.py`: `where`, `remote_consent`, suggestion, 100k limit.
- Frontend: NLP training approval mein graph wala "Where" chooser aur consent (component reuse). Leaderboard ka live GPU status pehle se kaam karega.

## 5. Windows risks

| Risk | Hal |
|---|---|
| 260-char paths | 7R wale chhote folders (`rt/<id>`, `u`, `o`) hi. |
| 300+ MB download | Kaggle library resumable download karti hai; size limit 512 MB; beech mein Stop pe saaf exit. |
| float16 `.npy` load | `np.load(allow_pickle=False)`, shape `(n_train, 384)` check. |
| safetensors load | `safetensors.torch.load_file` (pickle nahi), phir `load_state_dict(strict=True)`. |
| Local MiniLM nahi hai | Kaggle option tab bhi refuse, kyunki holdout encode karne ke liye server pe model chahiye. Message: `python -m scripts.download_models`. |

## 6. Tests (fake Kaggle, network nahi)

- Package mein holdout ka ek bhi text ya label nahi; class names nahi; extra columns nahi.
- Pairs aur folds CPU wale code se bilkul same.
- Fake Kaggle template ko sach mein chalata hai. Internet ki jagah `MLE_MODEL_DIR` local pinned MiniLM deta hai. MiniLM install na ho to test skip (7c jaisa).
- CV score server pe banta hai: embeddings pe score server ka khud ka nikala hua ho.
- Galat weights refuse: ek naam kam, shape galat, NaN. Embeddings ki shape galat ho to bhi refuse.
- Gate: Kaggle sirf `nlp_setfit` ke liye; consent ke bina 400; Remote GPU off ho to 400; Kaggle pe 100k tak, CPU pe 20k.
- Evaluation mein remote model dobara fine-tune nahi hota.

## 7. Implementation order

1. Shared `where` validation (graph se nikaal ke), graph tests phir bhi pass.
2. `ml/nlp/remote.py`: package + check + fold CV + final model.
3. Template `nlp_setfit.py` + fake se end-to-end.
4. NLP training aur evaluation mein jodna.
5. Gate, suggestion, limits.
6. Frontend chooser.
7. Notes + PDF + journey.

## 8. Done kab

- Saare tests pass, CPU wala SetFit pehle jaisa.
- Asli Kaggle T4 run user ke account pe: SetFit ka CV score, holdout score aur saved model, aur `/predict` kaam kare.

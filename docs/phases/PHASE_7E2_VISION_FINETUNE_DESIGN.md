# Phase 7e2: Image models ki fine-tuning Kaggle GPU pe — Design

Status: implemented (25 Dec 2026). Asli T4 run user ke account pe baaki.
Pichhle phases: [PHASE_7E_VISION_DESIGN.md](PHASE_7E_VISION_DESIGN.md) (frozen DINOv2 / ResNet CPU pe), [PHASE_7R2_NLP_SETFIT_GPU_DESIGN.md](PHASE_7R2_NLP_SETFIT_GPU_DESIGN.md) (SetFit Kaggle pe, yahi pattern), [PHASE_7H_HYPERPARAMETERS_DESIGN.md](PHASE_7H_HYPERPARAMETERS_DESIGN.md).

User ke faisle (25 Dec 2026):
- **Dono models** fine-tune ho sakte hain: "Fine-tuned DINOv2-small" aur "Fine-tuned ResNet-18". User training approval pe chunega. Frozen models CPU pe saath-saath chalte rahenge.
- Images Kaggle ko **chhoti karke** jaayengi: chhota side 256 px, JPEG quality 95, naam sirf number, koi EXIF/GPS nahi, labels sirf number.
- **Poora model + augmentation**: naya class layer, poora network chhoti learning rate se, random crop + flip, mixed precision.

## 1. Goal

7e mein model ki "aankh" (backbone) jaisi ki taisi rehti hai aur sirf upar ka classifier seekhta hai. Fine-tuning mein poora backbone aapki images pe thoda aur seekhta hai. Isse aksar accuracy kaafi badhti hai, khaas kar jab images aam photos se alag hon (jaise X-ray, patte ki bimari, factory parts). CPU pe ye ghante leta hai, isliye sirf user ke apne Kaggle GPU (T4) pe hoga.

Baaki sab waisa hi rahega: wahi folds (near-copy groups ke saath), wahi leaderboard, hidden test ka score server pe, wahi saved model aur wahi `/predict-image`.

**Is phase mein nahi:** CPU pe fine-tuning, object detection, segmentation, Kaggle pe hyperparameter tuning (sirf user ki fixed values), test-time augmentation, aur bina labels wale (explore) data pe fine-tuning.

## 2. Flow

```
training approval: vision_dinov2_small_finetuned / vision_resnet18_finetuned -> where = kaggle, consent tick
        |
server: sirf TRAINING images (256 px JPEG, number naam) + integer labels + wahi 3 folds (group-wise)
        |  (hidden test images kabhi upload nahi hoti)
        v
Kaggle run (ek model = ek run, T4):
   backbone download (Hugging Face, pinned commit)
   fold 1..3: copy + naya class layer -> fold-train images pe fine-tune (augmentation)
              -> saari training images ke embeddings (bina augmentation) -> emb_k.npy
   final: saari training images pe fine-tune -> model.safetensors (sirf backbone, class layer nahi)
        |
server: download -> check (naam, shape, NaN; pickle nahi)
   CV: fold k ke embeddings pe classifier (LogReg) yahan train, fold-val pe score -> leaderboard
   final: local backbone + downloaded weights -> train + hidden test images yahan embed
          -> classifier train -> hidden test score -> saved model (weights bundle ke saath)
```

## 3. Faisle

| # | Faisla | Kyun |
|---|---|---|
| V1 | Do naye candidates: `vision_dinov2_small_finetuned`, `vision_resnet18_finetuned` (representation `finetuned`, classifier LogReg). **Sirf Kaggle pe**; CPU chuna to gate saaf reason ke saath roke ("needs a GPU"). | User ka faisla. CPU pe ghante lagte. |
| V2 | **Folds server banata hai**: wahi `StratifiedGroupKFold` jo frozen models use karte hain (near-copy groups ke saath). Kaggle ko sirf har fold ki train indices. | Leaderboard mein seedha mukabla, aur milti-julti images train/val dono taraf nahi. |
| V3 | Kaggle se har fold ke **embeddings** aate hain (float16 `.npy`, shape `(n_train, dim)`), fold models nahi. Kaggle ka class layer aur uska koi bhi score kabhi use nahi hota. | Score sirf server ka. Kaggle pe jo "accuracy" print ho uspe bharosa nahi karna padta. |
| V4 | Final ke **sirf backbone weights** (`model.safetensors`). Server apni pinned local copy (7e wali) mein strict load karta hai: har naam, shape, finite. Class layer nahi aata; server pe LogReg train hota hai. | Pickle nahi. Architecture hamari copy ka. Hidden test images server pe hi embed hoti hain. |
| V5 | Upload: training images Pillow se khol ke (7e ki `open_rgb`: EXIF rotate, RGB), chhota side 256 px (bada ho tabhi), JPEG q95 dobara likhi (isse EXIF/GPS hat jaata hai), naam `00001.jpg`. `labels.npy` (integer), `folds.npz`, `config.json`. **Nahi:** hidden test, class ke naam, asli file names, manifest. | User ka faisla. Model 224 px dekhta hai, to 256 kaafi hai; upload ~10-30 guna chhota. |
| V6 | Preprocessing (resize, centre crop, mean/std) **server ke `preprocessor_config.json` se** config mein jaati hai, Kaggle script wahi numbers use karti hai. Augmentation sirf training mein: random resized crop (scale 0.6-1.0) + horizontal flip. Embeddings bina augmentation, server jaisa centre crop. | Server aur Kaggle ki embeddings ek jaise tareeke se bane. Flip kuch data (jaise text wali images) mein galat ho sakta hai, isliye hyperparameter `flip` (default on). |
| V7 | Training: AdamW, backbone lr chhoti (default 3e-5), class layer 10× lr, cosine schedule + 1 epoch warmup, label smoothing 0.1, batch 32, mixed precision (fp16, GPU pe hi). Epochs default 8. Time budget har fold aur final mein baanta (SetFit jaisa), time khatam ho to jitna hua utna likhe aur log mein bataye. | Standard aur safe recipe; chhote data pe overfit kam. |
| V8 | Hyperparameters (7H, sirf fixed values, koi range nahi): `lr` (1e-6 .. 1e-3), `epochs` (1 .. 30), `batch` (8 .. 64), `flip` (on/off), aur LogReg ka `m_C`. | Kaggle pe tuning nahi (ek run = GPU quota). |
| V9 | Kaggle notebook `enable_internet=True` (backbone download ke liye, pinned revision), jaisa SetFit mein. | Pichhla faisla (7R2 N5) yahan bhi. |
| V10 | Dono fine-tuned models chune hon to **do alag Kaggle runs**, ek ke baad ek (ek saath nahi). Frozen models CPU pe saath-saath. | Kaggle free account pe ek waqt mein GPU sessions limited hain; ek run fail ho to doosra phir bhi chale. |
| V11 | Suggest: Kaggle connected + workspace Remote GPU on ho to agent dono fine-tuned models suggest kare jab ≥ 100 training images hon. Limit: Kaggle pe 20k images (upload limit jaisa). Local backbone na ho to refuse (`python -m scripts.download_models`). | Bahut kam images pe fine-tuning ka fayda kam, overfit zyada. |
| V12 | Saved model: fine-tuned backbone ke weights **bundle ke andar** (safetensors bytes) + unka sha256. Load se pehle sha256 aur base backbone ki revision check; mismatch = 409 (7e wala `require`). | Registry sirf `.joblib` copy karta hai, to bagal wali file kho jaati. Registry ka sha256 poore bundle ko cover karta hai. |
| V13 | Live status, Stop, crash ke baad resume, cleanup, "Kaggle said" errors: 7R ka runner, bina badlaav. `where` / `remote_consent` validation: `agents/remote_plan.py` (shared), `REMOTE_GATES` mein `vision_training_plan`. | Ek hi rule, teen agents. |

## 4. Code

- `services/remote_gpu/templates/vision_finetune.py`: fixed script, kabhi generate nahi hota. Sirf `torch`, `transformers`, `safetensors`, `Pillow`, `numpy` (Kaggle pe pehle se). torchvision nahi; augmentation apne chhote Pillow/numpy code se.
- `ml/vision/remote.py`: package (images resize + JPEG, labels, folds, config), wapas aane pe check (embeddings, weights), fold CV server pe (`LookupImage`: sha256 → fold embedding), final model.
- `ml/vision/features.py`: `ImageEmbedding` mein optional `weights` + `sha256` (fine-tuned backbone). Cache key mein weights ka sha256 bhi, taaki frozen aur fine-tuned embeddings kabhi mix na hon.
- `ml/vision/models.py`: do naye algorithms + spaces.
- `ml/vision/bundle.py`: weights bundle ke andar (bytes), sha256 check.
- `agents/vision/training.py`: `where = kaggle` wale models background thread mein (ek ke baad ek), frozen models CPU pe saath mein. Evaluation mein remote model dobara fine-tune nahi hota.
- `agents/vision/gates.py` + `model_selection.py`: remote payload, `where`, consent, suggestion, limits.
- `ml/hyperparams.py`: fine-tuned models ke specs.
- Frontend: vision training editor mein shared `remoteChoice` (graph/NLP wala) component. Leaderboard ka live GPU status pehle se chalega.

## 5. Windows risks

| Risk | Hal |
|---|---|
| 260-char paths | Chhote folders: `gpu/vft_<n>/u`, `o`. |
| 20k images resize + JPEG | Ek-ek karke (memory kam), progress events, Stop check har 256 images pe. |
| Upload size | 20k × ~25 KB ≈ 500 MB tak. Gate pe andaza dikhe. Kaggle library chunked upload karti hai. |
| safetensors file lock | `load_file` (memory mein padh ke), file baad mein copy; mmap ka koi handle khula nahi. |
| `.npy` load | `np.load(allow_pickle=False)`, shape + finite check. |
| CPU pe hidden test embed (fine-tuned) | Frozen jaisa hi time (minute); cache sha256 + weights hash se. |

## 6. Tests (fake Kaggle, network nahi)

- Package mein hidden test ki ek bhi image nahi; class names nahi; asli file names nahi; JPEG mein EXIF nahi; chhota side ≤ 256.
- Folds frozen models wale hi (group-wise).
- Fake Kaggle template ko sach mein chalata hai, 7e ke chhote random backbones (`MLE_MODEL_DIR`) ke saath.
- CV score server ka khud ka (Kaggle ka class layer kabhi use nahi).
- Galat weights refuse: key kam, shape galat, NaN. Embeddings ki shape galat ho to refuse.
- Gate: fine-tuned model CPU pe 400; consent ke bina 400; Remote GPU off 400; frozen model Kaggle pe 400.
- Evaluation mein dobara fine-tune nahi; bundle ka sha256 badla to predict 409.
- Frozen aur fine-tuned embeddings ka cache alag.

## 7. Implementation order

1. `ImageEmbedding` weights support + cache key; frozen tests pehle jaise pass.
2. `ml/vision/remote.py`: package + checks + fold CV + final.
3. Template `vision_finetune.py` + fake Kaggle se end-to-end.
4. Vision training + evaluation mein jodna (thread, ek ke baad ek).
5. Gate, suggestion, hyperparameters, limits.
6. Frontend chooser.
7. Notes + PDF + journey.

## 8. Done kab

- Saare tests pass, frozen models pehle jaise.
- Asli Kaggle T4 run user ke account pe: fine-tuned model ka CV score, hidden test score, saved model, aur `/predict-image` kaam kare.

# Phase 7e Design: Computer Vision (Images) Lead Agent

> Status: implemented (25 Dec 2026)
> Branch: `phase-7-specialist-agents` (7R2 commit `cad134a` ke upar)
> Phase 7 order: Time-Series ✅ → Anomaly ✅ → NLP ✅ → Graph ✅ → **Vision**.

## 1. Goal

Abhi platform sirf CSV leta hai, aur router image data ko "unsupported" pe rok deta hai. Phase 7e images ke liye ek alag **Vision Lead Agent** (LangGraph subgraph) banata hai. Yeh **pehle se trained (pretrained) models** use karta hai: model ki "aankh" (features) jaisi ki taisi rehti hai, aur uske upar ek chhota classifier aapke labels pe CPU pe minute mein seekhta hai.

Agent do sawaalon ka jawab deta hai:
1. **Label ho** (ZIP mein har class ka folder: `cats/1.jpg`, `dogs/2.jpg`): "nayi image kis class ki hai?" Yeh image classification hai.
2. **Label na ho** (ZIP mein sirf images): "in images mein kaun se groups hain, kaun si images duplicate hain, kaun si ajeeb hain?" Isme clusters, duplicates aur outliers milte hain.

User ke faisle (25 Dec 2026):
1. **Label + bina label dono.** Bina label pe koi accuracy nahi, sirf maapi hui quality (silhouette).
2. **Models: DINOv2-small + ResNet-18**, frozen features, upar Logistic Regression aur LightGBM. Sab CPU pe.
3. **Fine-tuning abhi nahi.** Agla chhota phase 7e2 hoga: Kaggle GPU pe fine-tuning, 7R runner se, SetFit jaisa (har fold Kaggle pe, score server pe).
4. **ZIP seema: 500 MB, 20k images, har image max 25 megapixel.**
5. Upload format pehle tay hua tha: **ZIP, har class ka folder** (19 Dec 2026).

## 2. Pretrained models (pinned, offline)

| Key | Repo (Hugging Face) | Revision (commit) | License | Size | Feature |
|---|---|---|---|---|---|
| `dinov2_small` | `facebook/dinov2-small` | `ed25f3a31f01632728cabb09d1542f84ab7b0056` | Apache-2.0 | 88 MB | 384 (CLS token) |
| `resnet18` | `microsoft/resnet-18` | `65a5785d9156231087c481e0c7dd33a5ff6f7e3e` | Apache-2.0 | 47 MB | 512 (pooled) |

- Download sirf `config.json`, `preprocessor_config.json`, `model.safetensors`. Pickle wali `pytorch_model.bin` kabhi nahi.
- NLP wala `scripts/download_models.py` hi badhega (`--vision`). Manifest mein har file ka sha256. Runtime pe kuch download nahi hota; model na mile to agent saaf bata deta hai ki setup script chalao.
- **torchvision nahi.** Windows pe sabse naya torchvision (0.29.2) torch 2.14 ke liye bana hai, hamara torch 2.16 hai; compiled ops toot sakte hain. Models `transformers` se load honge (pehle se installed). Preprocessing (resize, center crop, normalize) hum Pillow + numpy se khud karenge, `preprocessor_config.json` ki values se. Koi nayi heavy library nahi.

## 3. Upload: ZIP ko safe tarike se kholna

Naya allowed extension `.zip`. Upload ke baad server:
1. **Original ZIP jaisa ka taisa** rakhta hai (`original.zip`): original data kabhi nahi badalta.
2. Har entry check:
   - path tricks mana: `../`, absolute path, drive letter (`C:`), `\\` UNC, symlinks;
   - sirf `.jpg .jpeg .png .bmp .webp .gif .tif .tiff`; baaki files (jaise `__MACOSX/`, `Thumbs.db`, `.DS_Store`) chupchaap skip, aur count report mein;
   - **zip bomb**: kul unzipped size ki seema (2 GB) aur har file ka compression ratio (100x se zyada mana); entries ki ginti max 20k images;
   - Pillow ka **decompression bomb** guard (`MAX_IMAGE_PIXELS` = 25 MP); `verify()` + asli decode; tooti image "broken" mark, upload fail nahi.
3. Images **naye naam** se save hoti hain (`images/000123.jpg`). Windows ke reserved naam (`CON`, `PRN`, `AUX`, `NUL`, `COM1`), 260-char path, case-insensitive takraav (`Cat.jpg` vs `cat.jpg`) aur Unicode naam ka koi masla nahi aata. Asli naam manifest mein rehta hai.
4. **Dataset version v1 = ek manifest table (Parquet)**, ek row har image:

| column | matlab |
|---|---|
| `image` | storage ke andar relative path (`images/000123.jpg`) |
| `label` | class folder ka naam (ya khaali, agar folders nahi) |
| `original_name` | ZIP ke andar ka asli path |
| `width`, `height`, `mode`, `format`, `bytes` | image ki jaankari |
| `sha256` | exact duplicate pakadne ke liye |
| `broken` | decode nahi hui (reason ke saath `broken_reason`) |

Iska fayda: EDA, profile, versions, compare, delete, saare purane sections bina badlaav ke chal jaate hain (class balance, image sizes, broken count dikhenge). Router `image` column ke paths dekh ke khud `image` modality chunta hai (pehle se `IMAGE_PATTERN` hai).

**Images dikhana:** naya endpoint `GET /datasets/{id}/versions/{v}/images/{n}/thumbnail`. Tenant check, sirf us version ke `images/` folder ki file, aur image ko **dobara encode karke** chhota JPEG/PNG bhejta hai (asli file kabhi seedhe serve nahi hoti, taaki chhupa script/HTML na chale). Cache header private.

## 4. Flow (subgraph)

```
modality_router ── image ──► vision_lead
  vision_profiler     → classes, counts, broken, sizes, exact + near duplicates (labels ke beech bhi)
  ⏸ vision_review     → task (classify / explore), kaunsi classes rakhni, chhoti classes (<5 images) ka kya
  vision_preparation  → broken + exact duplicate hatao, naya dataset version (manifest), original same
  vision_features     → chune hue models se embeddings, cache (version + model + revision ke hisaab se)
  ── classify ──► ⏸ vision_training_plan → models (Auto/Manual hyperparams 7H se), metric, budget
                  vision_training   → CV (StratifiedGroupKFold, group = duplicate group) + Optuna
                  vision_evaluation → hidden 20% pe score, confusion matrix, galat pehchani images
                  ⏸ final approval  → registry (shared)
  ── explore ───► ⏸ vision_clusters_plan → k (agent suggest, silhouette se), outlier share
                  vision_explore    → clusters + har cluster ki 6 representative images, duplicates, outliers
```

## 5. Leakage aur imaandaari

- **Same image do classes mein** (ya train aur test dono mein) = leakage. Profiler sha256 se exact duplicates, aur embedding cosine ≥ 0.98 se near-duplicates dhoondhta hai. Review gate pe dikhata hai; preparation exact duplicates hatata hai. Near-duplicates ek hi **group** mein jaate hain, aur split **group ke hisaab se** hota hai, taaki ek tasveer ki do copies train aur test mein na batein.
- Hidden test 20% (stratified + group), sirf evaluation pe khulta hai.
- Baseline: majority class. Har model ko usse behtar hona chahiye, warna report mein saaf likha aata hai.
- Koi fake progress nahi: features banate waqt asli ginti ("1,200 / 5,000 images") events mein.

## 6. Results aur predict

- Leaderboard: CV mean ± std, hidden test score, "Set by" (7H).
- Confusion matrix, per-class precision/recall, aur **galat pehchani images** (thumbnail + sahi/predicted label + confidence).
- Explore: har cluster ki representative images, duplicate pairs, sabse ajeeb images.
- Registry bundle: pretrained key + revision + sha256, aur classifier (joblib). Bundle mein model weights copy nahi hote; server ka pinned model hi use hota hai, aur sha256 match karna zaroori.
- **Predict:** `POST /models/{id}/predict-image` (multipart, max 10 images, har ek max 10 MB, wahi Pillow guards). Output class + probabilities.

## 7. Windows risks

| Risk | Upaay |
|---|---|
| torchvision / torch version mismatch | torchvision nahi; `transformers` + apni preprocessing |
| Zip slip, reserved naam (`CON`), 260-char path, case takraav | har entry check, images naye chhote naam se save |
| Zip bomb / decompression bomb | unzipped size + ratio limit, Pillow `MAX_IMAGE_PIXELS` |
| DataLoader `num_workers>0` Windows pe spawn, slow aur crash | koi DataLoader nahi; seedha batches, job thread mein |
| Torch threads + doosri libraries | `torch.set_num_threads(AML_WORKER_CPUS)`, 7R2 jaisa lock |
| Image mode: CMYK, RGBA, palette, 16-bit, grayscale | sab `RGB` mein convert; EXIF rotation theek (`ImageOps.exif_transpose`) |
| Animated GIF / multi-page TIFF | sirf pehla frame |
| File locks (Windows file khuli ho to delete nahi hoti) | har image `with Image.open(...)` mein, turant band |
| Bada ZIP RAM mein | stream se disk pe, `zipfile` se ek-ek entry |

## 8. Kya nahi (baad mein)

- Fine-tuning (7e2, Kaggle GPU).
- Object detection, segmentation, OCR.
- CLIP zero-shot (user ne abhi mana kiya).
- Images LLM ko bhejna: kabhi nahi is phase mein.

## 9. Implementation order

| # | Kaam | Test |
|---|---|---|
| V1 | `ml/vision/pretrained.py` (2 models, pinned) + download script `--vision` | manifest + sha check |
| V2 | `services/image_zip.py`: safe extraction + manifest; upload `.zip` | zip slip, bomb, reserved naam, broken image, `__MACOSX` |
| V3 | Thumbnail endpoint (re-encode, tenant check) | doosre tenant ko 404, path trick mana |
| V4 | `ml/vision/features.py`: preprocessing + batch embeddings + cache | chhota random ViT/ResNet (offline) |
| V5 | Profiler (duplicates, near-dup groups) + review gate | duplicate do classes mein pakda |
| V6 | Preparation (naya version) + training gate (7H hyperparams) | original same rehta hai |
| V7 | Training (group CV, Optuna) + evaluation (confusion, galat images) | leakage test: duplicates split nahi hote |
| V8 | Explore (clusters, outliers, duplicates) + clusters gate | |
| V9 | Registry bundle + `predict-image` | sha mismatch pe mana |
| V10 | Frontend: upload ZIP, image gallery cards, vision gates, results | build + ek nazar |
| V11 | Sample ZIP (synthetic shapes), notes + PDF + journey | |

## 10. Done kab

- Class-folder ZIP upload → classification → leaderboard → registry → predict-image, asli scores ke saath.
- Bina label wala ZIP → clusters + duplicates + outliers.
- Saare naye tests + poora suite pass; frontend build pass.
- Galat ZIP (zip slip, bomb, sirf non-images) saaf error ke saath ruke.

# Phase 7e3: Image dataset preprocessing (Kaggle-style ZIPs) — Design

Status: implemented (25 Dec 2026).
Pichhle phases: [PHASE_7E_VISION_DESIGN.md](PHASE_7E_VISION_DESIGN.md), [PHASE_7E2_VISION_FINETUNE_DESIGN.md](PHASE_7E2_VISION_FINETUNE_DESIGN.md).

User ke faisle (25 Dec 2026):
- Upload pe samjhe jaayenge: **train/val/test folders**, **ZIP ke andar labels CSV**, aur **augmented copies** (default hatana). ZIP ke andar ZIP nahi.
- Dataset ka apna test folder: **option**, default platform ka apna group-wise split.
- Preprocessing: **badi images chhoti karna** (lambi side 1024 px tak), naye approval gate "Image preparation plan" mein.
- Size limit: **image ZIP 2 GB**, CSV 500 MB hi. 20k images ki limit wahi.

## 1. Goal

Kaggle ke image datasets aksar is format mein aate hain: `archive/Dataset/train/<class>/...`, `val/`, `test/`, saath mein CSV files, aur train mein augmented (ghumayi/crop ki hui) copies. Abhi ye galat samjhe jaate hain: classes "train", "val", "test" ban jaati hain, CSV chhod di jaati hai, aur augmented copies se score jhootha bada ho sakta hai. Is phase ke baad aisi ZIP seedha upload hogi aur platform khud sahi classes, splits aur copies pehchaanega.

**Is phase mein nahi:** ZIP ke andar ZIP, class jodna/naam badalna, ajeeb images hatana, class balance (user ne nahi chune), object detection ke labels (boxes).

## 2. Upload pe layout pehchaan (`services/image_zip.py`)

1. **Common upar ke folders hatao**: jab tak saari images ek hi folder ke andar hon (jaise `archive/GroceryMerged/`), wo folder hata do. Abhi sirf ek hatta tha.
2. **Split folders**: agar upar ke folder ke naam `train, training, val, valid, validation, dev, test, testing` mein se hon (case ignore), to woh split hai, aur uske neeche wala folder class. Manifest mein naya column `split` (train / val / test).
3. **Labels CSV**: ZIP ki CSV files (har ek max 20 MB, max 10 files) padhi jaati hain. Rules se:
   - **file column**: jiske values images ke file name (poora path, sirf naam, ya bina extension) se kam se kam 80% match karein;
   - **label column**: `label, class, category, target, species ...` jaise naam pehle, warna 2 se zyada aur images ke aadhe se kam alag values wala column;
   - **split column** (values train/val/test) aur **augmented column** (`is_aug, augmented, aug` jaise naam, 0/1 ya true/false).
   - Kai CSV ek jaise columns ki hon (`train.csv, val.csv, test.csv`) to jod di jaati hain.
   - Folder se class mil gayi ho to wahi rehti hai; CSV sirf split/augmented ke liye. Folder se na mile to class CSV se.
4. **Augmented**: CSV ka column, ya file name mein `aug` / `augmented` ka nishaan (`apple_aug_3.jpg`). Manifest mein column `augmented`.
5. Report mein `layout`: kaunse folders hataye, splits ki ginti, labels kahan se aaye (folders / CSV ka naam + column), augmented ki ginti, kaunsi CSV use hui.

Safety pehle jaisi: CSV bhi ZIP entry ke size, ratio aur path checks se guzarti hai; pandas sirf text padhta hai (koi formula ya code nahi chalta).

## 3. Naya gate: `vision_prepare_plan` (review ke baad, prepare se pehle)

| Field | Default (agent rules) | Validation |
|---|---|---|
| `drop_augmented` | `true` jab augmented images hon | `false` sirf tab jab hidden test dataset ka apna test ho aur test mein koi augmented image na ho; warna 400 ("copies would sit on both sides of the split") |
| `max_side` | `1024` jab koi image 1024 px se lambi ho, warna `null` | `null` ya 256-4096 |
| `test_split` | `"own"` | `"dataset"` sirf classification mein, jab `split = test` wali images hon aur har chuni hui class ki kam se kam 1 image test mein aur 5 train/val mein ho |

Payload: facts (layout, splits, labels ka source, augmented ki ginti + thumbnails, kitni badi images aur kitna MB bachega), aur har option ka reason.

## 4. Preparation (`agents/vision/executor.py`)

- Augmented hatana (chuna ho to), phir pehle jaise broken / copies.
- **Resize**: lambi side `max_side` se zyada ho to Pillow se chhoti (bicubic), EXIF ke hisaab se seedhi, JPEG q95 (transparent ho to PNG). Nayi files run ke folder mein `images/` ke andar; manifest ka `image` naye key pe, `sha256` nayi file ka. Asli images v1 mein jaisi ki taisi. Progress events, Stop har 256 images pe.
- `test_split = dataset`: training mein `split == test` = hidden test, baaki = train. Jo near-copy group test aur train dono mein ho, uski train wali images hata di jaati hain (test kabhi nahi badalta), ginti report mein.

## 5. Size limits

- `image_zip_max_upload_mb = 2048` (CSV ke liye `max_upload_mb = 500` wahi). Upload streaming hai.
- `image_zip_max_unzipped_mb` 2048 → 3072 (JPEG lagbhag utna hi unzip hota hai jitna pack).

## 6. Windows risks

| Risk | Hal |
|---|---|
| 2 GB upload + 20k images extraction ek request mein | Streaming save; extraction ek-ek image; request lamba (kuch minute) ho sakta hai, UI pe "Uploading and checking images" dikhe. |
| Lambe paths (resized images) | Run folder + `images/000123.jpg` (chhota naam). |
| CSV encoding | `utf-8-sig`, phir `latin-1`; pandas `dtype=str`. |
| Thumbnails resized images ke | `image_path` check ab dataset folder ke andar `images/` ya `workflows/<id>/images/` dono maanta hai. |

## 7. Tests

- `archive/Data/train/<c>/`, `val/`, `test/` → sahi classes, `split` column.
- Ek folder + `labels.csv` (file name ke kai roop) → classes CSV se; `train.csv + test.csv` jodna.
- `is_aug` column aur file name `_aug_` → `augmented`.
- Gate: augmented rakhna + apna split = 400; dataset ka test bina test images = 400; max_side range.
- Resize: badi image chhoti, v1 jaisi ki taisi, thumbnails chalein.
- `test_split = dataset`: test wahi images, train-test copies train se hatin.
- 2 GB ZIP limit CSV pe lagu nahi.

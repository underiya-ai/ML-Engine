# Phase 10: Local runner + Kaggle CPU (tabular, phir time series)

## Problem
Server (aapka laptop) pe har org ki training CPU khaati hai. Bhaari kaam asal mein Optuna ka search hai (trials x folds). Ise user ke apne computer pe, ya uske Kaggle account pe chalana hai, bina score ki imaandaari ya server ki safety khoye.

## Faisle (user ne chune)
- **Wapas sirf settings aati hain:** runner har model ke liye Optuna ke raw choices (jaise `num_leaves: 31`) aur CV score bhejta hai. Koi model file (pickle) wapas nahi aati, kyunki pickle kholna = uska code chalana.
- Server har choice ko allowed range se check karta hai (`ReplayTrial`). Phir wahi search space dobara chala ke params khud banata hai, isliye anjaan parameter andar nahi aa sakta.
- Final fit aur hidden test ka score hamesha server pe hota hai (pehle jaisa evaluation step). Leaderboard pe CV ke saath likha aata hai "CV on your computer" / "CV on Kaggle".
- **Scope:** pehle tabular, phir time series. NLP, image aur graph ke liye Kaggle GPU pehle se hai.
- **Runner:** app se ZIP download hota hai, jisme hain:
  - chhota Python program
  - wahi ML code jo server use karta hai (`app/ml/...`)
  - server ke versions pe pinned requirements
  - `setup.ps1`
- **Runner token:** app mein runner token banta hai (sirf ek baar dikhta hai, server pe sirf hash). User use apne terminal mein paste karta hai, aur wo laptop pe Windows DPAPI se encrypted save hota hai.
- **Runner ka connection:** runner HTTPS pe server se kaam maangta hai, isliye laptop pe koi port nahi khulta.
- **Kaggle CPU:** usi search code se. Upload mein code + training split jaata hai, aur run GPU ke bina hota hai (GPU quota bachta hai).

## Data ka rasta
1. Training approval pe har model ke liye "Run on" choose hota hai: Server / My computer / Kaggle CPU.
2. Training node har remote target ka ek task banata hai. Task mein jaata hai:
   - `spec.json`: columns, approved cleaning/scaling plans, metric, folds, budget, user ke hyperparameters, seed
   - `train.parquet`: sirf training split, hidden test kabhi nahi
3. My computer: `runner_tasks` table. Approver ke apne runners hi task utha sakte hain, kisi aur ke nahi.
4. Kaggle: purana `remote_gpu.runner`, `gpu=False` ke saath.
5. Server pe CPU wale models usi waqt chalte rehte hain. Remote results aate hi validate hote hain, phir `model_candidates` mein jaate hain (live leaderboard).
6. Evaluation step pehle jaisa: server pe final fit, hidden test score, model file.

## Security
- Runner token: random, sirf SHA-256 hash save, revoke ho sakta hai. Runner ka user org ka member aur approved hona chahiye.
- Runner sirf apne user ke task dekhta hai. Data download sirf usi runner ke liye, jisne task claim kiya.
- Runner `http://` sirf localhost/127.0.0.1 pe maanta hai, baaki sirf `https://` (certificate check urllib ka default).
- Wapas aaye numbers check hote hain: score finite, trials aur seconds seemit, params `ReplayTrial` se. Galat result = us model ka "failed", server crash nahi.
- Stop: user Stop dabaye to task pe `cancel_requested`. Runner har progress call pe ye padhta hai.

## Windows ke khatre
- Runner ke ZIP mein lambe path nahi; venv `%LOCALAPPDATA%\MLEngineRunner` mein.
- DPAPI: token sirf usi Windows user ke liye padhne layak hai.
- Laptop so jaaye to task ki heartbeat ruk jaati hai. 2 minute baad task dobara queue mein jaata hai (koi aur runner ya wahi runner baad mein utha le). Task kabhi atka nahi rehta: budget + 30 minute pe fail.

## Phase 10b: time series
- Spec mein `"agent": "timeseries"`, model context (frequency, season, calendar, trend, seed, length, horizon) aur plan (models, metric, backtest windows, budget, hyperparams).
- `train.parquet` mein sirf holdout se pehle ki series (`__time__`, `__target__`). Holdout ke aakhri `horizon` points kabhi bahar nahi jaate.
- Runner aur Kaggle wahi `TsTrainer` chalate hain (`search.run` spec dekh ke chunta hai). Wapas raw Optuna choices; server unhe model context ke saath replay karta hai.
- Bahar sirf tune hone wale models ja sakte hain (Naive / Seasonal Naive mein search hi nahi). Prophet server pe hi, kyunki runner use install nahi karta.
- Evaluation pehle jaisa server pe: backtest errors se intervals, holdout score, poori series pe final fit.
- Windows: away folders `storage/away/<workflow>/` mein, taaki Kaggle upload ka gehra code folder 260 akshar se na badhe. Kaggle run ke baad upload copy hata di jaati hai.

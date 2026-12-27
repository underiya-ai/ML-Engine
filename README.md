<p align="center">
  <img src="frontend/public/favicon.svg" width="72" alt="ML Engine logo" />
</p>

<h1 align="center">ML Engine</h1>
<p align="center"><b>Data in, models out.</b><br/>
Upload a dataset. AI agents plan every step. You approve. The platform trains, tests and serves the model.</p>

<p align="center">
  Python 3.12 · FastAPI · LangGraph · React · PostgreSQL · Windows (no Docker)
</p>

---

## About the platform

ML Engine is a machine-learning platform for teams. You upload your data, and AI agents do the work a data scientist would do: they explore the data, clean it, choose models, train them and explain the result. **You stay in charge**: every step waits for your approval, and you can change or reject any plan.

| | |
|---|---|
| **Who it is for** | People who have data but no time to write ML code, and teams who want to see and approve every step |
| **What goes in** | A CSV (tables, dates, text, links between things) or a ZIP of images |
| **What comes out** | A tested model, a clear report, and an API key to use the model from any app |
| **What makes it safe** | Your original file never changes, the target column is protected, and models are scored on rows they never saw |
| **Where it runs** | On a Windows server, with heavy training optionally on your own computer or your own Kaggle account |

---

## How it works

```mermaid
flowchart LR
    A["📄 Upload<br/>CSV or ZIP of images"] --> B["🔍 Understand<br/>EDA · quality · AI insights"]
    B --> C["🤖 Agents plan<br/>cleaning · features · models"]
    C --> D{"✅ You approve<br/>or edit"}
    D --> E["⚙️ Train & test<br/>on hidden rows"]
    E --> F["🚀 Use the model<br/>app · CSV · API key"]
```

Every change makes a **new dataset version**. Your original file is never touched.

---

## 1. Upload and explore

Drop a CSV or a ZIP of images. Each version is kept, and you can download or compare any of them.

![Datasets page with versions](docs/images/datasets.png)

**Automatic EDA** works on its own, without building a model: column types, missing values, correlations and the top issues.

![Automatic EDA overview](docs/images/eda.png)

---

## 2. Agents propose, you decide

```mermaid
flowchart LR
    P["Agent writes a plan"] --> R["Rules check it<br/>(target is protected,<br/>no test-data leakage)"]
    R --> Y{"You"}
    Y -- "approve" --> X["Step runs →<br/>new version"]
    Y -- "edit / drop a column" --> R
    Y -- "reject" --> S["Run stops"]
```

Nothing changes until you approve. You can switch a step off, change its method, or drop the column.

![Approving the cleaning plan](docs/images/approval.png)

The pipeline shows each stage, a live log and what every agent decided.

![ML Pipeline stages](docs/images/pipeline.png)

---

## 3. Honest results

Every model is scored on test rows it never saw. The scores come from real training, never from a guess.

![Leaderboard and holdout results](docs/images/leaderboard.png)

Every model also gets a **fit check**. It compares the score on rows the model learned from with the score on rows it never saw:

```mermaid
flowchart LR
    T["Score on training rows"] --> C{"Compare"}
    U["Score on unseen rows"] --> C
    G["Score of a simple guess"] --> C
    C -->|"big gap"| O["Overfitting:<br/>learned the rows by heart"]
    C -->|"barely beats the guess"| F["Underfitting:<br/>too simple"]
    C -->|"close and good"| OK["Good fit"]
    O --> R["Fix & retrain:<br/>simpler settings"]
    F --> S["Fix & retrain:<br/>stronger settings"]
```

**Rare classes** (fraud, churn) get their own care. The training approval shows the class balance, and you choose class weights, SMOTE or undersampling (only inside the training folds), plus a tuned decision threshold. Every class gets its own score, and a model that ignores the rare class is flagged.

The best model also gets a learning curve. **Fix & retrain** starts a new run on the same data and repeats your answers. Only that one model trains again, with settings moved against the problem. The old run stays as it was, so you can compare before and after.

Data with dates becomes a **forecast**, checked on the last points and shown with 80% / 95% ranges.

![Forecast chart](docs/images/forecast.png)

---

## 4. One lead agent for each kind of data

```mermaid
flowchart TB
    O(("Orchestrator<br/>detects the data")) --> T["📊 Table<br/>classify · regress · cluster"]
    O --> TS["📈 Time series<br/>forecast"]
    O --> AN["🚨 Unusual rows<br/>anomaly detection"]
    O --> N["📝 Text<br/>labels · topics"]
    O --> G["🕸️ Graph<br/>nodes · links · communities"]
    O --> V["🖼️ Images<br/>classify · group"]
```

---

## 5. Train where you want, score here

```mermaid
flowchart LR
    subgraph S["🖥️ ML Engine server"]
      H["Hidden test rows<br/>(never leave)"]
      F["Final fit + score"]
    end
    S -- "training rows only" --> L["💻 Your computer<br/>(ML Engine runner)"]
    S -- "training rows only" --> K["☁️ Your Kaggle<br/>free CPU / GPU"]
    L -- "best settings" --> F
    K -- "best settings / weights" --> F
```

Heavy searches can run on your own laptop or your own Kaggle account. The final score is always computed on the server.

![Compute page](docs/images/compute.png)

---

## 6. Use the model anywhere

Register a model, try it in a form, upload a CSV for batch predictions, check drift, or press **Use as API** to get a key for that one model.

![Model registry and Try it form](docs/images/models.png)

```bash
curl -X POST https://your-server/api/v1/models/<model_id>/predict \
  -H "X-API-Key: <your key>" -H "Content-Type: application/json" \
  -d '{"records": [{"Pclass": 3, "Sex": "female", "Age": 29, "SibSp": 0,
                    "Parch": 0, "Fare": 7.9, "Cabin": null, "Embarked": "S"}]}'
```

### Download it for Jupyter, Colab or Kaggle

Press **Notebook ZIP** (Models page) or **Notebook** (leaderboard). The ZIP holds the model, its code,
`requirements.txt` and an example notebook, so it runs without the server, for every kind of model.

```mermaid
flowchart LR
    Z["📦 Notebook ZIP<br/>model · code · requirements<br/>example.ipynb"] --> J["Jupyter"]
    Z --> C["Google Colab"]
    Z --> K["Kaggle"]
```

```python
%pip install -r churn-v1/requirements.txt

import sys; sys.path.insert(0, "churn-v1")
import mlengine_model

model = mlengine_model.load("churn-v1")
model.predict(df)        # tables, text, anomalies, graphs
model.forecast(28)       # forecasts
model.predict_images(["cat.jpg"])  # images
```

---

## Quick start (PowerShell)

```powershell
cd backend; py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\scripts\create_db.ps1                  # database + backend\.env

uvicorn app.main:app --port 8000         # terminal 1: API
python -m app.worker                     # terminal 2: worker (runs the pipelines)
cd ..\frontend; npm install; npm run dev # terminal 3: open http://localhost:5173
```

## Learn more

| Guide | What is inside |
|---|---|
| [Setup](docs/SETUP.md) | Full setup, production on Windows (services, IIS, backups), tests |
| [User guide](docs/USER_GUIDE.md) | Which files to upload, what every section does |
| [API and roles](docs/API.md) | Every endpoint, errors and limits, who may do what |
| [Windows deploy](deploy/windows/README.md) | Install, upgrade, restore, going live with Cloudflare Tunnel |

```
backend/   FastAPI + LangGraph agents, ML, migrations, tests, runner
frontend/  React + Vite + Tailwind
deploy/    Windows install, upgrade, backup scripts
docs/      guides, phase designs, images
```

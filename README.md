# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an AI-powered customer support prototype built using synthetic data. It combines machine learning, natural language processing, policy-based retrieval, conversation memory and a FastAPI backend to demonstrate how customer care workflows can be automated and supported.

The project includes refund-risk prediction, customer ticket classification, policy question answering and a lightweight browser-based frontend.

**Disclaimer:** This is an educational prototype developed using synthetic data. It is not affiliated with Swiggy, does not use Swiggy production data and is not an official Swiggy service.

## Setup

Use Python 3.11. Create and activate a virtual environment, then install the required dependencies.

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Embedding Model Setup

Sentence Transformers is pinned in `requirements.txt`.

The first MiniLM use downloads the public model:

`sentence-transformers/all-MiniLM-L6-v2`

The model is cached locally after downloading.

To use the actual MiniLM model in Windows PowerShell, run:

```powershell
$env:SWIGGY_EMBEDDING_BACKEND = "minilm"
```

For macOS/Linux, run:

```bash
export SWIGGY_EMBEDDING_BACKEND=minilm
```

This disables the fallback and reports an error if MiniLM cannot load.

For offline smoke tests, use `hashing` or leave the default `auto` mode.

### Run Initial Checks

After installing requirements, run these commands from the VS Code terminal:

```powershell
$env:SWIGGY_EMBEDDING_BACKEND = "minilm"

python -m src.embedding_check
python -m src.text_cli
python -m src.rag_cli
```

The embedding check should print:

`Embedding shape: (2, 384)`

## How to Reproduce

Run these commands from the repository root in order.

### Windows (PowerShell)

Activate the MiniLM backend:

```powershell
$env:SWIGGY_EMBEDDING_BACKEND = "minilm"
```

Generate data and run the project pipelines:

```powershell
python src/generate_data.py
python -m src.pipeline
python -m src.train_cli
python -m src.text_cli
python -m src.rag_cli
```

Start the FastAPI server:

```powershell
python -m uvicorn app:app --reload
```

### macOS / Linux

Activate the MiniLM backend:

```bash
export SWIGGY_EMBEDDING_BACKEND=minilm
```

Generate data and run the project pipelines:

```bash
python src/generate_data.py
python -m src.pipeline
python -m src.train_cli
python -m src.text_cli
python -m src.rag_cli
```

Start the FastAPI server:

```bash
python -m uvicorn app:app --reload
```

Once the server is running, open the local frontend at `http://127.0.0.1:8000/` and interactive API documentation at `http://127.0.0.1:8000/docs`.

## Repository Layout

- `src/`: Reusable data, feature, model, text, RAG, memory and agent code.
- `data/raw/`: Immutable synthetic generator outputs.
- `data/processed/`: Cleaned orders, features, segments and policy vectors.
- `models/`: Serialized estimators and registry.
- `docs/`: Audit and implementation reports.
- `frontend/`: Local browser interface.

## Project Navigation

### Application

- [FastAPI backend](app.py)
- [Browser frontend](frontend/index.html)
- **Interactive API documentation:** Available at `/docs` after starting the FastAPI server.
- **API health check:** Available at `/health` after starting the FastAPI server.

### Reports and Documentation

- [API request and response log](docs/api_log.md)
- [Agent and memory evaluation](docs/agent_report.md)
- [RAG evaluation report](docs/rag_report.md)
- [Modelling report](docs/modelling_report.md)
- [Data audit report](docs/data_audit.md)

### Source Code and Tests

- [Source code](src/)
- [Automated tests](tests/)
- [Trained models](models/)
- [Dataset files](data/)
- [Prompt templates](prompts/)

### Running the Application Locally

To access the frontend and interactive API documentation:

1. Clone this repository.
2. Install the dependencies using `pip install -r requirements.txt`.
3. Activate the appropriate embedding backend if required.
4. Start the FastAPI server:

   ```bash
   python -m uvicorn app:app --reload
   ```

5. Open the following URLs in your browser:

| Component | Local URL |
|---|---|
| Browser frontend | http://127.0.0.1:8000/ |
| Interactive API documentation | http://127.0.0.1:8000/docs |
| API health check | http://127.0.0.1:8000/health |

These are local URLs. The instructor can access them after running the application on their own computer.

## Versions Used

The project dependencies are pinned in `requirements.txt`.

### Python 3.11 Compatibility Verification

The project was tested using Python 3.11.9 on Windows.

- **Python version:** 3.11.9
- **Dependency installation:** Successful using `python -m pip install -r requirements.txt`.
- **Dependency verification:** `python -m pip check` — No broken requirements found.
- **Automated tests:** 4 passed in 24.14 seconds.
- **FastAPI startup:** Successful using `python -m uvicorn app:app --reload`.
- **Frontend route (`/`):** HTTP 200 OK.
- **API health check (`/health`):** HTTP 200 OK.
- **Interactive API documentation (`/docs`):** HTTP 200 OK.
- **OpenAPI schema (`/openapi.json`):** HTTP 200 OK.

The health endpoint returned:

```json
{
  "status": "ok",
  "model_version": "v2"
}
```

### Original Model Validation Environment

The original model validation environment used Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, PyTorch 2.10.0+cpu and XGBoost 3.1.3.

SentenceTransformers was unavailable in that original environment, so the committed embedding-dependent artefacts use the 384-dimensional deterministic hashing fallback.

Run `python -m src.embedding_check` after activating MiniLM to verify the real model.

The synthetic generator uses seed `2604`.

## Results Summary

| Component | Result from this run |
|---|---:|
| Part B champion (selected by 5-fold CV ROC AUC) | `xgboost_tuned` |
| Champion 5-fold CV ROC AUC | 0.7725 |
| Champion test ROC AUC | 0.7850 |
| Champion test F1 at 0.50 | 0.3397 |
| Cheapest requested test-set threshold | 0.50 (INR 6,450 cost) |
| RF OOB score | 0.8991 |
| L1 zero coefficients / L2 zero coefficients | 11 / 0 |
| City-tier recall gap (Metro vs Tier-2) | 0.2662 (indicative; Tier-2 has 18 positives) |
| Part C TF-IDF logistic regression macro-F1 | 0.9554 |
| Part C 384-dim embedding MLP macro-F1 (hash fallback) | 0.9501 |
| Part D section retrieval hit@1 / hit@3 | 5/12 / 8/12 (hash fallback; see limitation) |

All numbers are generated from the synthetic dataset in this repository.

Part B detailed outputs are in [docs/modelling_report.md](docs/modelling_report.md) and [models/training_summary.json](models/training_summary.json).

The current committed Part C/D embedding artefacts were generated with the documented hashing fallback. Rerun the embedding classifier and policy-store commands with MiniLM active before treating those scores as MiniLM results.

## Model Card

- **Intended use:** Prioritise human review of potentially refund-prone synthetic orders and route synthetic care tickets.
- **Data:** Generated by `src/generate_data.py`; no real customer records.
- **Metrics:** Generated by the training run and recorded in `models/training_summary.json`.
- **Fairness:** The current test-set Metro/Tier-2 checks show a predicted-risk-share gap of 0.1284 and recall gap of 0.2662; precision gap is 0.0012. Tier-2 has only 18 positive test examples, so these differences are indicative and require further data. Never deny refunds automatically.
- **Limitations:** Synthetic distribution, heuristic segment choice, no live payment or delivery integrations, and policy text is a toy handbook.
- **Human oversight:** Never automatically deny a refund; high-risk and borderline cases go to a human care executive.

## Monitoring and Retraining

Monitor the following signals:

1. **Refund-request rate:** Retrain or investigate if it shifts by more than 20% relative to the training baseline for two consecutive weeks.
2. **Delivery-delay distribution:** Investigate if the median delay shifts by 15 minutes or the p95 shifts by 25 minutes.
3. **Ticket category mix:** Investigate if any category share shifts by 10 percentage points.
4. **Calibration:** Recalibrate if expected calibration error exceeds 0.10.

## Versioning

Keep source code, tests, prompts, documentation and small synthetic fixtures under Git.

Use DVC or equivalent data/model versioning for larger changing datasets, embeddings and trained weights, because model reproducibility depends on the exact data snapshot, preprocessing and library versions—not code alone.

## Responsible AI Checklist

- [ ] Data representativeness — **Not met:** Synthetic data only; see Model Card.
- [x] Missing data and outliers handled — `docs/data_audit.md`.
- [ ] Bias evaluated on all groups — **Partially met:** City-tier subgroup diagnostic only; expand before deployment.
- [x] Stability under cross-validation — `docs/modelling_report.md`.
- [x] Explainability — Feature importance and model report.
- [ ] Privacy — **Partially met:** Synthetic data; add access controls and retention policy for real use.
- [x] Human oversight for high-risk decisions — Model Card.
- [ ] Continuous monitoring — **Planned:** Triggers are documented above; no production telemetry is connected.
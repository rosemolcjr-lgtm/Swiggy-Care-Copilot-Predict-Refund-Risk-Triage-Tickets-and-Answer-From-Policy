# Part B rerun and MiniLM setup (Windows / VS Code)

Run these commands in the VS Code **PowerShell terminal**, with the terminal's current directory set to the `swiggy-care-copilot` repository root and the project virtual environment activated.

## 1. Install the pinned dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project pins the versions used to produce the committed model files. Restart the VS Code terminal after installation if you change the selected Python interpreter.

## 2. Re-run Part B

```powershell
python -m src.train_cli
```

The script prints progress for the three baseline models, random-forest grid search, XGBoost randomized search, L1/L2 comparison and feature-importance analysis. It then writes:

- `docs/modelling_report.md` — class balance, baseline and tuned metrics, CV results, threshold costs, L1/L2, importances, fairness, and customer-segment diagnostics.
- `models/training_summary.json` — machine-readable results from the run.
- `models/model_v1.pkl` and `models/model_v2.pkl` — best untuned baseline and selected champion.
- `models/model_registry.md` — model versions, parameters and test metrics.
- `src/predict.py` — updates `RISK_THRESHOLD` to the cheapest threshold in the required test-set cost table.

Random forest uses a 9-combination `GridSearchCV`; XGBoost uses `RandomizedSearchCV` with a fixed `n_iter=10`. Both use 5-fold stratified CV on the training split and ROC AUC scoring. The assignment explicitly asks for the four-threshold cost table on the test set, so that one decision is made on the hold-out test data and is acknowledged in the report.

## 3. Enable real MiniLM embeddings

`sentence-transformers` is a pinned dependency in `requirements.txt`. The first model load downloads the public `sentence-transformers/all-MiniLM-L6-v2` model and caches it locally. For the assignment's actual MiniLM backend, set this environment variable in the same PowerShell terminal:

```powershell
$env:SWIGGY_EMBEDDING_BACKEND = "minilm"
python -m src.embedding_check
```

Successful verification prints:

```text
Backend: minilm
Model: sentence-transformers/all-MiniLM-L6-v2
Embedding shape: (2, 384)
```

The `minilm` setting is strict: if the package is missing, the model cannot download, or the model cannot load, the check fails with an error rather than silently using hashing. A public model does not require a Hugging Face token for ordinary download; internet access is needed for the first download.

## 4. Rebuild embedding-dependent artefacts with MiniLM

Keep `$env:SWIGGY_EMBEDDING_BACKEND = "minilm"` set in this terminal, then run:

```powershell
python -m src.text_cli
python -m src.rag_cli
```

The first command retrains the sentence-embedding MLP and updates `models/ticket_mlp_v1.pt` and `docs/text_report.md`. The second rebuilds `data/processed/policy_store.json` and updates `docs/rag_report.md`. The TF-IDF ticket classifier is also refreshed by `src.text_cli`.

To use MiniLM for future agent-memory embeddings, start the API from this same terminal after the model check:

```powershell
uvicorn app:app --reload
```

## 5. Offline mode

If internet access is unavailable, set `SWIGGY_EMBEDDING_BACKEND` to `hashing`, or leave it unset (`auto`). The documented deterministic 384-dimensional hashing fallback keeps local smoke tests runnable, but it is **not** the MiniLM model and its scores must not be reported as MiniLM results. The embedding backend is recorded in `docs/text_report.md` and `docs/rag_report.md`.

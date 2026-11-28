# THREATGRAPH AI — Phase 1 frontend

Phase 1 provides the React/Vite dashboard, all nine navigation pages, responsive dark styling, charts, and an interactive network graph. Phase 2 adds FastAPI, SQLite storage, CSV upload and preview, and live dashboard dataset counts. Phase 3 adds leakage-aware preprocessing, Random Forest and SVM baselines, GCN and GraphSAGE flow graph models, evaluation metrics, and saved model artifacts. Phase 4 adds real predictions, SHAP feature attributions for Random Forest, and PyG GNNExplainer node/edge attributions for graph models. Training and inference use uploaded data; no CICIDS2017 results are claimed until that real dataset is uploaded and trained.

## Requirements

- Node.js 20.19+ or 22.12+ (the frontend was created with Node 22.20.0)
- npm (the frontend was installed with npm 10.9.3)

## Run on Windows PowerShell

Open two PowerShell terminals and leave both running.

In the first terminal, start the backend API:

```powershell
cd C:\Users\swati\Documents\Codex\2026-11-27\files-pasted-by-the-user-you\ThreatGraph-AI\backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
```

In the second terminal, start the Vite frontend:

```powershell
cd C:\Users\swati\Documents\Codex\2026-11-27\files-pasted-by-the-user-you\ThreatGraph-AI\frontend
npm install
npm run dev -- --host 0.0.0.0
```

Open the local URL Vite prints (normally `http://localhost:5173/`; if that port is occupied, Vite selects the next available port). The frontend proxies `/api` requests to the backend at `http://127.0.0.1:8000`.

The interactive API documentation is available at `http://localhost:8000/docs`.

### Train models

1. Upload a labeled CSV on Threat Detection.
2. Open Model Performance, choose the target label column, and select Random Forest, SVM, and/or GraphSAGE.
3. Start training. The page shows held-out test metrics and the confusion matrix after the API completes.

Each class needs at least three rows, and this local CPU path accepts at most 100,000 rows per training run. Training creates a stratified 60/20/20 train/validation/test split. The imputer, scaler, and categorical encoder are fit on training rows only. GraphSAGE treats each flow as a node and links flows that share a source or destination IP. It uses labels only in the supervised loss and evaluation, not to create graph edges. Because it is a transductive graph model, the unlabeled graph topology and features for the split are visible during message passing; target labels remain held out outside their designated split.

Training artifacts are saved under `saved_models/`. The SQLite model table records status, metrics, dataset, label column, and artifact path. After training, open Threat Detection and run inference. The prediction table can link to Explainable AI, which computes an explanation from the selected model output and stores it with the prediction.

Random Forest predictions use SHAP TreeExplainer. SVM predictions use approximate SHAP KernelExplainer with a small background sample. GraphSAGE and GCN predictions use PyTorch Geometric GNNExplainer to rank feature masks and edges in a capped, two-hop flow neighborhood. Explainability is model-specific; attributions describe model behavior and do not establish causation.

To create and preview a production build:

```powershell
cd C:\Users\swati\Documents\Codex\2026-11-27\files-pasted-by-the-user-you\ThreatGraph-AI\frontend
npm run build
npm run preview
```

## Reports and alerts

The Reports page creates a saved report from the current SQLite workspace data. It includes the latest dataset flow count, predictions for the selected period, prediction label counts, trained model metrics, alert counts, and explanation counts. Reports are saved in the `reports/` folder and can be downloaded as PDF or CSV from the page. `GET /api/reports` lists recent reports; `POST /api/reports/generate` creates one; `GET /api/reports/{id}/download?format=pdf|csv` downloads its file.

When detection runs, each non-benign prediction creates an incident alert with its flow endpoints when available, predicted label, and risk-based severity. The Alerts page reads these records from SQLite and stores review/resolve status through `PATCH /api/alerts/{alert_id}`. Export alerts downloads the currently filtered list as CSV. A fresh workspace shows no alerts until a detection run finds non-benign traffic.

## Included pages

Overview, Threat Detection, Network Graph, Explainable AI, Traffic Analysis, Model Performance, Alerts & Incidents, Reports, and Settings.

The graph page supports node search, threat filters, and node selection. Alert search, severity filtering, and the review/resolve workflow are interactive. CSV upload stores the original file under `data/uploads`, records dataset metadata and rows in `data/threatgraph.db`, and previews up to 100 rows. `POST /api/models/train` accepts `dataset_id`, `target_column`, and a `models` list. `POST /api/detection/run` accepts `dataset_id` and `model_name`; `GET /api/detection/results` returns actual model predictions. `GET /api/explainability/{prediction_id}` returns the saved, model-specific explanation.

import json
import re
import csv
import io
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.database.db import ROOT, UPLOAD_DIR, connect

router = APIRouter()
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
PREVIEW_LIMIT = 100


class AlertUpdate(BaseModel):
    status: str = Field(pattern="^(Open|Investigating|Resolved)$")


class ReportRequest(BaseModel):
    date_range: str = "Last 7 days"
    include: list[str] = Field(default_factory=list)


class TrainRequest(BaseModel):
    dataset_id: int | None = None
    target_column: str
    models: list[str] = Field(default_factory=lambda: ["Random Forest", "SVM", "GraphSAGE"])


class DetectionRunRequest(BaseModel):
    dataset_id: int | None = None
    model_id: int | None = None
    model_name: str | None = None


@router.get("/dashboard/summary")
def dashboard_summary():
    with connect() as db:
        dataset = db.execute("SELECT id, filename, row_count, created_at FROM datasets ORDER BY id DESC LIMIT 1").fetchone()
        total = db.execute("SELECT COUNT(*) AS n FROM traffic_records r JOIN datasets d ON d.id = r.dataset_id").fetchone()["n"]
        trained = db.execute("SELECT COUNT(*) AS n FROM models WHERE status = 'Trained'").fetchone()["n"]
        latest_model = db.execute("SELECT metrics_json FROM models WHERE status='Trained' ORDER BY id DESC LIMIT 1").fetchone()
        predicted = db.execute("SELECT label FROM predictions WHERE dataset_id = ?", (dataset["id"],)).fetchall() if dataset else []
    benign_count = sum(1 for row in predicted if str(row["label"]).strip().lower() in {"benign", "normal", "0"})
    metrics = json.loads(latest_model["metrics_json"]) if latest_model else None
    return {
        "dataset_loaded": dataset is not None,
        "dataset": dict(dataset) if dataset else None,
        "total_flows": total,
        "malicious_count": len(predicted) - benign_count if predicted else None,
        "prediction_count": len(predicted),
        "detection_rate": None,
        "model_accuracy": metrics.get("accuracy") if metrics else None,
        "model_recall": metrics.get("recall") if metrics else None,
        "trained_models": trained,
        "metrics_status": "Not trained" if not trained else "Available",
    }


@router.get("/dashboard/traffic")
def dashboard_traffic():
    return {"source": "demo", "notice": "No time or label columns have been configured.", "series": []}


@router.post("/dataset/upload")
async def upload_dataset(file: UploadFile = File(...), target_column: str | None = Form(default=None)):
    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV files must be 100 MB or smaller.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded CSV is empty.")
    try:
        from io import BytesIO
        frame = pd.read_csv(BytesIO(content), nrows=None, low_memory=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}") from exc
    if frame.empty or len(frame.columns) == 0:
        raise HTTPException(status_code=400, detail="The CSV must contain a header and at least one data row.")
    if len(frame.columns) > 500:
        raise HTTPException(status_code=400, detail="CSV has too many columns (maximum 500).")
    columns = [str(c) for c in frame.columns]
    if target_column and target_column not in columns:
        raise HTTPException(status_code=400, detail="Target column was not found in the uploaded CSV.")

    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename).name)[:120] or "dataset.csv"
    with connect() as db:
        cur = db.execute(
            "INSERT INTO datasets(filename, stored_path, row_count, column_names, target_column) VALUES (?, '', ?, ?, ?)",
            (safe_name, len(frame), json.dumps(columns), target_column),
        )
        dataset_id = cur.lastrowid
        stored_path = UPLOAD_DIR / f"dataset_{dataset_id}.csv"
        stored_path.write_bytes(content)
        db.execute("UPDATE datasets SET stored_path = ? WHERE id = ?", (str(stored_path), dataset_id))
        serializable = frame.astype(object).where(pd.notna(frame), None)
        rows = [(dataset_id, i, json.dumps(row, default=str, allow_nan=False)) for i, row in enumerate(serializable.to_dict(orient="records"))]
        db.executemany("INSERT INTO traffic_records(dataset_id, row_index, record_json) VALUES (?, ?, ?)", rows)
    return {"id": dataset_id, "filename": safe_name, "row_count": len(frame), "columns": columns, "target_column": target_column}


@router.get("/dataset/preview")
def dataset_preview(dataset_id: int | None = None, limit: int = PREVIEW_LIMIT):
    limit = max(1, min(limit, PREVIEW_LIMIT))
    with connect() as db:
        if dataset_id is None:
            dataset = db.execute("SELECT * FROM datasets ORDER BY id DESC LIMIT 1").fetchone()
        else:
            dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if not dataset:
            return {"dataset": None, "columns": [], "rows": []}
        records = db.execute(
            "SELECT row_index, record_json FROM traffic_records WHERE dataset_id = ? ORDER BY row_index LIMIT ?",
            (dataset["id"], limit),
        ).fetchall()
    return {
        "dataset": {"id": dataset["id"], "filename": dataset["filename"], "row_count": dataset["row_count"], "target_column": dataset["target_column"]},
        "columns": json.loads(dataset["column_names"]),
        "rows": [{"row_index": row["row_index"], **json.loads(row["record_json"])} for row in records],
    }


@router.post("/detection/run")
def run_detection(request: DetectionRunRequest | None = None):
    from app.ml.pipeline import predict_dataset
    request = request or DetectionRunRequest()
    with connect() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (request.dataset_id,)).fetchone() if request.dataset_id else db.execute("SELECT * FROM datasets ORDER BY id DESC LIMIT 1").fetchone()
        if request.model_id:
            model = db.execute("SELECT * FROM models WHERE id = ? AND status = 'Trained'", (request.model_id,)).fetchone()
        elif request.model_name:
            model = db.execute("SELECT * FROM models WHERE name = ? AND status = 'Trained' ORDER BY id DESC LIMIT 1", (request.model_name,)).fetchone()
        else:
            model = db.execute("SELECT * FROM models WHERE status = 'Trained' ORDER BY id DESC LIMIT 1").fetchone()
    if not dataset:
        raise HTTPException(status_code=404, detail="Upload a dataset before running detection.")
    if not model:
        raise HTTPException(status_code=409, detail=f"No trained {request.model_name or 'detection'} model is available. Train a model on the Model Performance page first.")
    try:
        predictions = predict_dataset(dataset["stored_path"], model["target_column"], model["name"], model["artifact_path"])
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"Prediction dependency is missing: {exc}") from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with connect() as db:
        db.execute("DELETE FROM predictions WHERE dataset_id = ? AND model_id = ?", (dataset["id"], model["id"]))
        db.executemany(
            "INSERT INTO predictions(dataset_id, model_id, row_index, label, score, risk_score, probabilities_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(dataset["id"], model["id"], p["row_index"], p["label"], p["confidence"], p["risk_score"], json.dumps(p["probabilities"])) for p in predictions],
        )
        records = {row["row_index"]: json.loads(row["record_json"]) for row in db.execute("SELECT row_index, record_json FROM traffic_records WHERE dataset_id=?", (dataset["id"],)).fetchall()}
        for prediction in predictions:
            label = str(prediction["label"])
            if label.strip().lower() in {"benign", "normal", "0"}:
                continue
            record = records.get(prediction["row_index"], {})
            normalized = {str(key).strip().lower().replace("_", " "): value for key, value in record.items()}
            source = next((normalized[key] for key in ("source ip", "src ip", "srcaddr", "source address") if key in normalized), "Unknown")
            destination = next((normalized[key] for key in ("destination ip", "dst ip", "dstaddr", "destination address") if key in normalized), "Unknown")
            risk = float(prediction.get("risk_score", 0) or 0)
            severity = "Critical" if risk >= 90 else "High" if risk >= 70 else "Medium" if risk >= 40 else "Low"
            alert_key = f"ALT-D{dataset['id']}-M{model['id']}-R{prediction['row_index']}"
            payload = {"source": str(source), "dest": str(destination), "type": label, "severity": severity, "time": datetime.utcnow().isoformat(timespec="seconds") + "Z", "dataset_id": dataset["id"], "model": model["name"], "prediction_row": prediction["row_index"], "risk_score": risk}
            db.execute("INSERT OR IGNORE INTO alerts(alert_key, alert_json) VALUES (?, ?)", (alert_key, json.dumps(payload, default=str)))
    benign = sum(1 for p in predictions if p["label"].strip().lower() in {"benign", "normal", "0"})
    return {"dataset_id": dataset["id"], "model_id": model["id"], "model": model["name"], "predictions": len(predictions), "benign": benign, "non_benign": len(predictions) - benign, "status": "complete"}


@router.get("/detection/results")
def detection_results(dataset_id: int | None = None, model_name: str | None = None, limit: int = 500):
    limit = max(1, min(limit, 5000))
    with connect() as db:
        if dataset_id is None:
            latest = db.execute("SELECT dataset_id FROM predictions ORDER BY id DESC LIMIT 1").fetchone()
            dataset_id = latest["dataset_id"] if latest else None
        if dataset_id is None:
            return {"results": [], "status": "Not trained", "message": "No real predictions are available until a trained model is run."}
        if model_name is None:
            latest_model = db.execute("SELECT m.name FROM predictions p JOIN models m ON m.id=p.model_id WHERE p.dataset_id=? ORDER BY p.id DESC LIMIT 1", (dataset_id,)).fetchone()
            model_name = latest_model["name"] if latest_model else None
        rows = db.execute(
            "SELECT p.id AS prediction_id, p.dataset_id, p.row_index, p.label, p.score, p.risk_score, p.probabilities_json, p.created_at, m.name AS model_name, m.artifact_path, m.target_column, d.filename, t.record_json "
            "FROM predictions p JOIN models m ON m.id = p.model_id JOIN datasets d ON d.id = p.dataset_id "
            "LEFT JOIN traffic_records t ON t.dataset_id = p.dataset_id AND t.row_index = p.row_index "
            "WHERE p.dataset_id = ? AND (? IS NULL OR m.name = ?) ORDER BY p.row_index LIMIT ?", (dataset_id, model_name, model_name, limit)
        ).fetchall()
    return {"results": [{
        "prediction_id": r["prediction_id"], "dataset_id": r["dataset_id"], "row_index": r["row_index"],
        "label": r["label"], "confidence": r["score"], "risk_score": r["risk_score"], "probabilities": json.loads(r["probabilities_json"]), "model": r["model_name"],
        "filename": r["filename"], "record": json.loads(r["record_json"]) if r["record_json"] else {},
    } for r in rows], "status": "complete" if rows else "Not trained"}


@router.get("/graph/network")
def graph_network():
    import pandas as pd
    with connect() as db:
        dataset = db.execute("SELECT * FROM datasets ORDER BY id DESC LIMIT 1").fetchone()
    if not dataset:
        return {"nodes": [], "edges": [], "source": "No dataset graph has been constructed yet."}
    frame = pd.read_csv(dataset["stored_path"], nrows=5000, low_memory=False)
    columns = {str(c).lower().replace("_", "").replace(" ", ""): c for c in frame.columns}
    src = next((columns[k] for k in ("sourceip", "srcip", "sourceaddress", "srcaddr") if k in columns), None)
    dst = next((columns[k] for k in ("destinationip", "destip", "dstip", "destinationaddress", "dstaddr") if k in columns), None)
    if not src or not dst:
        return {"nodes": [], "edges": [], "source": "The dataset needs source and destination IP columns to display a network topology."}
    nodes: dict[str, dict] = {}
    edges = []
    for index, row in frame.iterrows():
        source, target = str(row[src]), str(row[dst])
        for ip, kind in ((source, "source"), (target, "destination")):
            if ip not in nodes:
                nodes[ip] = {"id": ip, "type": kind, "threat": "unknown"}
        edges.append({"id": f"flow-{index}", "source": source, "target": target, "label": str(row.get("Protocol", row.get("protocol", "flow")))})
    return {"nodes": list(nodes.values()), "edges": edges, "source": dataset["filename"], "truncated": dataset["row_count"] > len(frame)}


@router.post("/models/train")
def train_models(request: TrainRequest):
    from app.ml.pipeline import train_models as run_training
    with connect() as db:
        if request.dataset_id is None:
            dataset = db.execute("SELECT * FROM datasets ORDER BY id DESC LIMIT 1").fetchone()
        else:
            dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (request.dataset_id,)).fetchone()
    if not dataset:
        raise HTTPException(status_code=404, detail="Upload a dataset before starting model training.")
    try:
        output = run_training(dataset["stored_path"], request.target_column, request.models)
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"ML dependency is missing: {exc}. Install backend requirements and retry.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with connect() as db:
        for model in output["models"]:
            db.execute(
                "INSERT INTO models(dataset_id, name, status, metrics_json, artifact_path, target_column) VALUES (?, ?, ?, ?, ?, ?)",
                (dataset["id"], model["name"], "Trained", json.dumps(model["metrics"]), output["artifact_path"], request.target_column),
            )
    return {"dataset_id": dataset["id"], **output}


@router.get("/explainability/{prediction_id}")
def explainability(prediction_id: int):
    from app.ml.pipeline import explain_prediction
    with connect() as db:
        prediction = db.execute(
            "SELECT p.id, p.row_index, p.dataset_id, m.name AS model_name, m.artifact_path, m.target_column, d.stored_path "
            "FROM predictions p JOIN models m ON m.id=p.model_id JOIN datasets d ON d.id=p.dataset_id WHERE p.id=?",
            (prediction_id,),
        ).fetchone()
    if not prediction:
        raise HTTPException(status_code=404, detail="Prediction not found. Run detection with a trained model first.")
    try:
        result = explain_prediction(prediction["stored_path"], prediction["target_column"], prediction["model_name"], prediction["artifact_path"], prediction["row_index"])
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"Explanation dependency is missing: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="The explainer could not process this prediction. Check that the selected trained model and graph are available.") from exc
    with connect() as db:
        db.execute("INSERT INTO explanations(prediction_id, explanation_json) VALUES (?, ?)", (prediction_id, json.dumps(result, default=str)))
    return {"prediction_id": prediction_id, **result}


@router.get("/model/performance")
def model_performance():
    with connect() as db:
        rows = db.execute("SELECT id, dataset_id, name, status, metrics_json, target_column, created_at FROM models ORDER BY id DESC").fetchall()
    names = ["Random Forest", "SVM", "GCN", "GraphSAGE"]
    latest = {}
    for row in rows:
        if row["name"] not in latest:
            latest[row["name"]] = row
    return {"models": [{
        "id": latest[name]["id"] if name in latest else None,
        "dataset_id": latest[name]["dataset_id"] if name in latest else None,
        "name": name,
        "status": latest[name]["status"] if name in latest else "Not trained",
        "metrics": json.loads(latest[name]["metrics_json"]) if name in latest else None,
        "target_column": latest[name]["target_column"] if name in latest else None,
        "created_at": latest[name]["created_at"] if name in latest else None,
    } for name in names]}


@router.get("/alerts")
def alerts():
    with connect() as db:
        rows = db.execute("SELECT alert_key, status, alert_json, created_at FROM alerts ORDER BY id DESC").fetchall()
    return {"alerts": [{**json.loads(r["alert_json"]), "id": r["alert_key"], "status": r["status"]} for r in rows]}


@router.patch("/alerts/{alert_id}")
def update_alert(alert_id: str, update: AlertUpdate):
    with connect() as db:
        result = db.execute("UPDATE alerts SET status = ? WHERE alert_key = ?", (update.status, alert_id))
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="Alert not found.")
    return {"id": alert_id, "status": update.status}


@router.post("/reports/generate")
def generate_report(request: ReportRequest):
    cutoff_days = {"Last 24 hours": 1, "Last 7 days": 7, "Last 30 days": 30}.get(request.date_range)
    cutoff = (datetime.utcnow() - timedelta(days=cutoff_days)).strftime("%Y-%m-%d %H:%M:%S") if cutoff_days else None
    with connect() as db:
        dataset = db.execute("SELECT id, filename, row_count FROM datasets ORDER BY id DESC LIMIT 1").fetchone()
        flow_count = db.execute("SELECT COUNT(*) FROM traffic_records WHERE dataset_id=?", (dataset["id"],)).fetchone()[0] if dataset else 0
        pred_sql = "SELECT label, risk_score, created_at FROM predictions" + (" WHERE created_at >= ?" if cutoff else "")
        predictions = db.execute(pred_sql, (cutoff,) if cutoff else ()).fetchall()
        models = db.execute("SELECT name, status, metrics_json, created_at FROM models ORDER BY id DESC").fetchall()
        alerts_rows = db.execute("SELECT status, alert_json, created_at FROM alerts ORDER BY id DESC").fetchall()
        explanations = db.execute("SELECT COUNT(*) FROM explanations" + (" WHERE created_at >= ?" if cutoff else ""), (cutoff,) if cutoff else ()).fetchone()[0]
        trained = []
        seen = set()
        for model in models:
            if model["name"] not in seen and model["status"] == "Trained":
                seen.add(model["name"])
                trained.append({"name": model["name"], "metrics": json.loads(model["metrics_json"]), "created_at": model["created_at"]})
        alert_details = []
        for alert in alerts_rows:
            payload = json.loads(alert["alert_json"])
            alert_details.append({**payload, "status": alert["status"], "created_at": alert["created_at"]})
        summary = {
            "date_range": request.date_range, "include": request.include,
            "dataset": dataset["filename"] if dataset else None, "flow_count": flow_count,
            "prediction_count": len(predictions),
            "threat_count": sum(1 for p in predictions if str(p["label"]).strip().lower() not in {"benign", "normal", "0"}),
            "label_distribution": {str(label): sum(1 for p in predictions if str(p["label"]) == str(label)) for label in sorted({p["label"] for p in predictions}, key=str)},
            "alerts": len(alert_details), "open_alerts": sum(1 for a in alert_details if a["status"] == "Open"),
            "critical_alerts": sum(1 for a in alert_details if str(a.get("severity", "")).lower() == "critical"),
            "models": trained, "model_metrics": "Available" if trained else "Not trained",
            "explanation_count": explanations, "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z"
        }
        title = "Security Intelligence Report"
        cursor = db.execute("INSERT INTO reports(title, report_json) VALUES (?, ?)", (title, json.dumps(summary)))
        report_id = cursor.lastrowid
    reports_dir = ROOT.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / f"report_{report_id}.csv"
    pdf_path = reports_dir / f"report_{report_id}.pdf"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["section", "field", "value"])
        for key, value in summary.items():
            if key in {"models", "label_distribution"}:
                for name, item in (value.items() if isinstance(value, dict) else ((model["name"], model) for model in value)):
                    writer.writerow([key, name, json.dumps(item, default=str)])
            elif key == "alerts":
                writer.writerow([key, "total", value])
            else:
                writer.writerow(["summary", key, json.dumps(value, default=str) if isinstance(value, (dict, list)) else value])
        for alert in alert_details:
            writer.writerow(["alert", alert.get("id", alert.get("alert_id", "")), json.dumps(alert, default=str)])
    _write_report_pdf(pdf_path, title, summary)
    return {"id": report_id, "title": title, **summary, "downloads": {"pdf": f"/api/reports/{report_id}/download?format=pdf", "csv": f"/api/reports/{report_id}/download?format=csv"}}


def _write_report_pdf(path: Path, title: str, summary: dict) -> None:
    lines = [title, "ThreatGraph AI", "", f"Period: {summary['date_range']}", f"Generated: {summary['generated_at']}", f"Dataset: {summary['dataset'] or 'No dataset uploaded'}", "", "Detection summary", f"Flows in latest dataset: {summary['flow_count']}", f"Predictions in period: {summary['prediction_count']}", f"Threat predictions: {summary['threat_count']}", f"Alerts: {summary['alerts']} (open: {summary['open_alerts']}, critical: {summary['critical_alerts']})", f"Explanations generated: {summary['explanation_count']}", f"Model metrics: {summary['model_metrics']}"]
    for label, count in summary["label_distribution"].items():
        lines.append(f"Prediction label {label}: {count}")
    for model in summary["models"]:
        metrics = model["metrics"]
        lines.append(f"Model {model['name']}: accuracy {metrics.get('accuracy', 'n/a')}, F1 {metrics.get('f1_score', 'n/a')}")
    def esc(value):
        return str(value).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")[:150]
    commands = ["BT", "/F1 18 Tf", "50 790 Td", f"({esc(lines[0])}) Tj", "/F1 10 Tf"]
    for line in lines[1:]:
        commands.extend(["0 -19 Td", f"({esc(line)}) Tj"])
    commands.append("ET")
    stream = "\n".join(commands).encode("latin-1", errors="replace")
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>", b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(pdf)); pdf.extend(f"{i} 0 obj\n".encode()); pdf.extend(obj); pdf.extend(b"\nendobj\n")
    xref = len(pdf); pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]: pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    path.write_bytes(pdf)


@router.get("/reports")
def list_reports():
    with connect() as db:
        rows = db.execute("SELECT id, title, report_json, created_at FROM reports ORDER BY id DESC LIMIT 50").fetchall()
    return {"reports": [{"id": row["id"], "title": row["title"], "created_at": row["created_at"], **json.loads(row["report_json"])} for row in rows]}


@router.get("/reports/{report_id}/download")
def download_report(report_id: int, format: str = "pdf"):
    if format not in {"pdf", "csv"}:
        raise HTTPException(status_code=400, detail="format must be pdf or csv")
    with connect() as db:
        exists = db.execute("SELECT id FROM reports WHERE id=?", (report_id,)).fetchone()
    path = ROOT.parent / "reports" / f"report_{report_id}.{format}"
    if not exists or not path.is_file():
        raise HTTPException(status_code=404, detail="Report file not found.")
    media_type = "application/pdf" if format == "pdf" else "text/csv"
    return FileResponse(path, media_type=media_type, filename=f"threatgraph_report_{report_id}.{format}")


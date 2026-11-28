"""Leakage-safe tabular baselines and a flow-node GraphSAGE classifier."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from app.database.db import ROOT

MAX_TRAINING_ROWS = 100_000
MODEL_DIR = ROOT.parent / "saved_models"


def _read_dataset(path: str, target_column: str) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    frame = pd.read_csv(path, low_memory=False)
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' does not exist in the uploaded CSV.")
    if len(frame) < 10:
        raise ValueError("At least 10 labeled rows are required for a train/validation/test split.")
    if len(frame) > MAX_TRAINING_ROWS:
        raise ValueError(f"This CPU training setup supports at most {MAX_TRAINING_ROWS:,} rows per run. Upload a smaller sample or filter the dataset first.")
    frame = frame.replace([np.inf, -np.inf], np.nan).drop_duplicates().reset_index(drop=True)
    frame = frame[frame[target_column].notna()].reset_index(drop=True)
    if len(frame) < 10:
        raise ValueError("After removing duplicate and unlabeled rows, fewer than 10 usable rows remain.")
    labels = frame.pop(target_column).astype(str).to_numpy()
    if len(np.unique(labels)) < 2:
        raise ValueError("The selected target column must contain at least two distinct classes.")
    counts = pd.Series(labels).value_counts()
    if counts.min() < 3:
        raise ValueError("Each target class needs at least three rows for stratified training and evaluation.")
    feature_names = [str(c) for c in frame.columns]
    return frame, labels, feature_names


def _split(n: int, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indexes = np.arange(n)
    train_val, test = train_test_split(indexes, test_size=0.2, random_state=42, stratify=labels)
    train, val = train_test_split(train_val, test_size=0.25, random_state=42, stratify=labels[train_val])
    return train, val, test


def _preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    numeric = frame.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical = [c for c in frame.columns if c not in numeric]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=256, sparse_output=False, dtype=np.float32)),
    ])
    steps = []
    if numeric:
        steps.append(("numeric", numeric_pipe, numeric))
    if categorical:
        steps.append(("categorical", categorical_pipe, categorical))
    if not steps:
        raise ValueError("No usable feature columns remain after selecting the target label.")
    return ColumnTransformer(steps, remainder="drop", verbose_feature_names_out=False)


def _metrics(y_true: np.ndarray, predicted: np.ndarray, probability: np.ndarray, classes: np.ndarray) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, predicted, average="weighted", zero_division=0)
    try:
        if len(classes) == 2:
            auc = roc_auc_score(y_true, probability[:, 1])
        else:
            auc = roc_auc_score(y_true, probability, multi_class="ovr", average="weighted", labels=np.arange(len(classes)))
    except (ValueError, IndexError):
        auc = None
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision), "recall": float(recall), "f1_score": float(f1),
        "roc_auc": float(auc) if auc is not None else None,
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=np.arange(len(classes))).tolist(),
        "class_names": classes.tolist(),
        "test_rows": int(len(y_true)),
    }


def _endpoint_columns(columns: list[str]) -> tuple[str | None, str | None]:
    normalized = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in columns}
    source_aliases = ("srcip", "sourceip", "sourceaddress", "srcaddr", "sourcehost", "originip")
    target_aliases = ("dstip", "destinationip", "destinationaddress", "dstaddr", "destinationhost", "destip")
    source = next((normalized[a] for a in source_aliases if a in normalized), None)
    target = next((normalized[a] for a in target_aliases if a in normalized), None)
    return source, target


def build_flow_graph(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Treat each flow as a node; connect flows sharing an endpoint IP.

    The edge topology uses endpoint columns only. Target labels are never read.
    Each endpoint contributes a chain of edges, avoiding quadratic cliques.
    """
    source_col, destination_col = _endpoint_columns(list(frame.columns))
    if not source_col or not destination_col:
        raise ValueError("GraphSAGE needs source and destination IP columns. Supported headers include Source IP / Destination IP or src_ip / dst_ip.")
    by_endpoint: dict[str, list[int]] = defaultdict(list)
    for i, (source, destination) in enumerate(zip(frame[source_col], frame[destination_col])):
        for value in (source, destination):
            if pd.notna(value) and str(value).strip():
                by_endpoint[str(value).strip()].append(i)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(frame)))
    edge_set: set[tuple[int, int]] = set()
    for indexes in by_endpoint.values():
        # Consecutive occurrence links preserve a sparse topology for large captures.
        for left, right in zip(indexes, indexes[1:]):
            if left != right:
                edge_set.add((min(left, right), max(left, right)))
    graph.add_edges_from(edge_set)
    edge_index = np.array(list(graph.edges), dtype=np.int64).T if graph.number_of_edges() else np.empty((2, 0), dtype=np.int64)
    # Convert to bidirectional message-passing edges; isolated nodes remain valid.
    if edge_index.size:
        edge_index = np.concatenate([edge_index, edge_index[::-1]], axis=1)
    stats = {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(), "source_column": source_col, "destination_column": destination_col}
    return np.arange(len(frame), dtype=np.int64), edge_index, stats


def _make_graph_model(model_name: str, input_dim: int, output_dim: int):
    import torch.nn as nn
    from torch_geometric.nn import GCNConv, SAGEConv

    layer = GCNConv if model_name == "GCN" else SAGEConv

    class FlowGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = layer(input_dim, 64)
            self.conv2 = layer(64, output_dim)
            self.dropout = nn.Dropout(0.35)

        def forward(self, x, edge_index):
            h = self.conv1(x, edge_index).relu()
            h = self.dropout(h)
            return self.conv2(h, edge_index)

    return FlowGNN()


def _train_graph_model(model_name: str, x: np.ndarray, y: np.ndarray, edge_index: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray, classes: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    from torch import nn
    from torch_geometric.data import Data

    torch.manual_seed(42)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Data(
        x=torch.tensor(np.asarray(x, dtype=np.float32), dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
    ).to(device)
    targets = torch.tensor(y, dtype=torch.long, device=device)
    train_mask = torch.zeros(len(y), dtype=torch.bool, device=device); train_mask[train_idx] = True
    val_mask = torch.zeros(len(y), dtype=torch.bool, device=device); val_mask[val_idx] = True

    model = _make_graph_model(model_name, x.shape[1], len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    best_state = None
    best_val = -1.0
    stale = 0
    for _epoch in range(60):
        model.train(); optimizer.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = criterion(logits[train_mask], targets[train_mask])
        loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(data.x, data.edge_index)[val_mask].argmax(dim=1)
            score = float((val_pred == targets[val_mask]).float().mean().item())
        if score > best_val:
            best_val = score; stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 10:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)[test_idx]
        probabilities = logits.softmax(dim=1).cpu().numpy()
    predicted = probabilities.argmax(axis=1)
    artifact = {"state_dict": model.state_dict(), "input_dim": int(x.shape[1]), "output_dim": len(classes), "class_names": classes.tolist()}
    return _metrics(y[test_idx], predicted, probabilities, classes), artifact


def train_models(csv_path: str, target_column: str, model_names: list[str]) -> dict[str, Any]:
    started = time.time()
    frame, raw_labels, feature_names = _read_dataset(csv_path, target_column)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(raw_labels)
    classes = label_encoder.classes_
    train_idx, val_idx, test_idx = _split(len(frame), y)

    preprocessing = _preprocessor(frame)
    preprocessing.fit(frame.iloc[train_idx])
    x_train = preprocessing.transform(frame.iloc[train_idx]).astype(np.float32)
    x_val = preprocessing.transform(frame.iloc[val_idx]).astype(np.float32)
    x_test = preprocessing.transform(frame.iloc[test_idx]).astype(np.float32)
    x_all = preprocessing.transform(frame).astype(np.float32)
    if hasattr(x_all, "toarray"):
        x_all = x_all.toarray()
    if x_all.shape[1] > 10_000:
        raise ValueError("Preprocessing produced more than 10,000 features. Remove high-cardinality identifier columns and retry.")

    supported = {"Random Forest", "SVM", "GCN", "GraphSAGE"}
    unknown = set(model_names) - supported
    if unknown:
        raise ValueError("Unsupported models requested: " + ", ".join(sorted(unknown)))
    results: list[dict[str, Any]] = []
    artifacts: dict[str, Any] = {
        "preprocessor": preprocessing,
        "label_encoder": label_encoder,
        "feature_names": feature_names,
        "transformed_feature_names": preprocessing.get_feature_names_out().tolist(),
    }
    for model_name in model_names:
        if model_name == "Random Forest":
            estimator = RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42, n_jobs=-1, min_samples_leaf=1)
            estimator.fit(x_train, y[train_idx])
            probabilities = estimator.predict_proba(x_test)
            prediction = probabilities.argmax(axis=1)
            metrics = _metrics(y[test_idx], prediction, probabilities, classes)
            artifacts[model_name] = estimator
        elif model_name == "SVM":
            estimator = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)
            estimator.fit(x_train, y[train_idx])
            probabilities = estimator.predict_proba(x_test)
            prediction = probabilities.argmax(axis=1)
            metrics = _metrics(y[test_idx], prediction, probabilities, classes)
            artifacts[model_name] = estimator
        elif model_name in {"GCN", "GraphSAGE"}:
            _, edge_index, graph_stats = build_flow_graph(frame)
            metrics, artifact = _train_graph_model(model_name, x_all, y, edge_index, train_idx, val_idx, test_idx, classes)
            artifacts[model_name] = artifact
            metrics["graph"] = graph_stats
        results.append({"name": model_name, "status": "Trained", "metrics": metrics})

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    safe_target = re.sub(r"[^a-zA-Z0-9_-]", "_", target_column)[:40]
    artifact_path = MODEL_DIR / f"dataset_model_{safe_target}_{int(time.time())}.joblib"
    joblib.dump(artifacts, artifact_path)
    for result in results:
        result["artifact"] = str(artifact_path)
    return {
        "models": results,
        "dataset": {"rows_used": len(frame), "features": len(feature_names), "target_column": target_column, "class_names": classes.tolist()},
        "split": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx), "seed": 42},
        "duration_seconds": round(time.time() - started, 2),
        "preprocessing": "Fit on training split only; numeric median imputation and scaling; categorical most-frequent imputation and one-hot encoding.",
        "graph_construction": "Each flow is a node; flows sharing source or destination IP are linked using a sparse endpoint-occurrence chain. Labels are not used to build edges.",
        "artifact_path": str(artifact_path),
    }


def predict_dataset(csv_path: str, target_column: str, model_name: str, artifact_path: str) -> list[dict[str, Any]]:
    import torch
    from torch_geometric.data import Data

    artifacts = joblib.load(artifact_path)
    frame = pd.read_csv(csv_path, low_memory=False)
    features = frame.drop(columns=[target_column], errors="ignore").replace([np.inf, -np.inf], np.nan)
    feature_names = artifacts["feature_names"]
    features = features.reindex(columns=feature_names)
    matrix = artifacts["preprocessor"].transform(features)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=np.float32)
    classes = artifacts["label_encoder"].classes_
    if model_name in {"Random Forest", "SVM"}:
        estimator = artifacts.get(model_name)
        if estimator is None:
            raise ValueError(f"The saved artifact does not contain a trained {model_name} model.")
        probabilities = estimator.predict_proba(matrix)
    elif model_name in {"GraphSAGE", "GCN"}:
        graph_artifact = artifacts.get(model_name)
        if graph_artifact is None:
            raise ValueError(f"The saved artifact does not contain a trained {model_name} model.")
        _, edges, _ = build_flow_graph(features)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = _make_graph_model(model_name, graph_artifact["input_dim"], graph_artifact["output_dim"]).to(device)
        model.load_state_dict(graph_artifact["state_dict"])
        model.eval()
        data = Data(x=torch.tensor(matrix, dtype=torch.float32), edge_index=torch.tensor(edges, dtype=torch.long)).to(device)
        with torch.no_grad():
            probabilities = model(data.x, data.edge_index).softmax(dim=1).cpu().numpy()
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    predicted = probabilities.argmax(axis=1)
    rows = []
    for index, class_index in enumerate(predicted):
        label = str(classes[class_index])
        benign_indexes = [i for i, name in enumerate(classes) if str(name).strip().lower() in {"benign", "normal", "0"}]
        risk = float(1.0 - probabilities[index, benign_indexes[0]]) if benign_indexes else None
        rows.append({
            "row_index": index,
            "label": label,
            "confidence": float(probabilities[index, class_index]),
            "risk_score": risk,
            "probabilities": {str(classes[i]): float(probabilities[index, i]) for i in range(len(classes))},
        })
    return rows


def explain_prediction(csv_path: str, target_column: str, model_name: str, artifact_path: str, row_index: int) -> dict[str, Any]:
    import torch
    from torch_geometric.data import Data

    artifacts = joblib.load(artifact_path)
    raw = pd.read_csv(csv_path, low_memory=False)
    if row_index < 0 or row_index >= len(raw):
        raise ValueError("Prediction row is outside the dataset.")
    features = raw.drop(columns=[target_column], errors="ignore").replace([np.inf, -np.inf], np.nan)
    features = features.reindex(columns=artifacts["feature_names"])
    transformed = artifacts["preprocessor"].transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    matrix = np.asarray(transformed, dtype=np.float32)
    class_names = artifacts["label_encoder"].classes_
    feature_names = artifacts.get("transformed_feature_names") or artifacts["preprocessor"].get_feature_names_out().tolist()

    explanation_scope = ""
    if model_name in {"Random Forest", "SVM"}:
        estimator = artifacts.get(model_name)
        if estimator is None:
            raise ValueError(f"The saved artifact does not contain a trained {model_name} model.")
        probabilities = estimator.predict_proba(matrix[row_index:row_index + 1])[0]
        class_index = int(probabilities.argmax())
        if model_name == "Random Forest":
            import shap
            raw_values = shap.TreeExplainer(estimator)(matrix[row_index:row_index + 1]).values
            method = "SHAP TreeExplainer"
        else:
            import shap
            background = matrix[np.linspace(0, len(matrix) - 1, min(24, len(matrix)), dtype=int)]
            explainer = shap.KernelExplainer(estimator.predict_proba, background)
            raw_values = explainer.shap_values(matrix[row_index:row_index + 1], nsamples=min(200, max(30, 2 * matrix.shape[1] + 1)))
            method = "SHAP KernelExplainer (approximate)"
        values = np.asarray(raw_values)
        if isinstance(raw_values, list):
            values = np.asarray(raw_values[class_index])
            values = values[0] if values.ndim == 2 else values
        elif values.ndim == 3:
            values = values[0, :, class_index]
        elif values.ndim == 2:
            values = values[0]
        feature_contributions = [{"name": str(feature_names[i]), "value": float(matrix[row_index, i]), "importance": float(values[i]), "direction": "toward" if values[i] >= 0 else "away"} for i in range(min(len(values), len(feature_names)))]
        feature_contributions.sort(key=lambda item: abs(item["importance"]), reverse=True)
        feature_contributions = feature_contributions[:15]
        important_edges = []
        subgraph = {"nodes": [], "edges": []}
    elif model_name in {"GraphSAGE", "GCN"}:
        from torch_geometric.explain import Explainer, GNNExplainer
        graph_artifact = artifacts.get(model_name)
        if graph_artifact is None:
            raise ValueError(f"The saved artifact does not contain a trained {model_name} model.")
        _, edges, _ = build_flow_graph(features)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = _make_graph_model(model_name, graph_artifact["input_dim"], graph_artifact["output_dim"]).to(device)
        model.load_state_dict(graph_artifact["state_dict"])
        model.eval()
        data = Data(x=torch.tensor(matrix, dtype=torch.float32), edge_index=torch.tensor(edges, dtype=torch.long)).to(device)
        with torch.no_grad():
            probabilities = model(data.x, data.edge_index).softmax(dim=1)[row_index].cpu().numpy()
        class_index = int(probabilities.argmax())
        # Explain only the two-hop neighborhood used by this two-layer GNN.
        # A fixed cap keeps GNNExplainer responsive on large uploaded captures.
        adjacency: dict[int, set[int]] = defaultdict(set)
        for source, destination in edges.T:
            adjacency[int(source)].add(int(destination))
        local_nodes = {row_index}
        frontier = {row_index}
        for _ in range(2):
            candidates = sorted({neighbor for node in frontier for neighbor in adjacency[node]} - local_nodes)
            room = max(0, 256 - len(local_nodes))
            additions = set(candidates[:room])
            local_nodes.update(additions)
            frontier = additions
            if not frontier:
                break
        local_nodes = sorted(local_nodes)
        local_index_by_global = {node: index for index, node in enumerate(local_nodes)}
        local_edge_pairs = [(local_index_by_global[int(source)], local_index_by_global[int(destination)]) for source, destination in edges.T if int(source) in local_index_by_global and int(destination) in local_index_by_global]
        local_edge_index = np.asarray(local_edge_pairs, dtype=np.int64).T if local_edge_pairs else np.empty((2, 0), dtype=np.int64)
        local_x = data.x[local_nodes]
        local_edges_tensor = torch.tensor(local_edge_index, dtype=torch.long, device=device)
        local_target = local_index_by_global[row_index]
        explainer = Explainer(
            model=model,
            algorithm=GNNExplainer(epochs=80, lr=0.01),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type="object",
            model_config={"mode": "multiclass_classification", "task_level": "node", "return_type": "raw"},
        )
        explanation = explainer(local_x, local_edges_tensor, index=local_target)
        node_mask = explanation.node_mask.detach().abs().cpu().numpy()
        node_importance = node_mask[local_target] if node_mask.ndim == 2 else node_mask.reshape(-1)
        feature_contributions = [{"name": str(feature_names[i]), "value": float(matrix[row_index, i]), "importance": float(node_importance[i]), "direction": "relevant"} for i in range(min(len(node_importance), len(feature_names)))]
        feature_contributions.sort(key=lambda item: abs(item["importance"]), reverse=True)
        feature_contributions = feature_contributions[:15]
        edge_mask = explanation.edge_mask.detach().cpu().numpy()
        edge_array = local_edge_index
        edge_items = []
        for i, importance in enumerate(edge_mask[:edge_array.shape[1]]):
            source, destination = local_nodes[int(edge_array[0, i])], local_nodes[int(edge_array[1, i])]
            if source == row_index or destination == row_index:
                edge_items.append({"source_row": source, "target_row": destination, "importance": float(importance)})
        important_edges = sorted(edge_items, key=lambda item: item["importance"], reverse=True)[:12]
        nodes = {row_index}
        for edge in important_edges:
            nodes.add(edge["source_row"]); nodes.add(edge["target_row"])
        subgraph = {"nodes": sorted(nodes), "edges": important_edges}
        method = "PyTorch Geometric GNNExplainer"
        explanation_scope = "Two-hop flow neighborhood, capped at 256 nodes; GNNExplainer masks are local approximations to the full-graph prediction."
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    predicted_label = str(class_names[class_index])
    benign_index = next((i for i, name in enumerate(class_names) if str(name).strip().lower() in {"benign", "normal", "0"}), None)
    risk_score = float(1.0 - probabilities[benign_index]) if benign_index is not None else None
    if method.startswith("SHAP"):
        toward = [f["name"] for f in feature_contributions if f["direction"] == "toward"][:3]
        summary = f"The Random Forest classified this flow as {predicted_label} with {probabilities[class_index]:.1%} confidence. The highest-magnitude SHAP contributions for this class are {', '.join(toward) if toward else 'small or mixed'}; signed values show whether each moved the class score toward or away from the prediction."
    else:
        summary = f"{method} analyzed the trained {model_name} prediction of {predicted_label} ({probabilities[class_index]:.1%} confidence). Feature masks and neighboring flow edges below are ranked by their learned importance for this node prediction."
    return {
        "model": model_name,
        "label": predicted_label,
        "confidence": float(probabilities[class_index]),
        "risk_score": risk_score,
        "probabilities": {str(class_names[i]): float(probabilities[i]) for i in range(len(class_names))},
        "method": method,
        "feature_attributions": feature_contributions,
        "important_edges": important_edges,
        "subgraph": subgraph,
        "explanation_scope": explanation_scope,
        "summary": summary,
        "source_row": raw.iloc[row_index].to_dict(),
        "explanation_note": "Attributions describe model behavior for this input; they do not establish causation." + (" " + explanation_scope if model_name in {"GraphSAGE", "GCN"} else ""),
    }

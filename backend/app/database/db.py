import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT.parent / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DATABASE_PATH = DATA_DIR / "threatgraph.db"


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                column_names TEXT NOT NULL,
                target_column TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS traffic_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
                row_index INTEGER NOT NULL,
                record_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS graph_nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE CASCADE,
                node_key TEXT NOT NULL,
                node_type TEXT NOT NULL,
                attributes_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS graph_edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE CASCADE,
                source_node_id INTEGER REFERENCES graph_nodes(id) ON DELETE CASCADE,
                target_node_id INTEGER REFERENCES graph_nodes(id) ON DELETE CASCADE,
                attributes_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
                name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Not trained',
                metrics_json TEXT NOT NULL DEFAULT '{}',
                artifact_path TEXT,
                target_column TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
                model_id INTEGER REFERENCES models(id) ON DELETE SET NULL,
                row_index INTEGER,
                label TEXT,
                score REAL,
                risk_score REAL,
                probabilities_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS explanations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,
                explanation_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_key TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL DEFAULT 'Open',
                alert_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        # Add columns to databases created by earlier project phases.
        existing = {row["name"] for row in db.execute("PRAGMA table_info(models)")}
        for column, definition in {
            "dataset_id": "INTEGER REFERENCES datasets(id) ON DELETE SET NULL",
            "artifact_path": "TEXT",
            "target_column": "TEXT",
        }.items():
            if column not in existing:
                db.execute(f"ALTER TABLE models ADD COLUMN {column} {definition}")
        prediction_columns = {row["name"] for row in db.execute("PRAGMA table_info(predictions)")}
        for column, definition in {"risk_score": "REAL", "probabilities_json": "TEXT NOT NULL DEFAULT '{}'"}.items():
            if column not in prediction_columns:
                db.execute(f"ALTER TABLE predictions ADD COLUMN {column} {definition}")

"""SQLite storage and safe read-only query helpers."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from typing import Any

import pandas as pd

from .config import BRANCHES, DB_PATH, FEATURES
from .data_generator import generate_students, write_csv

STUDENT_COLUMNS = [
    "student_id",
    "branch",
    "cgpa",
    "backlogs",
    "aptitude_score",
    "technical_score",
    "communication_score",
    "coding_score",
    "internships_count",
    "projects_count",
    "certifications_count",
    "hackathons_count",
    "mock_interviews",
    "placed",
    "salary_lpa",
    "company_tier",
    "hiring_role",
]

PREDICTION_COLUMNS = [
    "student_name",
    "branch",
    "cgpa",
    "backlogs",
    "aptitude_score",
    "technical_score",
    "communication_score",
    "coding_score",
    "internships_count",
    "projects_count",
    "certifications_count",
    "hackathons_count",
    "mock_interviews",
    "probability",
    "placed_prediction",
    "risk_band",
    "projected_salary_lpa",
    "top_action",
    "model_version",
]

STUDENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    student_id TEXT PRIMARY KEY,
    branch TEXT NOT NULL,
    cgpa REAL NOT NULL,
    backlogs INTEGER NOT NULL,
    aptitude_score INTEGER NOT NULL,
    technical_score INTEGER NOT NULL,
    communication_score INTEGER NOT NULL,
    coding_score INTEGER NOT NULL,
    internships_count INTEGER NOT NULL,
    projects_count INTEGER NOT NULL,
    certifications_count INTEGER NOT NULL,
    hackathons_count INTEGER NOT NULL,
    mock_interviews INTEGER NOT NULL,
    placed INTEGER NOT NULL CHECK (placed IN (0, 1)),
    salary_lpa REAL,
    company_tier TEXT,
    hiring_role TEXT
);
"""

PREDICTIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    student_name TEXT,
    branch TEXT NOT NULL,
    cgpa REAL NOT NULL,
    backlogs INTEGER NOT NULL,
    aptitude_score INTEGER NOT NULL,
    technical_score INTEGER NOT NULL,
    communication_score INTEGER NOT NULL,
    coding_score INTEGER NOT NULL,
    internships_count INTEGER NOT NULL,
    projects_count INTEGER NOT NULL,
    certifications_count INTEGER NOT NULL,
    hackathons_count INTEGER NOT NULL,
    mock_interviews INTEGER NOT NULL,
    probability REAL NOT NULL,
    placed_prediction INTEGER NOT NULL,
    risk_band TEXT NOT NULL,
    projected_salary_lpa REAL NOT NULL,
    top_action TEXT,
    model_version TEXT NOT NULL
);
"""


def _connect(read_only: bool = False) -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if read_only:
        uri = f"{DB_PATH.resolve().as_uri()}?mode=ro"
        return sqlite3.connect(uri, uri=True)
    return sqlite3.connect(DB_PATH)


def _to_python(value: Any) -> Any:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def init_database(force: bool = False) -> None:
    """Create tables and seed the students table when needed."""
    with closing(_connect()) as conn:
        conn.execute(STUDENTS_SCHEMA)
        conn.execute(PREDICTIONS_SCHEMA)
        conn.commit()

        count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        if force or count == 0:
            conn.execute("DELETE FROM students")
            df = generate_students()
            write_csv(df)
            placeholders = ", ".join("?" for _ in STUDENT_COLUMNS)
            insert_sql = f"INSERT INTO students ({', '.join(STUDENT_COLUMNS)}) VALUES ({placeholders})"
            records = [
                tuple(_to_python(value) for value in row)
                for row in df[STUDENT_COLUMNS].itertuples(index=False, name=None)
            ]
            conn.executemany(insert_sql, records)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_students_branch ON students(branch)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_students_placed ON students(placed)")
            conn.commit()


def load_students() -> pd.DataFrame:
    with closing(_connect(read_only=True)) as conn:
        return pd.read_sql_query("SELECT * FROM students ORDER BY student_id", conn)


def save_prediction(record: dict[str, Any]) -> int:
    payload = {"created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    payload.update({key: _to_python(record.get(key)) for key in PREDICTION_COLUMNS})
    columns = ["created_at"] + PREDICTION_COLUMNS
    placeholders = ", ".join("?" for _ in columns)
    sql = f"INSERT INTO predictions ({', '.join(columns)}) VALUES ({placeholders})"
    with closing(_connect()) as conn:
        cursor = conn.execute(sql, tuple(payload[key] for key in columns))
        conn.commit()
        return int(cursor.lastrowid)


def load_predictions(limit: int | None = 20) -> pd.DataFrame:
    columns = ["id", "created_at"] + PREDICTION_COLUMNS
    sql = f"SELECT {', '.join(columns)} FROM predictions ORDER BY id DESC"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    with closing(_connect(read_only=True)) as conn:
        return pd.read_sql_query(sql, conn)


def count_predictions() -> int:
    with closing(_connect(read_only=True)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])


def run_read_query(sql: str, max_rows: int = 500) -> pd.DataFrame:
    """Run a single read-only SELECT/WITH statement against the local database."""
    query = sql.strip()
    if not query:
        raise ValueError("Enter a SQL query to run.")
    if query.endswith(";"):
        query = query[:-1].strip()
    if ";" in query:
        raise ValueError("Run one SQL statement at a time.")
    first_word = query.split(maxsplit=1)[0].lower()
    if first_word not in {"select", "with"}:
        raise ValueError("Only SELECT or WITH queries are allowed. The studio is read-only.")

    with closing(_connect(read_only=True)) as conn:
        cursor = conn.execute(query)
        rows = cursor.fetchmany(max_rows + 1)
        columns = [item[0] for item in cursor.description] if cursor.description else []

    truncated = len(rows) > max_rows
    frame = pd.DataFrame(rows[:max_rows], columns=columns)
    if truncated:
        frame.attrs["truncated"] = True
    return frame


def table_counts() -> dict[str, int]:
    with closing(_connect(read_only=True)) as conn:
        students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        predictions = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    return {"students": int(students), "predictions": int(predictions)}


# --- Shared SQL snippets used by the SQL Studio -----------------------------

SQL_PRESETS: dict[str, str] = {
    "01 · Placement rate by branch": """SELECT
    branch,
    COUNT(*) AS students,
    SUM(placed) AS placed,
    ROUND(100.0 * AVG(placed), 1) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN placed = 1 THEN salary_lpa END), 2) AS avg_package_lpa
FROM students
GROUP BY branch
ORDER BY placement_rate_pct DESC;""",
    "02 · Internship impact": """SELECT
    internships_count,
    COUNT(*) AS students,
    ROUND(100.0 * AVG(placed), 1) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN placed = 1 THEN salary_lpa END), 2) AS avg_package_lpa
FROM students
GROUP BY internships_count
ORDER BY internships_count;""",
    "03 · Backlog penalty": """SELECT
    CASE
        WHEN backlogs = 0 THEN '0 backlogs'
        WHEN backlogs = 1 THEN '1 backlog'
        WHEN backlogs = 2 THEN '2 backlogs'
        ELSE '3+ backlogs'
    END AS backlog_group,
    COUNT(*) AS students,
    ROUND(100.0 * AVG(placed), 1) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN placed = 1 THEN salary_lpa END), 2) AS avg_package_lpa
FROM students
GROUP BY backlog_group
ORDER BY MIN(backlogs);""",
    "04 · Skill tier outcomes": """SELECT
    CASE
        WHEN coding_score >= 75 AND aptitude_score >= 70 THEN 'High skill'
        WHEN coding_score >= 55 OR aptitude_score >= 55 THEN 'Mid skill'
        ELSE 'Developing'
    END AS skill_tier,
    COUNT(*) AS students,
    ROUND(100.0 * AVG(placed), 1) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN placed = 1 THEN salary_lpa END), 2) AS avg_package_lpa
FROM students
GROUP BY skill_tier
ORDER BY placement_rate_pct DESC;""",
    "05 · Top hiring roles": """SELECT
    hiring_role,
    COUNT(*) AS hires,
    ROUND(AVG(salary_lpa), 2) AS avg_package_lpa,
    ROUND(MAX(salary_lpa), 1) AS top_package_lpa
FROM students
WHERE placed = 1
GROUP BY hiring_role
ORDER BY hires DESC;""",
    "06 · Saved predictions": """SELECT
    id,
    created_at,
    COALESCE(student_name, 'Unnamed student') AS student_name,
    branch,
    ROUND(probability * 100, 1) AS probability_pct,
    placed_prediction,
    risk_band,
    projected_salary_lpa
FROM predictions
ORDER BY id DESC
LIMIT 15;""",
}

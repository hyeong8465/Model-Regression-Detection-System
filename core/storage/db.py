import sqlite3
from pathlib import Path

from core.eval.models import CaseResult, DriftResult, RunResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    prompt_version TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    model_id TEXT NOT NULL,
    judge_model_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    overall_pass_rate REAL NOT NULL,
    error_rate REAL NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_results (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    case_id TEXT NOT NULL,
    status TEXT NOT NULL,
    category_match INTEGER,
    summary_score REAL,
    case_pass INTEGER,
    expected_category TEXT NOT NULL,
    actual_category TEXT,
    actual_summary TEXT,
    raw_output TEXT,
    latency_ms REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    error_message TEXT,
    PRIMARY KEY (run_id, case_id)
);

CREATE TABLE IF NOT EXISTS drift_metrics (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    metric_name TEXT NOT NULL,
    rolling_avg REAL NOT NULL,
    window_size INTEGER NOT NULL,
    PRIMARY KEY (run_id, metric_name)
);
"""


def init_db(db_path: str | Path) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_SCHEMA)
        conn.commit()
    finally:
        conn.close()


def _bool_or_none(value) -> bool | None:
    return None if value is None else bool(value)


def _row_to_case_result(row: sqlite3.Row) -> CaseResult:
    return CaseResult(
        case_id=row["case_id"],
        status=row["status"],
        category_match=_bool_or_none(row["category_match"]),
        summary_score=row["summary_score"],
        case_pass=_bool_or_none(row["case_pass"]),
        expected_category=row["expected_category"],
        actual_category=row["actual_category"],
        actual_summary=row["actual_summary"],
        raw_output=row["raw_output"],
        latency_ms=row["latency_ms"],
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        error_message=row["error_message"],
    )


def _load_case_results(conn: sqlite3.Connection, run_id: str) -> list[CaseResult]:
    rows = conn.execute(
        "SELECT * FROM case_results WHERE run_id = ? ORDER BY case_id", (run_id,)
    ).fetchall()
    return [_row_to_case_result(row) for row in rows]


def _row_to_run_result(conn: sqlite3.Connection, row: sqlite3.Row) -> RunResult:
    return RunResult(
        run_id=row["run_id"],
        prompt_version=row["prompt_version"],
        dataset_version=row["dataset_version"],
        model_id=row["model_id"],
        judge_model_id=row["judge_model_id"],
        timestamp=row["timestamp"],
        case_results=_load_case_results(conn, row["run_id"]),
        overall_pass_rate=row["overall_pass_rate"],
        error_rate=row["error_rate"],
    )


def save_run(
    db_path: str | Path, run: RunResult, status: str, drift: DriftResult | None
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO runs (
                run_id, prompt_version, dataset_version, model_id, judge_model_id,
                timestamp, overall_pass_rate, error_rate, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run.run_id,
                run.prompt_version,
                run.dataset_version,
                run.model_id,
                run.judge_model_id,
                run.timestamp,
                run.overall_pass_rate,
                run.error_rate,
                status,
            ),
        )
        conn.executemany(
            """
            INSERT INTO case_results (
                run_id, case_id, status, category_match, summary_score, case_pass,
                expected_category, actual_category, actual_summary, raw_output, latency_ms,
                input_tokens, output_tokens, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run.run_id,
                    case.case_id,
                    case.status,
                    case.category_match,
                    case.summary_score,
                    case.case_pass,
                    case.expected_category,
                    case.actual_category,
                    case.actual_summary,
                    case.raw_output,
                    case.latency_ms,
                    case.input_tokens,
                    case.output_tokens,
                    case.error_message,
                )
                for case in run.case_results
            ],
        )
        if drift is not None:
            conn.execute(
                """
                INSERT INTO drift_metrics (run_id, metric_name, rolling_avg, window_size)
                VALUES (?, ?, ?, ?)
                """,
                (run.run_id, "overall_pass_rate", drift.rolling_avg, drift.window_size),
            )
        conn.commit()
    finally:
        conn.close()


def get_latest_run(
    db_path: str | Path, dataset_version: str, exclude_run_id: str | None = None
) -> RunResult | None:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        if exclude_run_id is None:
            row = conn.execute(
                """
                SELECT * FROM runs WHERE dataset_version = ?
                ORDER BY timestamp DESC, rowid DESC LIMIT 1
                """,
                (dataset_version,),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT * FROM runs WHERE dataset_version = ? AND run_id != ?
                ORDER BY timestamp DESC, rowid DESC LIMIT 1
                """,
                (dataset_version, exclude_run_id),
            ).fetchone()
        if row is None:
            return None
        return _row_to_run_result(conn, row)
    finally:
        conn.close()


def get_last_n_runs(db_path: str | Path, dataset_version: str, n: int) -> list[RunResult]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT * FROM runs WHERE dataset_version = ?
            ORDER BY timestamp DESC, rowid DESC LIMIT ?
            """,
            (dataset_version, n),
        ).fetchall()
        results = [_row_to_run_result(conn, row) for row in rows]
        return list(reversed(results))
    finally:
        conn.close()

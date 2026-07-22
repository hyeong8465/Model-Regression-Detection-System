import sqlite3

from core.eval.models import CaseResult, DriftResult, RunResult
from core.storage.db import get_last_n_runs, get_latest_run, init_db, save_run


def _case_result(case_id="TC001", case_pass=True) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        status="scored",
        category_match=True,
        summary_score=4.0,
        case_pass=case_pass,
        expected_category="billing_inquiry",
        actual_category="billing_inquiry",
        actual_summary="summary",
        raw_output='{"category": "billing_inquiry", "summary": "summary"}',
        latency_ms=120.0,
        input_tokens=10,
        output_tokens=5,
        error_message=None,
    )


def _run_result(
    run_id,
    dataset_version="v1",
    timestamp="2026-07-20T00:00:00Z",
    overall_pass_rate=1.0,
) -> RunResult:
    return RunResult(
        run_id=run_id,
        prompt_version="v1",
        dataset_version=dataset_version,
        model_id="openai/gpt-4o-mini",
        judge_model_id="anthropic/claude-3.5-haiku",
        timestamp=timestamp,
        case_results=[_case_result()],
        overall_pass_rate=overall_pass_rate,
        error_rate=0.0,
    )


def test_save_and_get_latest_run_round_trips(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    run = _run_result("run-1")

    save_run(db_path, run, status="pass", drift=None)
    loaded = get_latest_run(db_path, dataset_version="v1")

    assert loaded is not None
    assert loaded.run_id == "run-1"
    assert loaded.overall_pass_rate == 1.0
    assert len(loaded.case_results) == 1
    assert loaded.case_results[0].case_id == "TC001"
    assert loaded.case_results[0].case_pass is True


def test_get_latest_run_returns_none_when_no_runs(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)

    assert get_latest_run(db_path, dataset_version="v1") is None


def test_get_latest_run_filters_by_dataset_version(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    save_run(
        db_path,
        _run_result("run-1", dataset_version="v1", timestamp="2026-07-20T00:00:00Z"),
        status="pass",
        drift=None,
    )
    save_run(
        db_path,
        _run_result("run-2", dataset_version="v2", timestamp="2026-07-20T01:00:00Z"),
        status="pass",
        drift=None,
    )

    loaded = get_latest_run(db_path, dataset_version="v1")

    assert loaded.run_id == "run-1"


def test_get_latest_run_picks_most_recent_by_timestamp(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    save_run(db_path, _run_result("run-1", timestamp="2026-07-20T00:00:00Z"), status="pass", drift=None)
    save_run(db_path, _run_result("run-2", timestamp="2026-07-20T02:00:00Z"), status="pass", drift=None)
    save_run(db_path, _run_result("run-3", timestamp="2026-07-20T01:00:00Z"), status="pass", drift=None)

    loaded = get_latest_run(db_path, dataset_version="v1")

    assert loaded.run_id == "run-2"


def test_get_latest_run_breaks_timestamp_ties_by_insertion_order(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    same_ts = "2026-07-20T00:00:00Z"
    save_run(db_path, _run_result("run-1", timestamp=same_ts), status="pass", drift=None)
    save_run(db_path, _run_result("run-2", timestamp=same_ts), status="pass", drift=None)
    save_run(db_path, _run_result("run-3", timestamp=same_ts), status="pass", drift=None)

    loaded = get_latest_run(db_path, dataset_version="v1")

    assert loaded.run_id == "run-3"  # 동일 timestamp면 나중에 저장된 쪽(rowid가 큰 쪽)


def test_get_latest_run_excludes_given_run_id(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    save_run(db_path, _run_result("run-1", timestamp="2026-07-20T00:00:00Z"), status="pass", drift=None)
    save_run(db_path, _run_result("run-2", timestamp="2026-07-20T01:00:00Z"), status="pass", drift=None)

    loaded = get_latest_run(db_path, dataset_version="v1", exclude_run_id="run-2")

    assert loaded.run_id == "run-1"


def test_get_last_n_runs_returns_oldest_to_newest(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    timestamps = ["2026-07-18T00:00:00Z", "2026-07-19T00:00:00Z", "2026-07-20T00:00:00Z"]
    for i, ts in enumerate(timestamps):
        save_run(db_path, _run_result(f"run-{i}", timestamp=ts), status="pass", drift=None)

    loaded = get_last_n_runs(db_path, dataset_version="v1", n=2)

    assert [r.run_id for r in loaded] == ["run-1", "run-2"]


def test_get_last_n_runs_returns_fewer_than_n_when_not_enough_history(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    save_run(db_path, _run_result("run-1"), status="pass", drift=None)

    loaded = get_last_n_runs(db_path, dataset_version="v1", n=7)

    assert [r.run_id for r in loaded] == ["run-1"]


def test_save_run_persists_drift_metrics(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    run = _run_result("run-1")
    drift = DriftResult(rolling_avg=0.85, window_size=7, is_drifting=True)

    save_run(db_path, run, status="warning", drift=drift)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM drift_metrics WHERE run_id = ?", ("run-1",)
    ).fetchone()
    conn.close()

    assert row["metric_name"] == "overall_pass_rate"
    assert row["rolling_avg"] == 0.85
    assert row["window_size"] == 7


def test_save_run_without_drift_writes_no_drift_row(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    save_run(db_path, _run_result("run-1"), status="baseline", drift=None)

    conn = sqlite3.connect(db_path)
    count = conn.execute(
        "SELECT COUNT(*) FROM drift_metrics WHERE run_id = ?", ("run-1",)
    ).fetchone()[0]
    conn.close()

    assert count == 0


def test_error_case_result_round_trips_with_null_fields(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    error_case = CaseResult(
        case_id="TC002",
        status="error",
        category_match=None,
        summary_score=None,
        case_pass=None,
        expected_category="technical_issue",
        actual_category=None,
        actual_summary=None,
        raw_output=None,
        latency_ms=None,
        input_tokens=None,
        output_tokens=None,
        error_message="LLM call failed after 3 retries",
    )
    run = RunResult(
        run_id="run-err",
        prompt_version="v1",
        dataset_version="v1",
        model_id="openai/gpt-4o-mini",
        judge_model_id="anthropic/claude-3.5-haiku",
        timestamp="2026-07-20T00:00:00Z",
        case_results=[error_case],
        overall_pass_rate=0.0,
        error_rate=1.0,
    )

    save_run(db_path, run, status="inconclusive", drift=None)
    loaded = get_latest_run(db_path, dataset_version="v1")

    assert loaded.case_results[0].status == "error"
    assert loaded.case_results[0].category_match is None
    assert loaded.case_results[0].error_message == "LLM call failed after 3 retries"


def test_init_db_is_idempotent(tmp_path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    init_db(db_path)  # 두 번 호출해도 에러 없어야 함

    save_run(db_path, _run_result("run-1"), status="pass", drift=None)
    assert get_latest_run(db_path, dataset_version="v1") is not None

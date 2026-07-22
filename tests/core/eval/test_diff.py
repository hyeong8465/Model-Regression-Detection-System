import pytest

from core.eval.diff import compare_runs, compute_drift
from core.eval.models import CaseResult, DriftResult, RunResult


def _case(case_id, expected_category, case_pass, status="scored"):
    return CaseResult(
        case_id=case_id,
        status=status,
        category_match=case_pass,
        summary_score=4.0 if case_pass else 2.0,
        case_pass=case_pass,
        expected_category=expected_category,
        actual_category=expected_category if case_pass else "product_inquiry",
        actual_summary="summary",
        raw_output="{}",
        latency_ms=100.0,
        input_tokens=10,
        output_tokens=5,
        error_message=None if status == "scored" else "boom",
    )


def _run(run_id, cases, error_rate=0.0, overall_pass_rate=None):
    total = len(cases)
    passes = sum(1 for c in cases if c.case_pass)
    computed_rate = passes / total if total else 0.0
    return RunResult(
        run_id=run_id,
        prompt_version="v1",
        dataset_version="v1",
        model_id="openai/gpt-4o-mini",
        judge_model_id="anthropic/claude-3.5-haiku",
        timestamp="2026-07-20T00:00:00Z",
        case_results=cases,
        overall_pass_rate=overall_pass_rate if overall_pass_rate is not None else computed_rate,
        error_rate=error_rate,
    )


THRESHOLDS = dict(warning_threshold=0.03, critical_threshold=0.08, error_rate_threshold=0.10)


def test_compare_runs_with_no_baseline_returns_baseline_status():
    current = _run("run-1", [_case("TC001", "billing_inquiry", True)])

    result = compare_runs(current, None, **THRESHOLDS)

    assert result.status == "baseline"
    assert result.is_baseline is True
    assert result.baseline_run_id is None
    assert result.pass_rate_delta is None
    assert result.per_category_delta is None
    assert result.regressions == []
    assert result.improvements == []


def test_compare_runs_high_error_rate_is_inconclusive_even_with_baseline():
    baseline = _run("run-1", [_case("TC001", "billing_inquiry", True)])
    current = _run("run-2", [_case("TC001", "billing_inquiry", True)], error_rate=0.15)

    result = compare_runs(current, baseline, **THRESHOLDS)

    assert result.status == "inconclusive"
    assert result.pass_rate_delta is not None


def test_compare_runs_small_delta_is_pass():
    baseline = _run("run-1", [_case(f"TC{i:03d}", "billing_inquiry", True) for i in range(100)])
    current = _run(
        "run-2", [_case(f"TC{i:03d}", "billing_inquiry", i != 0) for i in range(100)]
    )

    result = compare_runs(current, baseline, **THRESHOLDS)

    assert result.status == "pass"
    assert result.pass_rate_delta == pytest.approx(-0.01)


def test_compare_runs_delta_over_warning_threshold_is_warning():
    baseline = _run("run-1", [_case(f"TC{i:03d}", "billing_inquiry", True) for i in range(100)])
    current = _run(
        "run-2", [_case(f"TC{i:03d}", "billing_inquiry", i >= 5) for i in range(100)]
    )

    result = compare_runs(current, baseline, **THRESHOLDS)

    assert result.status == "warning"


def test_compare_runs_delta_over_critical_threshold_is_critical():
    baseline = _run("run-1", [_case(f"TC{i:03d}", "billing_inquiry", True) for i in range(100)])
    current = _run(
        "run-2", [_case(f"TC{i:03d}", "billing_inquiry", i >= 10) for i in range(100)]
    )

    result = compare_runs(current, baseline, **THRESHOLDS)

    assert result.status == "critical"


def test_compare_runs_computes_per_category_delta():
    baseline = _run(
        "run-1",
        [
            _case("TC001", "billing_inquiry", True),
            _case("TC002", "billing_inquiry", True),
            _case("TC003", "technical_issue", True),
        ],
    )
    current = _run(
        "run-2",
        [
            _case("TC001", "billing_inquiry", True),
            _case("TC002", "billing_inquiry", False),
            _case("TC003", "technical_issue", True),
        ],
    )

    result = compare_runs(current, baseline, **THRESHOLDS)

    assert result.per_category_delta["billing_inquiry"] == pytest.approx(-0.5)
    assert result.per_category_delta["technical_issue"] == pytest.approx(0.0)


def test_compare_runs_detects_regressions_and_improvements():
    baseline = _run(
        "run-1",
        [
            _case("TC001", "billing_inquiry", True),
            _case("TC002", "billing_inquiry", False),
            _case("TC003", "billing_inquiry", True),
        ],
    )
    current = _run(
        "run-2",
        [
            _case("TC001", "billing_inquiry", False),
            _case("TC002", "billing_inquiry", True),
            _case("TC003", "billing_inquiry", True),
        ],
    )

    result = compare_runs(current, baseline, **THRESHOLDS)

    assert result.regressions == ["TC001"]
    assert result.improvements == ["TC002"]


def test_compare_runs_treats_error_case_as_non_pass_for_regression():
    baseline = _run("run-1", [_case("TC001", "billing_inquiry", True)])
    error_case = _case("TC001", "billing_inquiry", False, status="error")
    current = _run("run-2", [error_case], error_rate=1.0)

    result = compare_runs(
        current, baseline, warning_threshold=0.03, critical_threshold=0.08, error_rate_threshold=1.0
    )

    assert result.regressions == ["TC001"]


def test_compare_runs_passes_through_drift():
    current = _run("run-1", [_case("TC001", "billing_inquiry", True)])
    drift = DriftResult(rolling_avg=0.85, window_size=7, is_drifting=True)

    result = compare_runs(current, None, drift=drift, **THRESHOLDS)

    assert result.drift == drift


def test_compute_drift_averages_pass_rates_across_window():
    window = [
        _run("run-1", [_case("TC001", "billing_inquiry", True)], overall_pass_rate=1.0),
        _run("run-2", [_case("TC001", "billing_inquiry", True)], overall_pass_rate=0.8),
    ]

    drift = compute_drift(window, drift_floor=0.90)

    assert drift.rolling_avg == pytest.approx(0.9)
    assert drift.window_size == 2
    assert drift.is_drifting is False


def test_compute_drift_flags_drifting_when_below_floor():
    window = [
        _run("run-1", [_case("TC001", "billing_inquiry", True)], overall_pass_rate=0.80),
        _run("run-2", [_case("TC001", "billing_inquiry", True)], overall_pass_rate=0.82),
    ]

    drift = compute_drift(window, drift_floor=0.90)

    assert drift.is_drifting is True

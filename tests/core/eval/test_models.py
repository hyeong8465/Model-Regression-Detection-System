import pytest
from pydantic import ValidationError

from core.eval.models import CaseResult, ComparisonResult, DriftResult, RunResult


def test_case_result_accepts_scored_case():
    case = CaseResult(
        case_id="TC001",
        status="scored",
        category_match=True,
        summary_score=4.5,
        case_pass=True,
        expected_category="billing_inquiry",
        actual_category="billing_inquiry",
        actual_summary="summary text",
        raw_output='{"category": "billing_inquiry", "summary": "summary text"}',
        latency_ms=120.0,
        input_tokens=50,
        output_tokens=20,
        error_message=None,
    )

    assert case.status == "scored"
    assert case.case_pass is True


def test_case_result_accepts_error_case_with_null_fields():
    case = CaseResult(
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

    assert case.status == "error"
    assert case.error_message == "LLM call failed after 3 retries"


def test_case_result_rejects_invalid_status():
    with pytest.raises(ValidationError):
        CaseResult(
            case_id="TC003",
            status="not-a-real-status",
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
            error_message=None,
        )


def test_case_result_requires_expected_category():
    with pytest.raises(ValidationError):
        CaseResult(
            case_id="TC001",
            status="scored",
            category_match=True,
            summary_score=4.5,
            case_pass=True,
            actual_category="billing_inquiry",
            actual_summary="summary text",
            raw_output='{"category": "billing_inquiry", "summary": "summary text"}',
            latency_ms=120.0,
            input_tokens=50,
            output_tokens=20,
            error_message=None,
        )


def _case(case_id="TC001", case_pass=True):
    return CaseResult(
        case_id=case_id,
        status="scored",
        category_match=case_pass,
        summary_score=4.0,
        case_pass=case_pass,
        expected_category="billing_inquiry",
        actual_category="billing_inquiry",
        actual_summary="summary",
        raw_output="{}",
        latency_ms=100.0,
        input_tokens=10,
        output_tokens=5,
        error_message=None,
    )


def test_run_result_holds_case_results():
    run = RunResult(
        run_id="run-1",
        prompt_version="v1",
        dataset_version="v1",
        model_id="openai/gpt-4o-mini",
        judge_model_id="anthropic/claude-3.5-haiku",
        timestamp="2026-07-20T00:00:00Z",
        case_results=[_case()],
        overall_pass_rate=1.0,
        error_rate=0.0,
    )

    assert len(run.case_results) == 1
    assert run.overall_pass_rate == 1.0


def test_drift_result_fields():
    drift = DriftResult(rolling_avg=0.85, window_size=7, is_drifting=True)

    assert drift.window_size == 7
    assert drift.is_drifting is True


def test_comparison_result_accepts_baseline_status():
    comparison = ComparisonResult(
        current_run_id="run-1",
        baseline_run_id=None,
        is_baseline=True,
        overall_pass_rate=0.9,
        pass_rate_delta=None,
        per_category_delta=None,
        regressions=[],
        improvements=[],
        status="baseline",
        error_rate=0.0,
        drift=None,
    )

    assert comparison.status == "baseline"
    assert comparison.is_baseline is True


def test_comparison_result_rejects_invalid_status():
    with pytest.raises(ValidationError):
        ComparisonResult(
            current_run_id="run-1",
            baseline_run_id="run-0",
            is_baseline=False,
            overall_pass_rate=0.9,
            pass_rate_delta=0.01,
            per_category_delta={},
            regressions=[],
            improvements=[],
            status="not-a-real-status",
            error_rate=0.0,
            drift=None,
        )

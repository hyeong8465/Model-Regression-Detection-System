from core.eval.models import CaseResult, ComparisonResult, RunResult
from core.report.report import generate_html_report


def _case(
    case_id, expected_category, actual_category, category_match, summary_score, case_pass,
    raw_output,
):
    return CaseResult(
        case_id=case_id,
        status="scored",
        category_match=category_match,
        summary_score=summary_score,
        case_pass=case_pass,
        expected_category=expected_category,
        actual_category=actual_category,
        actual_summary="a summary",
        raw_output=raw_output,
        latency_ms=120.0,
        input_tokens=10,
        output_tokens=5,
        error_message=None,
    )


def _run(run_id, cases, pass_rate=1.0, prompt_version="v1", model_id="openai/gpt-4o-mini"):
    return RunResult(
        run_id=run_id,
        prompt_version=prompt_version,
        dataset_version="v1",
        model_id=model_id,
        judge_model_id="anthropic/claude-3.5-haiku",
        timestamp="2026-07-23T00:00:00Z",
        case_results=cases,
        overall_pass_rate=pass_rate,
        error_rate=0.0,
    )


def _comparison(
    current_run_id="run-2",
    baseline_run_id="run-1",
    is_baseline=False,
    overall_pass_rate=0.9,
    pass_rate_delta=0.01,
    per_category_delta=None,
    regressions=None,
    improvements=None,
    status="pass",
    error_rate=0.0,
    drift=None,
):
    return ComparisonResult(
        current_run_id=current_run_id,
        baseline_run_id=baseline_run_id,
        is_baseline=is_baseline,
        overall_pass_rate=overall_pass_rate,
        pass_rate_delta=pass_rate_delta,
        per_category_delta=per_category_delta,
        regressions=regressions or [],
        improvements=improvements or [],
        status=status,
        error_rate=error_rate,
        drift=drift,
    )


def test_generate_html_report_includes_status_and_pass_rate():
    cases = [_case("TC001", "billing_inquiry", "billing_inquiry", True, 4.0, True, "{}")]
    run = _run("run-2", cases)
    comparison = _comparison(status="warning", overall_pass_rate=0.87, pass_rate_delta=-0.04)

    html_out = generate_html_report(comparison, [run], drift_floor=0.90)

    assert "WARNING" in html_out
    assert "87.0%" in html_out
    assert "-4.0%" in html_out


def test_generate_html_report_baseline_shows_na_delta():
    cases = [_case("TC001", "billing_inquiry", "billing_inquiry", True, 4.0, True, "{}")]
    run = _run("run-1", cases)
    comparison = _comparison(
        baseline_run_id=None, is_baseline=True, pass_rate_delta=None, status="baseline"
    )

    html_out = generate_html_report(comparison, [run], drift_floor=0.90)

    assert "N/A" in html_out
    assert "BASELINE" in html_out


def test_generate_html_report_lists_regressions_and_improvements():
    cases = [_case("TC001", "billing_inquiry", "billing_inquiry", True, 4.0, True, "{}")]
    run = _run("run-2", cases)
    comparison = _comparison(regressions=["TC005"], improvements=["TC010"])

    html_out = generate_html_report(comparison, [run], drift_floor=0.90)

    assert "TC005" in html_out
    assert "TC010" in html_out
    assert "regression" in html_out
    assert "improvement" in html_out


def test_generate_html_report_includes_category_deltas():
    cases = [_case("TC001", "billing_inquiry", "billing_inquiry", True, 4.0, True, "{}")]
    run = _run("run-2", cases)
    comparison = _comparison(
        per_category_delta={"billing_inquiry": -0.05, "technical_issue": 0.02}
    )

    html_out = generate_html_report(comparison, [run], drift_floor=0.90)

    assert "billing_inquiry" in html_out
    assert "-5.0%" in html_out
    assert "technical_issue" in html_out
    assert "+2.0%" in html_out


def test_generate_html_report_includes_all_cases_with_raw_output():
    cases = [
        _case(f"TC{i:03d}", "billing_inquiry", "billing_inquiry", True, 4.0, True, f"raw-{i}")
        for i in range(3)
    ]
    run = _run("run-2", cases)
    comparison = _comparison()

    html_out = generate_html_report(comparison, [run], drift_floor=0.90)

    assert "All 3 cases" in html_out
    for i in range(3):
        assert f"raw-{i}" in html_out
        assert f"TC{i:03d}" in html_out


def test_generate_html_report_escapes_raw_output_to_prevent_html_injection():
    cases = [
        _case(
            "TC001", "billing_inquiry", "billing_inquiry", True, 4.0, True,
            raw_output="<script>alert(1)</script>",
        )
    ]
    run = _run("run-2", cases)
    comparison = _comparison()

    html_out = generate_html_report(comparison, [run], drift_floor=0.90)

    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;" in html_out


def test_generate_html_report_uses_last_trend_run_as_current():
    old_cases = [
        _case("OLD001", "billing_inquiry", "billing_inquiry", True, 4.0, True, "old-raw")
    ]
    new_cases = [
        _case("NEW001", "billing_inquiry", "billing_inquiry", True, 4.0, True, "new-raw")
    ]
    old_run = _run("run-1", old_cases)
    new_run = _run("run-2", new_cases)
    comparison = _comparison(current_run_id="run-2")

    html_out = generate_html_report(comparison, [old_run, new_run], drift_floor=0.90)

    assert "NEW001" in html_out
    assert "new-raw" in html_out
    assert "OLD001" not in html_out


def test_generate_html_report_embeds_trend_svg_chart():
    cases = [_case("TC001", "billing_inquiry", "billing_inquiry", True, 4.0, True, "{}")]
    run = _run("run-2", cases)
    comparison = _comparison()

    html_out = generate_html_report(comparison, [run], drift_floor=0.90)

    assert "<svg" in html_out and "</svg>" in html_out

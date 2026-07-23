import pytest
import requests

from core.alerting.errors import PRCommentError
from core.alerting.pr_comment import PRCommenter, build_pr_comment
from core.eval.models import ComparisonResult, DriftResult


def _comparison(
    status="pass",
    pass_rate_delta=0.01,
    overall_pass_rate=0.9,
    error_rate=0.0,
    regressions=None,
    improvements=None,
    drift=None,
    per_category_delta=None,
    baseline_run_id="run-1",
    is_baseline=False,
):
    return ComparisonResult(
        current_run_id="run-2",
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


def test_build_pr_comment_includes_status_and_metrics_table():
    comparison = _comparison(
        status="warning", overall_pass_rate=0.87, pass_rate_delta=-0.04, error_rate=0.02
    )

    text = build_pr_comment(comparison)

    assert "⚠️" in text
    assert "WARNING" in text
    assert "87.0%" in text
    assert "-4.0%" in text
    assert "2.0%" in text
    assert "run-1" in text


def test_build_pr_comment_baseline_shows_na_and_no_baseline_run():
    comparison = _comparison(
        status="baseline", pass_rate_delta=None, is_baseline=True, baseline_run_id=None
    )

    text = build_pr_comment(comparison)

    assert "🆕" in text
    assert "N/A (baseline)" in text
    assert "N/A |" in text


def test_build_pr_comment_lists_regressions_and_improvements():
    comparison = _comparison(
        status="critical", regressions=["TC005"], improvements=["TC010", "TC011"]
    )

    text = build_pr_comment(comparison)

    assert "**Regressions (1)**" in text
    assert "`TC005`" in text
    assert "**Improvements (2)**" in text
    assert "`TC010`" in text
    assert "`TC011`" in text


def test_build_pr_comment_includes_drift_row_with_floor_warning():
    drift = DriftResult(rolling_avg=0.85, window_size=7, is_drifting=True)
    comparison = _comparison(status="warning", drift=drift)

    text = build_pr_comment(comparison)

    assert "Drift (7-run avg)" in text
    assert "85.0%" in text
    assert "below floor" in text


def test_build_pr_comment_includes_category_delta_table():
    comparison = _comparison(
        per_category_delta={"billing_inquiry": -0.05, "technical_issue": 0.02}
    )

    text = build_pr_comment(comparison)

    assert "| Category | Δ pass rate |" in text
    assert "| billing_inquiry | -5.0% |" in text
    assert "| technical_issue | +2.0% |" in text


def test_post_sends_comment_to_correct_url_and_succeeds_on_2xx(mocker):
    mock_response = mocker.Mock(ok=True)
    mock_post = mocker.patch(
        "core.alerting.pr_comment.requests.post", return_value=mock_response
    )
    commenter = PRCommenter(token="ghp_faketoken")

    commenter.post(repo="acme/model-regression-detector", pr_number=42, body="hello")

    mock_post.assert_called_once_with(
        "https://api.github.com/repos/acme/model-regression-detector/issues/42/comments",
        json={"body": "hello"},
        headers={
            "Authorization": "Bearer ghp_faketoken",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        timeout=10,
    )


def test_post_raises_pr_comment_error_on_non_2xx(mocker):
    mock_response = mocker.Mock(ok=False, status_code=404, text="not found")
    mocker.patch("core.alerting.pr_comment.requests.post", return_value=mock_response)
    commenter = PRCommenter(token="ghp_faketoken")

    with pytest.raises(PRCommentError, match="404"):
        commenter.post(repo="acme/model-regression-detector", pr_number=42, body="hello")


def test_post_raises_pr_comment_error_on_request_exception(mocker):
    mocker.patch(
        "core.alerting.pr_comment.requests.post",
        side_effect=requests.RequestException("timeout"),
    )
    commenter = PRCommenter(token="ghp_faketoken")

    with pytest.raises(PRCommentError, match="timeout"):
        commenter.post(repo="acme/model-regression-detector", pr_number=42, body="hello")

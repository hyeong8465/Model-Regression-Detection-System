import pytest
import requests

from core.alerting.errors import NotificationError
from core.alerting.notification import NotificationSender, build_notification_message
from core.eval.models import ComparisonResult, DriftResult, RunResult


def _run(run_id="run-2", prompt_version="v2", model_id="openai/gpt-4o-mini"):
    return RunResult(
        run_id=run_id,
        prompt_version=prompt_version,
        dataset_version="v1",
        model_id=model_id,
        judge_model_id="anthropic/claude-3.5-haiku",
        timestamp="2026-07-23T00:00:00Z",
        case_results=[],
        overall_pass_rate=0.9,
        error_rate=0.0,
    )


def _comparison(
    status="pass",
    pass_rate_delta=0.01,
    overall_pass_rate=0.9,
    error_rate=0.0,
    regressions=None,
    improvements=None,
    drift=None,
    baseline_run_id="run-1",
    is_baseline=False,
):
    return ComparisonResult(
        current_run_id="run-2",
        baseline_run_id=baseline_run_id,
        is_baseline=is_baseline,
        overall_pass_rate=overall_pass_rate,
        pass_rate_delta=pass_rate_delta,
        per_category_delta=None,
        regressions=regressions or [],
        improvements=improvements or [],
        status=status,
        error_rate=error_rate,
        drift=drift,
    )


def test_build_notification_message_pass_status_includes_emoji_and_metrics():
    comparison = _comparison(status="pass", overall_pass_rate=0.92, pass_rate_delta=0.01)
    current = _run()

    message = build_notification_message(comparison, current)

    text = message["blocks"][0]["text"]["text"]
    assert "✅" in text
    assert "PASS" in text
    assert "92.0%" in text
    assert "+1.0%" in text
    assert "run-2" in text
    assert "v2" in text


def test_build_notification_message_baseline_shows_na_delta():
    comparison = _comparison(
        status="baseline", pass_rate_delta=None, is_baseline=True, baseline_run_id=None
    )
    current = _run()

    message = build_notification_message(comparison, current)

    text = message["blocks"][0]["text"]["text"]
    assert "🆕" in text
    assert "N/A (baseline)" in text


def test_build_notification_message_includes_regressions_and_improvements():
    comparison = _comparison(
        status="critical", regressions=["TC005", "TC012"], improvements=["TC020"]
    )
    current = _run()

    message = build_notification_message(comparison, current)

    text = message["blocks"][0]["text"]["text"]
    assert "🚨" in text
    assert "regressions (2): TC005, TC012" in text
    assert "improvements (1): TC020" in text


def test_build_notification_message_warns_when_drift_is_drifting():
    drift = DriftResult(rolling_avg=0.85, window_size=7, is_drifting=True)
    comparison = _comparison(status="warning", drift=drift)
    current = _run()

    message = build_notification_message(comparison, current)

    text = message["blocks"][0]["text"]["text"]
    assert "drift" in text
    assert "85.0%" in text


def test_build_notification_message_omits_drift_line_when_not_drifting():
    drift = DriftResult(rolling_avg=0.95, window_size=7, is_drifting=False)
    comparison = _comparison(status="pass", drift=drift)
    current = _run()

    message = build_notification_message(comparison, current)

    text = message["blocks"][0]["text"]["text"]
    assert "drift" not in text


def test_send_posts_message_and_succeeds_on_2xx(mocker):
    mock_response = mocker.Mock(ok=True)
    mock_post = mocker.patch(
        "core.alerting.notification.requests.post", return_value=mock_response
    )
    sender = NotificationSender(webhook_url="https://hooks.slack.example/T000/B000/xxx")

    sender.send({"blocks": []})

    mock_post.assert_called_once_with(
        "https://hooks.slack.example/T000/B000/xxx", json={"blocks": []}, timeout=10
    )


def test_send_raises_notification_error_on_non_2xx(mocker):
    mock_response = mocker.Mock(ok=False, status_code=500, text="server error")
    mocker.patch("core.alerting.notification.requests.post", return_value=mock_response)
    sender = NotificationSender(webhook_url="https://hooks.slack.example/T000/B000/xxx")

    with pytest.raises(NotificationError, match="500"):
        sender.send({"blocks": []})


def test_send_raises_notification_error_on_request_exception(mocker):
    mocker.patch(
        "core.alerting.notification.requests.post",
        side_effect=requests.RequestException("timeout"),
    )
    sender = NotificationSender(webhook_url="https://hooks.slack.example/T000/B000/xxx")

    with pytest.raises(NotificationError, match="timeout"):
        sender.send({"blocks": []})

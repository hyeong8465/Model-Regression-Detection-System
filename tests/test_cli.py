import argparse

import pytest

import cli
from core.alerting.errors import NotificationError, PRCommentError
from core.eval.models import ComparisonResult, RunResult


def _run(run_id="run-2", prompt_version="v1", model_id="openai/gpt-4o-mini"):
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


def _comparison(status="pass", run_id="run-2"):
    return ComparisonResult(
        current_run_id=run_id,
        baseline_run_id="run-1",
        is_baseline=False,
        overall_pass_rate=0.9,
        pass_rate_delta=0.01,
        per_category_delta=None,
        regressions=[],
        improvements=[],
        status=status,
        error_rate=0.0,
        drift=None,
    )


def _make_args(reports_dir):
    return argparse.Namespace(
        prompt_path="prompts/v1.yaml",
        dataset_path="golden_dataset/v1.json",
        db_path="results/eval.db",
        reports_dir=str(reports_dir),
    )


def _setup_common_mocks(mocker, status="pass", run_id="run-2"):
    """Mocks every collaborator run_command() calls. run_evaluation is an async
    function in core.eval.runner; mocker.patch auto-detects this (Python 3.8+
    unittest.mock behavior) and installs an AsyncMock, so `await`ing/`asyncio.run`ing
    the mocked call works without any extra setup."""
    client_mock = mocker.Mock()
    load_client_mock = mocker.patch("cli.load_client_from_env", return_value=client_mock)

    judge_client_mock = mocker.Mock()
    load_judge_client_mock = mocker.patch("cli.load_judge_client_from_env", return_value=judge_client_mock)

    mocker.patch(
        "cli.load_thresholds_from_env",
        return_value=mocker.Mock(
            warning_threshold=0.03,
            critical_threshold=0.08,
            drift_floor=0.90,
            error_rate_threshold=0.10,
        ),
    )

    prompt_config_mock = mocker.Mock()
    load_prompt_config_mock = mocker.patch("cli.load_prompt_config", return_value=prompt_config_mock)

    dataset_mock = []
    load_dataset_mock = mocker.patch("cli.load_golden_dataset", return_value=dataset_mock)

    init_db_mock = mocker.patch("cli.init_db")
    comparison = _comparison(status=status, run_id=run_id)
    run_evaluation_mock = mocker.patch("cli.run_evaluation", return_value=comparison)
    current_run = _run(run_id=run_id)
    get_last_n_runs_mock = mocker.patch("cli.get_last_n_runs", return_value=[current_run])
    generate_html_report_mock = mocker.patch(
        "cli.generate_html_report", return_value="<html>report</html>"
    )
    return {
        "init_db": init_db_mock,
        "run_evaluation": run_evaluation_mock,
        "get_last_n_runs": get_last_n_runs_mock,
        "generate_html_report": generate_html_report_mock,
        "comparison": comparison,
        "current_run": current_run,
        "prompt_config": prompt_config_mock,
        "dataset": dataset_mock,
        "client": client_mock,
        "judge_client": judge_client_mock,
    }


def _clear_alerting_env(monkeypatch):
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("PR_NUMBER", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)


def test_parse_args_run_defaults():
    args = cli.parse_args(["run"])
    assert args.command == "run"
    assert args.prompt_path == "prompts/v1.yaml"
    assert args.dataset_path == "golden_dataset/v1.json"
    assert args.db_path == "results/eval.db"
    assert args.reports_dir == "results/reports"


def test_run_command_returns_zero_for_pass_status(tmp_path, mocker, monkeypatch):
    _clear_alerting_env(monkeypatch)
    _setup_common_mocks(mocker, status="pass")
    args = _make_args(tmp_path / "reports")

    result = cli.run_command(args)

    assert result == 0


@pytest.mark.parametrize("status", ["critical", "inconclusive"])
def test_run_command_returns_one_for_blocking_status(tmp_path, mocker, monkeypatch, status):
    _clear_alerting_env(monkeypatch)
    _setup_common_mocks(mocker, status=status)
    args = _make_args(tmp_path / "reports")

    result = cli.run_command(args)

    assert result == 1


@pytest.mark.parametrize("status", ["warning", "baseline"])
def test_run_command_returns_zero_for_non_blocking_status(tmp_path, mocker, monkeypatch, status):
    _clear_alerting_env(monkeypatch)
    _setup_common_mocks(mocker, status=status)
    args = _make_args(tmp_path / "reports")

    result = cli.run_command(args)

    assert result == 0


def test_run_command_calls_run_evaluation_with_correct_args(tmp_path, mocker, monkeypatch):
    _clear_alerting_env(monkeypatch)
    mocks = _setup_common_mocks(mocker, status="pass")
    args = _make_args(tmp_path / "reports")

    cli.run_command(args)

    mocks["init_db"].assert_called_once_with("results/eval.db")
    mocks["run_evaluation"].assert_called_once()
    call_args = mocks["run_evaluation"].call_args[0]
    # Verify first four arguments are in correct order and are the exact mocked objects
    assert call_args[0] is mocks["prompt_config"]
    assert call_args[1] is mocks["dataset"]
    assert call_args[2] is mocks["client"]
    assert call_args[3] is mocks["judge_client"]
    # Verify remaining arguments
    assert call_args[4] == "results/eval.db"
    assert call_args[5] == "v1"
    assert call_args[6:10] == (0.03, 0.08, 0.90, 0.10)


def test_run_command_fetches_trend_window_after_saving(tmp_path, mocker, monkeypatch):
    _clear_alerting_env(monkeypatch)
    mocks = _setup_common_mocks(mocker, status="pass")
    args = _make_args(tmp_path / "reports")

    cli.run_command(args)

    mocks["get_last_n_runs"].assert_called_once_with("results/eval.db", "v1", n=7)


def test_run_command_generates_report_with_trend_runs_and_drift_floor(tmp_path, mocker, monkeypatch):
    _clear_alerting_env(monkeypatch)
    mocks = _setup_common_mocks(mocker, status="pass")
    args = _make_args(tmp_path / "reports")

    cli.run_command(args)

    mocks["generate_html_report"].assert_called_once_with(
        mocks["comparison"], [mocks["current_run"]], 0.90
    )


def test_run_command_writes_html_report_to_expected_path(tmp_path, mocker, monkeypatch):
    _clear_alerting_env(monkeypatch)
    reports_dir = tmp_path / "reports"
    _setup_common_mocks(mocker, status="pass", run_id="run-42")
    args = _make_args(reports_dir)

    cli.run_command(args)

    report_file = reports_dir / "report_run-42.html"
    assert report_file.exists()
    assert report_file.read_text(encoding="utf-8") == "<html>report</html>"


def test_run_command_sends_slack_notification_when_webhook_url_set(tmp_path, mocker, monkeypatch):
    _clear_alerting_env(monkeypatch)
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.example/xxx")
    _setup_common_mocks(mocker, status="pass")
    mocker.patch("cli.build_notification_message", return_value={"blocks": []})
    mock_sender_cls = mocker.patch("cli.NotificationSender")
    args = _make_args(tmp_path / "reports")

    cli.run_command(args)

    mock_sender_cls.assert_called_once_with("https://hooks.slack.example/xxx")
    mock_sender_cls.return_value.send.assert_called_once_with({"blocks": []})


def test_run_command_skips_slack_notification_when_webhook_url_not_set(tmp_path, mocker, monkeypatch):
    _clear_alerting_env(monkeypatch)
    _setup_common_mocks(mocker, status="pass")
    mock_sender_cls = mocker.patch("cli.NotificationSender")
    args = _make_args(tmp_path / "reports")

    cli.run_command(args)

    mock_sender_cls.assert_not_called()


def test_run_command_continues_when_slack_notification_fails(tmp_path, mocker, monkeypatch):
    _clear_alerting_env(monkeypatch)
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.example/xxx")
    _setup_common_mocks(mocker, status="pass")
    mocker.patch("cli.build_notification_message", return_value={"blocks": []})
    mock_sender_cls = mocker.patch("cli.NotificationSender")
    mock_sender_cls.return_value.send.side_effect = NotificationError("webhook down")
    args = _make_args(tmp_path / "reports")

    result = cli.run_command(args)

    assert result == 0


def test_run_command_posts_pr_comment_when_github_env_set(tmp_path, mocker, monkeypatch):
    _clear_alerting_env(monkeypatch)
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_faketoken")
    monkeypatch.setenv("PR_NUMBER", "42")
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme/model-regression-detector")
    _setup_common_mocks(mocker, status="pass")
    mocker.patch("cli.build_pr_comment", return_value="comment body")
    mock_commenter_cls = mocker.patch("cli.PRCommenter")
    args = _make_args(tmp_path / "reports")

    cli.run_command(args)

    mock_commenter_cls.assert_called_once_with("ghp_faketoken")
    mock_commenter_cls.return_value.post.assert_called_once_with(
        "acme/model-regression-detector", 42, "comment body"
    )


@pytest.mark.parametrize("missing_var", ["GITHUB_TOKEN", "PR_NUMBER", "GITHUB_REPOSITORY"])
def test_run_command_skips_pr_comment_when_env_incomplete(tmp_path, mocker, monkeypatch, missing_var):
    _clear_alerting_env(monkeypatch)
    all_vars = {
        "GITHUB_TOKEN": "ghp_faketoken",
        "PR_NUMBER": "42",
        "GITHUB_REPOSITORY": "acme/model-regression-detector",
    }
    for key, value in all_vars.items():
        if key != missing_var:
            monkeypatch.setenv(key, value)
    _setup_common_mocks(mocker, status="pass")
    mock_commenter_cls = mocker.patch("cli.PRCommenter")
    args = _make_args(tmp_path / "reports")

    cli.run_command(args)

    mock_commenter_cls.assert_not_called()


def test_run_command_continues_when_pr_comment_fails(tmp_path, mocker, monkeypatch):
    _clear_alerting_env(monkeypatch)
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_faketoken")
    monkeypatch.setenv("PR_NUMBER", "42")
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme/model-regression-detector")
    _setup_common_mocks(mocker, status="pass")
    mocker.patch("cli.build_pr_comment", return_value="comment body")
    mock_commenter_cls = mocker.patch("cli.PRCommenter")
    mock_commenter_cls.return_value.post.side_effect = PRCommentError("api down")
    args = _make_args(tmp_path / "reports")

    result = cli.run_command(args)

    assert result == 0

import argparse
import asyncio
import os
import sys
from pathlib import Path

from core.alerting.errors import NotificationError, PRCommentError
from core.alerting.notification import NotificationSender, build_notification_message
from core.alerting.pr_comment import PRCommenter, build_pr_comment
from core.dataset.golden_dataset import load_golden_dataset
from core.eval.config import load_judge_client_from_env, load_thresholds_from_env
from core.eval.models import ComparisonResult, RunResult
from core.eval.runner import run_evaluation
from core.feature.prompt_loader import load_prompt_config
from core.llm.config import load_client_from_env
from core.report.report import generate_html_report
from core.storage.db import get_last_n_runs, init_db

_BLOCKING_STATUSES = {"critical", "inconclusive"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="cli.py")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the evaluation pipeline")
    run_parser.add_argument("--prompt-path", default="prompts/v1.yaml")
    run_parser.add_argument("--dataset-path", default="golden_dataset/v1.json")
    run_parser.add_argument("--db-path", default="results/eval.db")
    run_parser.add_argument("--reports-dir", default="results/reports")

    return parser.parse_args(argv)


def run_command(args: argparse.Namespace) -> int:
    client = load_client_from_env()
    judge_client = load_judge_client_from_env()
    thresholds = load_thresholds_from_env()
    prompt_config = load_prompt_config(args.prompt_path)
    dataset = load_golden_dataset(args.dataset_path)
    dataset_version = Path(args.dataset_path).stem

    init_db(args.db_path)
    comparison = asyncio.run(
        run_evaluation(
            prompt_config,
            dataset,
            client,
            judge_client,
            args.db_path,
            dataset_version,
            thresholds.warning_threshold,
            thresholds.critical_threshold,
            thresholds.drift_floor,
            thresholds.error_rate_threshold,
        )
    )

    trend_runs = get_last_n_runs(args.db_path, dataset_version, n=7)
    current_run = trend_runs[-1]

    _write_report(comparison, trend_runs, thresholds.drift_floor, args.reports_dir)
    _notify_slack(comparison, current_run)
    _comment_pr(comparison)

    return 1 if comparison.status in _BLOCKING_STATUSES else 0


def _write_report(
    comparison: ComparisonResult,
    trend_runs: list[RunResult],
    drift_floor: float,
    reports_dir: str,
) -> None:
    html_out = generate_html_report(comparison, trend_runs, drift_floor)
    report_path = Path(reports_dir) / f"report_{comparison.current_run_id}.html"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html_out, encoding="utf-8")


def _notify_slack(comparison: ComparisonResult, current_run: RunResult) -> None:
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook_url:
        return
    try:
        message = build_notification_message(comparison, current_run)
        NotificationSender(webhook_url).send(message)
    except NotificationError as exc:
        print(f"[cli.py] Slack notification failed, continuing: {exc}", file=sys.stderr)


def _comment_pr(comparison: ComparisonResult) -> None:
    token = os.environ.get("GITHUB_TOKEN")
    pr_number = os.environ.get("PR_NUMBER")
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not (token and pr_number and repo):
        return
    try:
        body = build_pr_comment(comparison)
        PRCommenter(token).post(repo, int(pr_number), body)
    except PRCommentError as exc:
        print(f"[cli.py] PR comment failed, continuing: {exc}", file=sys.stderr)


def main() -> None:
    args = parse_args()
    if args.command == "run":
        sys.exit(run_command(args))


if __name__ == "__main__":
    main()

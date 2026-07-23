import requests

from core.alerting.errors import NotificationError
from core.eval.models import ComparisonResult, RunResult

_STATUS_EMOJI = {
    "pass": "✅",
    "warning": "⚠️",
    "critical": "🚨",
    "inconclusive": "❓",
    "baseline": "🆕",
}


def build_notification_message(comparison: ComparisonResult, current: RunResult) -> dict:
    """Pure function: ComparisonResult + RunResult -> Slack Block Kit payload."""
    emoji = _STATUS_EMOJI[comparison.status]
    delta_text = (
        "N/A (baseline)"
        if comparison.pass_rate_delta is None
        else f"{comparison.pass_rate_delta:+.1%}"
    )
    lines = [
        f"*Model Regression Detection* — {emoji} `{comparison.status.upper()}`",
        f"run_id: `{comparison.current_run_id}` | prompt: `{current.prompt_version}` "
        f"| model: `{current.model_id}`",
        f"pass rate: *{comparison.overall_pass_rate:.1%}* (Δ {delta_text}) "
        f"| error rate: {comparison.error_rate:.1%}",
    ]
    if comparison.regressions:
        lines.append(
            f"regressions ({len(comparison.regressions)}): "
            + ", ".join(comparison.regressions)
        )
    if comparison.improvements:
        lines.append(
            f"improvements ({len(comparison.improvements)}): "
            + ", ".join(comparison.improvements)
        )
    if comparison.drift is not None and comparison.drift.is_drifting:
        lines.append(
            f"⚠️ drift: {comparison.drift.window_size}-run rolling avg "
            f"{comparison.drift.rolling_avg:.1%} is below the floor"
        )
    return {"blocks": [{"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)}}]}


class NotificationSender:
    """Sends a prebuilt message to a Slack Incoming Webhook. Holds only the webhook URL."""

    def __init__(self, webhook_url: str):
        self._webhook_url = webhook_url

    def send(self, message: dict) -> None:
        try:
            response = requests.post(self._webhook_url, json=message, timeout=10)
        except requests.RequestException as exc:
            raise NotificationError(f"Slack webhook request failed: {exc}") from exc
        if not response.ok:
            raise NotificationError(
                f"Slack webhook returned {response.status_code}: {response.text}"
            )

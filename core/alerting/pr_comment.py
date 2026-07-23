import requests

from core.alerting.errors import PRCommentError
from core.eval.models import ComparisonResult

_STATUS_EMOJI = {
    "pass": "✅",
    "warning": "⚠️",
    "critical": "🚨",
    "inconclusive": "❓",
    "baseline": "🆕",
}


def build_pr_comment(comparison: ComparisonResult) -> str:
    """Pure function: ComparisonResult -> markdown PR comment text.
    요약 수치를 본문에 직접 기재(메인 스펙 §3 원칙 — 별도 링크 없음)."""
    emoji = _STATUS_EMOJI[comparison.status]
    delta_text = (
        "N/A (baseline)"
        if comparison.pass_rate_delta is None
        else f"{comparison.pass_rate_delta:+.1%}"
    )
    lines = [
        f"## {emoji} Model Regression Check — `{comparison.status.upper()}`",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Pass rate | {comparison.overall_pass_rate:.1%} (Δ {delta_text}) |",
        f"| Error rate | {comparison.error_rate:.1%} |",
        f"| Baseline run | {comparison.baseline_run_id or 'N/A'} |",
    ]
    if comparison.drift is not None:
        drift_note = " ⚠️ below floor" if comparison.drift.is_drifting else ""
        lines.append(
            f"| Drift ({comparison.drift.window_size}-run avg) | "
            f"{comparison.drift.rolling_avg:.1%}{drift_note} |"
        )
    if comparison.regressions:
        lines += [
            "",
            f"**Regressions ({len(comparison.regressions)})**: "
            + ", ".join(f"`{c}`" for c in comparison.regressions),
        ]
    if comparison.improvements:
        lines += [
            "",
            f"**Improvements ({len(comparison.improvements)})**: "
            + ", ".join(f"`{c}`" for c in comparison.improvements),
        ]
    if comparison.per_category_delta:
        lines += ["", "| Category | Δ pass rate |", "|---|---|"]
        lines += [
            f"| {category} | {delta:+.1%} |"
            for category, delta in sorted(comparison.per_category_delta.items())
        ]
    return "\n".join(lines)


class PRCommenter:
    """Posts a comment to a GitHub PR via the REST API. Holds only the token."""

    def __init__(self, token: str):
        self._token = token

    def post(self, repo: str, pr_number: int, body: str) -> None:
        """repo must be in "owner/repo" format (matches GitHub Actions' GITHUB_REPOSITORY)."""
        url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            response = requests.post(url, json={"body": body}, headers=headers, timeout=10)
        except requests.RequestException as exc:
            raise PRCommentError(f"GitHub PR comment request failed: {exc}") from exc
        if not response.ok:
            raise PRCommentError(f"GitHub API returned {response.status_code}: {response.text}")

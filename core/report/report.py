import html

from core.eval.models import ComparisonResult, RunResult
from core.report.chart import render_trend_svg

_STATUS_COLOR = {
    "pass": "#16a34a",
    "warning": "#d97706",
    "critical": "#dc2626",
    "inconclusive": "#6b7280",
    "baseline": "#2563eb",
}


def generate_html_report(
    comparison: ComparisonResult, trend_runs: list[RunResult], drift_floor: float
) -> str:
    """trend_runs[-1]을 현재 run으로 사용. 외부 CDN/JS 의존성 없는 완전 자체완결형 HTML 문자열 반환.
    파일로 쓰는 것은 호출자(Phase 5 cli.py) 책임 — 이 함수는 부수효과 없음."""
    current = trend_runs[-1]
    color = _STATUS_COLOR[comparison.status]
    delta_text = (
        "N/A" if comparison.pass_rate_delta is None else f"{comparison.pass_rate_delta:+.1%}"
    )

    header = f"""
    <h1>Model Regression Report</h1>
    <p><span style="color:{color};font-weight:bold">{comparison.status.upper()}</span>
       — run <code>{html.escape(comparison.current_run_id)}</code>
       (prompt <code>{html.escape(current.prompt_version)}</code>,
       model <code>{html.escape(current.model_id)}</code>,
       {html.escape(current.timestamp)})</p>
    <p>Pass rate: <b>{comparison.overall_pass_rate:.1%}</b> (Δ {delta_text})
       | Error rate: {comparison.error_rate:.1%}</p>
    """

    chart = render_trend_svg(trend_runs, drift_floor)

    flips_rows = "".join(
        f"<tr><td>regression</td><td>{html.escape(case_id)}</td></tr>"
        for case_id in comparison.regressions
    ) + "".join(
        f"<tr><td>improvement</td><td>{html.escape(case_id)}</td></tr>"
        for case_id in comparison.improvements
    )
    flips = (
        "<h2>Regressions / Improvements</h2>"
        "<table><tr><th>Type</th><th>case_id</th></tr>" + flips_rows + "</table>"
    )

    category_rows = "".join(
        f"<tr><td>{html.escape(category)}</td><td>{delta:+.1%}</td></tr>"
        for category, delta in sorted((comparison.per_category_delta or {}).items())
    )
    category_table = (
        "<h2>Category Pass Rate Δ</h2>"
        "<table><tr><th>Category</th><th>Δ</th></tr>" + category_rows + "</table>"
    )

    case_rows = "".join(
        "<tr>"
        f"<td>{html.escape(c.case_id)}</td>"
        f"<td>{html.escape(c.expected_category)}</td>"
        f"<td>{html.escape(c.actual_category or '')}</td>"
        f"<td>{c.category_match}</td>"
        f"<td>{c.summary_score}</td>"
        f"<td>{c.case_pass}</td>"
        f"<td><pre>{html.escape(c.raw_output or '')}</pre></td>"
        "</tr>"
        for c in current.case_results
    )
    case_table = f"""
    <details><summary>All {len(current.case_results)} cases</summary>
      <table>
        <tr><th>case_id</th><th>expected</th><th>actual</th><th>match</th>
            <th>score</th><th>pass</th><th>raw_output</th></tr>
        {case_rows}
      </table>
    </details>
    """

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Report {html.escape(comparison.current_run_id)}</title>
<style>
  body {{ font-family: sans-serif; max-width: 900px; margin: 2rem auto; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ border: 1px solid #ddd; padding: 4px 8px; text-align: left; font-size: 0.9em; }}
  pre {{ white-space: pre-wrap; margin: 0; max-width: 400px; }}
</style></head>
<body>
  {header}
  {chart}
  {flips}
  {category_table}
  {case_table}
</body></html>"""

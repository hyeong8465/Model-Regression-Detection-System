from core.eval.models import RunResult

_WIDTH = 640
_HEIGHT = 200
_PADDING = 30


def render_trend_svg(trend_runs: list[RunResult], drift_floor: float) -> str:
    """trend_runs: 오래된순, 최대 7개, 마지막 원소가 현재 run.
    overall_pass_rate를 꺾은선으로, drift_floor를 점선 기준선으로 표시. 순수 함수 — 파일 I/O 없음."""
    n = len(trend_runs)
    plot_w = _WIDTH - 2 * _PADDING
    plot_h = _HEIGHT - 2 * _PADDING

    def x_at(i: int) -> float:
        return _PADDING + (plot_w * i / (n - 1) if n > 1 else plot_w / 2)

    def y_at(rate: float) -> float:
        return _PADDING + plot_h * (1 - max(0.0, min(1.0, rate)))

    points = " ".join(
        f"{x_at(i):.1f},{y_at(r.overall_pass_rate):.1f}" for i, r in enumerate(trend_runs)
    )
    circles = "\n  ".join(
        f'<circle cx="{x_at(i):.1f}" cy="{y_at(r.overall_pass_rate):.1f}" r="3" fill="#2563eb"/>'
        for i, r in enumerate(trend_runs)
    )
    floor_y = y_at(drift_floor)
    return f"""<svg viewBox="0 0 {_WIDTH} {_HEIGHT}" xmlns="http://www.w3.org/2000/svg" role="img">
  <line x1="{_PADDING}" y1="{floor_y:.1f}" x2="{_WIDTH - _PADDING}" y2="{floor_y:.1f}"
        stroke="#dc2626" stroke-width="1" stroke-dasharray="4,4"/>
  <polyline points="{points}" fill="none" stroke="#2563eb" stroke-width="2"/>
  {circles}
</svg>"""

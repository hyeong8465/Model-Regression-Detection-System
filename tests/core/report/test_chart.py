import re

from core.eval.models import RunResult
from core.report.chart import render_trend_svg


def _run(run_id, pass_rate):
    return RunResult(
        run_id=run_id,
        prompt_version="v1",
        dataset_version="v1",
        model_id="openai/gpt-4o-mini",
        judge_model_id="anthropic/claude-3.5-haiku",
        timestamp="2026-07-23T00:00:00Z",
        case_results=[],
        overall_pass_rate=pass_rate,
        error_rate=0.0,
    )


def test_render_trend_svg_circle_count_matches_run_count():
    for n in (1, 4, 7):
        runs = [_run(f"run-{i}", 0.9) for i in range(n)]
        svg = render_trend_svg(runs, drift_floor=0.90)
        assert svg.count("<circle") == n


def test_render_trend_svg_polyline_has_one_point_per_run():
    runs = [_run(f"run-{i}", 0.8 + i * 0.01) for i in range(5)]
    svg = render_trend_svg(runs, drift_floor=0.90)
    points_attr = re.search(r'points="([^"]+)"', svg).group(1)
    assert len(points_attr.split()) == 5


def test_render_trend_svg_single_run_still_renders_one_point():
    runs = [_run("run-1", 0.95)]
    svg = render_trend_svg(runs, drift_floor=0.90)
    assert svg.count("<circle") == 1


def test_render_trend_svg_floor_line_moves_with_drift_floor():
    runs = [_run(f"run-{i}", 0.9) for i in range(3)]
    svg_low_floor = render_trend_svg(runs, drift_floor=0.50)
    svg_high_floor = render_trend_svg(runs, drift_floor=0.95)

    y1_low = float(re.search(r'<line[^>]*y1="([\d.]+)"', svg_low_floor).group(1))
    y1_high = float(re.search(r'<line[^>]*y1="([\d.]+)"', svg_high_floor).group(1))

    assert y1_high < y1_low  # 더 높은 floor -> SVG 좌표계 상 더 위쪽(작은 y)


def test_render_trend_svg_is_valid_svg_root_element():
    runs = [_run("run-1", 0.9)]
    svg = render_trend_svg(runs, drift_floor=0.90)
    assert svg.strip().startswith("<svg")
    assert svg.strip().endswith("</svg>")

from core.eval.models import CaseResult, ComparisonResult, DriftResult, RunResult


def compare_runs(
    current: RunResult,
    baseline: RunResult | None,
    warning_threshold: float,
    critical_threshold: float,
    error_rate_threshold: float,
    drift: DriftResult | None = None,
) -> ComparisonResult:
    if baseline is None:
        pass_rate_delta = None
        per_category_delta = None
        regressions: list[str] = []
        improvements: list[str] = []
    else:
        pass_rate_delta = current.overall_pass_rate - baseline.overall_pass_rate
        per_category_delta = _compute_category_deltas(current, baseline)
        regressions, improvements = _compute_flips(current, baseline)

    status = _determine_status(
        current.error_rate,
        baseline,
        pass_rate_delta,
        warning_threshold,
        critical_threshold,
        error_rate_threshold,
    )

    return ComparisonResult(
        current_run_id=current.run_id,
        baseline_run_id=None if baseline is None else baseline.run_id,
        is_baseline=baseline is None,
        overall_pass_rate=current.overall_pass_rate,
        pass_rate_delta=pass_rate_delta,
        per_category_delta=per_category_delta,
        regressions=regressions,
        improvements=improvements,
        status=status,
        error_rate=current.error_rate,
        drift=drift,
    )


def compute_drift(window: list[RunResult], drift_floor: float) -> DriftResult:
    rolling_avg = sum(run.overall_pass_rate for run in window) / len(window)
    return DriftResult(
        rolling_avg=rolling_avg,
        window_size=len(window),
        is_drifting=rolling_avg < drift_floor,
    )


def _determine_status(
    error_rate: float,
    baseline: RunResult | None,
    pass_rate_delta: float | None,
    warning_threshold: float,
    critical_threshold: float,
    error_rate_threshold: float,
) -> str:
    if error_rate > error_rate_threshold:
        return "inconclusive"
    if baseline is None:
        return "baseline"
    assert pass_rate_delta is not None
    if abs(pass_rate_delta) > critical_threshold:
        return "critical"
    if abs(pass_rate_delta) > warning_threshold:
        return "warning"
    return "pass"


def _pass_rate_by_category(run: RunResult) -> dict[str, float]:
    totals: dict[str, int] = {}
    passes: dict[str, int] = {}
    for case in run.case_results:
        totals[case.expected_category] = totals.get(case.expected_category, 0) + 1
        if case.case_pass:
            passes[case.expected_category] = passes.get(case.expected_category, 0) + 1
    return {category: passes.get(category, 0) / total for category, total in totals.items()}


def _compute_category_deltas(current: RunResult, baseline: RunResult) -> dict[str, float]:
    current_rates = _pass_rate_by_category(current)
    baseline_rates = _pass_rate_by_category(baseline)
    categories = set(current_rates) | set(baseline_rates)
    return {
        category: current_rates.get(category, 0.0) - baseline_rates.get(category, 0.0)
        for category in categories
    }


def _compute_flips(current: RunResult, baseline: RunResult) -> tuple[list[str], list[str]]:
    baseline_pass = {case.case_id: bool(case.case_pass) for case in baseline.case_results}
    regressions: list[str] = []
    improvements: list[str] = []
    for case in current.case_results:
        was_pass = baseline_pass.get(case.case_id, False)
        is_pass = bool(case.case_pass)
        if was_pass and not is_pass:
            regressions.append(case.case_id)
        elif not was_pass and is_pass:
            improvements.append(case.case_id)
    return regressions, improvements
